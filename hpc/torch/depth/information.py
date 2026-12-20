"""Frozen EMA probes with no ground-truth class conditioning."""
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import math
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from readout import Ridge, patches, cache_inputs, TIMES

LAYERS = (2,4,6,8,10,12)
SOURCE_ARMS = ('vanilla','dino','mlp','mlp_019','dino_131')


def features(model, x, times):
    # Class token 1000 is PFT-B's unconditional embedding, including for classification.
    label = torch.full((len(x),), 1000, dtype=torch.long, device=x.device)
    hidden = {}
    handles = []
    try:
        for layer in LAYERS:
            def hook(m, inputs, h, key=layer):
                hidden[key] = h.float()
            handles.append(model.blocks[layer-1].register_forward_hook(hook))
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            model(x=x, t=times, y=label)
    finally:
        for handle in handles:
            handle.remove()
    if tuple(hidden) != LAYERS:
        raise RuntimeError('Missing hidden features')
    return hidden


def mask_positions(z, seed):
    rng = torch.Generator(device=z.device).manual_seed(seed)
    idx = torch.rand((len(z),256), device=z.device, generator=rng).argsort(1)[:,:64]
    mask = torch.zeros((len(z),256),device=z.device,dtype=torch.bool).scatter_(1,idx,True)
    return mask


def masked_features(model, z, eps, t, mask, donor=False):
    # Keeping the anchor's noise everywhere, replace only the visible clean component.
    if donor and len(z)<2:
        raise ValueError('Donor requires at least two different images')
    times = z.new_full(mask.shape,t).masked_fill(mask,0.)
    weight = times.view(-1,1,16,16).repeat_interleave(2,2).repeat_interleave(2,3)
    x = weight*(z.roll(1,0) if donor else z) + (1-weight)*eps
    return {l:select(h,mask) for l,h in features(model,x,times).items()}


def select(x, mask):
    return x[mask].reshape(len(x),64,-1)


def class_indices(labels, excluded, smoke):
    by_class = [[] for _ in range(1000)]
    for i,c in enumerate(labels):
        if i not in excluded:
            by_class[c].append(i)
    rng = random.Random(823)
    ids = []
    for group in by_class:
        ids.extend(rng.sample(group,16))
    rng.shuffle(ids)
    return ids[:32] if smoke else ids


@torch.no_grad()
def teachers(net, dev, ids, device):
    loader = DataLoader(Subset(dev,ids),batch_size=16,num_workers=4,shuffle=False)
    result = []
    for batch in loader:
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            h = net(batch['image'].to(device))
        result.append(F.normalize(h.float(),dim=-1))
    return result


@torch.no_grad()
def evaluate(model, name, t, fit, extra, test, teach_fit, teach_test, test_ids):
    linear = {(l,k):Ridge() for l in LAYERS for k in ('class','clean','dino','context')}
    def batch_inputs(batch):
        z, eps, y = batch
        xt = t*z + (1-t)*eps
        return features(model,xt,z.new_full((len(z),256),t)), F.one_hot(y,1000).float()[:,None,:]
    # Extra fitting data for image-level labels only. Never use a test or FID image.
    for batch in extra:
        hidden, y = batch_inputs(batch)
        for l,h in hidden.items():
            linear[l,'class'].add(h.mean(1,keepdim=True),y)
    for j,(batch,dino) in enumerate(zip(fit,teach_fit,strict=True)):
        hidden, y = batch_inputs(batch)
        z,eps,_ = batch
        clean = patches(z)
        mask = mask_positions(z, 114000+j)
        ctx = masked_features(model,z,eps,t,mask)
        for l,h in hidden.items():
            linear[l,'class'].add(h.mean(1,keepdim=True),y)
            linear[l,'clean'].add(h,clean)
            linear[l,'dino'].add(h,dino)
            linear[l,'context'].add(ctx[l],select(clean,mask))
    for r in linear.values():
        r.fit()
    values = {l:[] for l in LAYERS}
    for j,(batch,dino) in enumerate(zip(test,teach_test,strict=True)):
        hidden,_ = batch_inputs(batch)
        z,eps,y = batch
        clean = patches(z)
        mask = mask_positions(z, 214000+j)
        ctx = masked_features(model,z,eps,t,mask)
        donor = masked_features(model,z,eps,t,mask,True)
        for l,h in hidden.items():
            ranked = linear[l,'class'](h.mean(1)).topk(5,dim=1).indices == y[:,None]
            clean_mse = (linear[l,'clean'](h)-clean).square().mean((1,2))
            dino_cos = F.cosine_similarity(linear[l,'dino'](h),dino,dim=-1).mean(1)
            def error(source):
                return (linear[l,'context'](source[l])-select(clean,mask)).square().mean((1,2))
            same, other = error(ctx),error(donor)
            values[l].append(torch.stack([clean_mse,dino_cos,ranked[:,0].float(),
                                         ranked.any(1).float(),same,other,other-same],1))
    rows = []
    for l in LAYERS:
        mat = torch.cat(values[l])
        if not torch.isfinite(mat).all() or len(mat)!=len(test_ids):
            raise ValueError('Invalid metrics')
        for idx, numbers in zip(test_ids,mat.tolist()):
            rows.append(dict(arm=name,clean_t=t,layer=l,image=idx,**dict(zip(METRICS,numbers,strict=True))))
    return rows


METRICS = ('clean_mse','dino_cos','top1','top5','masked_mse','donor_mse','context_gain')


def aggregate(parts,ids):
    summary = []
    paired = []
    for layer in LAYERS:
        means = {}
        for arm,rows in parts.items():
            block = [r for r in rows if int(r['layer'])==layer]
            if [int(r['image']) for r in block] != ids:
                raise ValueError('Mismatched paired images')
            means[arm] = {k:[float(r[k]) for r in block] for k in METRICS}
            summary.append(dict(arm=arm,clean_t=block[0]['clean_t'],layer=layer,
                                **{k:statistics.mean(v) for k,v in means[arm].items()}))
        for arm,ref in [('dino','vanilla'),('mlp','vanilla'),('dino','mlp'),
                        ('dino_131','dino'),('mlp_019','mlp'),
                        ('dino_131','vanilla'),('mlp_019','vanilla'),('dino_131','mlp_019')]:
            for k in METRICS:
                delta = [a-b for a,b in zip(means[arm][k],means[ref][k])]
                # Images share donors within a batch. Cluster by the full group of 16.
                groups = [statistics.mean(delta[j:j+16]) for j in range(0,len(delta),16)]
                m = statistics.mean(delta)
                h = 1.98*statistics.stdev(groups)/math.sqrt(len(groups)) if len(groups)>1 else None
                paired.append(dict(arm=arm,ref=ref,clean_t=block[0]['clean_t'],layer=layer,
                                   metric=k,arm_minus_ref=m,lo95=m-h if h else (m if h==0 else None),
                                   hi95=m+h if h else (m if h==0 else None)))
    return summary,paired


def run_info(cfg,dev,paths,fit_ids,test_ids,fid_ids,args,device,out,write_csv,write_json,finish):
    from jutils import instantiate_from_config
    from patch_flow.repa import DinoV2Teacher
    src = Path(os.environ['GRAD_SOURCE'])
    meta = json.loads((src/'plan.json').read_text())
    old = json.loads((src/'indices.json').read_text())
    val_hash = hashlib.sha256('\n'.join(paths).encode()).hexdigest()
    if (meta['task']!='grad' or meta['steps']!=20000 or meta['smoke'] or meta['val_hash']!=val_hash
        or old['fit'][:len(fit_ids)]!=fit_ids or old['test'][:len(test_ids)]!=test_ids or old['fid']!=fid_ids):
        raise ValueError('Expected the full gradient checkpoint and the original holdout splits')
    if meta['coefficients'] != dict(vanilla=0., dino=.5, mlp=.5, mlp_019=.19, dino_131=1.31):
        raise ValueError('Unexpected gradient study coefficients')
    checkpoint = src/'training.pt'
    state = torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=True)
    if state['step']!=20000 or tuple(state['arms']) != SOURCE_ARMS:
        raise ValueError('Wrong training step or arms')
    extra_ids = class_indices(dev.images.targets,set(old['fit']+old['test']+fid_ids),args.smoke)
    digest = hashlib.sha256()
    for file in sorted([*Path(__file__).parent.glob('*.py'),Path(__file__).with_name('reference.yaml'),
                        *(Path(__file__).resolve().parents[3]/'patch-forcing/patch_flow').rglob('*.py')]):
        digest.update(file.read_bytes().replace(b'\r\n',b'\n'))
    plan = dict(task='strong',smoke=args.smoke,source=str(checkpoint),source_step=20000,
                modified=checkpoint.stat().st_mtime_ns,code=digest.hexdigest(),source_seed=meta['seed'],
                coefficients=meta['coefficients'],source_code=meta['code'],
                layers=list(LAYERS),times=list(TIMES),weights='EMA',null_label=1000,
                ridge=.001,arms=list(SOURCE_ARMS),fit=len(fit_ids),classification_fit=len(fit_ids)+len(extra_ids),
                test=len(test_ids),primary='t=.5 block 8: DINO 1.31 minus DINO 0.5 top1 and masked MSE. Block 12 and other contrasts exploratory')
    if (out/'plan.json').exists() and json.loads((out/'plan.json').read_text())!=plan:
        raise ValueError('Changed inputs or settings, choose new run id')
    if (out/'done.json').exists() and (out/'review.zip').exists():
        print('Already complete:',out)
        return
    write_json(out/'plan.json',plan)
    write_json(out/'indices.json',dict(fit=fit_ids,extra=extra_ids,test=test_ids,fid_excluded=fid_ids))
    print(plan,flush=True)
    vae = instantiate_from_config(cfg.autoencoder).eval().requires_grad_(False).to(device)
    fit = cache_inputs(vae,dev,fit_ids,device,491000)
    test = cache_inputs(vae,dev,test_ids,device,492000)
    extra = cache_inputs(vae,dev,extra_ids,device,493000)
    del vae
    teacher = DinoV2Teacher().eval().requires_grad_(False).to(device)
    ft = teachers(teacher,dev,fit_ids,device)
    tt = teachers(teacher,dev,test_ids,device)
    del teacher
    model = instantiate_from_config(cfg.model).eval().requires_grad_(False).to(device)
    summary,paired = [],[]
    for t in TIMES:
        parts = {}
        for arm in SOURCE_ARMS:
            p = out/f'images-{arm}-{t}.csv'
            if not p.exists():
                print('Probing',arm,t,flush=True)
                model.load_state_dict(state['arms'][arm][1],strict=True)
                write_csv(p,evaluate(model,arm,t,fit,extra,test,ft,tt,test_ids))
            with p.open() as f:
                parts[arm]=list(csv.DictReader(f))
            if any(r['arm']!=arm or float(r['clean_t'])!=t for r in parts[arm]):
                raise ValueError('Unexpected cached arm')
        first,second = aggregate(parts,test_ids)
        summary.extend(first)
        paired.extend(second)
        write_csv(out/'information.csv',summary)
        write_csv(out/'paired.csv',paired)
    finish(out)
