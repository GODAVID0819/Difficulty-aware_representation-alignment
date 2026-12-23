"""Matched two-depth REPA training. One allocation per independent training seed."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import zipfile

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEPTH = HERE.parent/'depth'
sys.path.insert(0, str(DEPTH))
from study import write_csv, write_json
from intervention import evaluate_fid

LONG = ('hard4', 'dual_low', 'dual_uniform', 'uniform4')
ALL = LONG + ('low_fast30', 'fast30')
DUAL = ('dual_low', 'dual_uniform')
VAL_SEED = 2025


def schedule(name, step):
    """Coefficients for the shallow and deep heads respectively."""
    if name not in ALL:
        raise ValueError(name)
    w4 = .5 if name in LONG else 0.
    ramp = min(1., max(0., (step-20000)/10000))
    peak = .25 if name in DUAL else (.5 if not w4 else 0.)
    return w4, peak * (1 + math.cos(math.pi*ramp))/2


def make_group(prototype, name, device):
    model = deepcopy(prototype)
    model.encoder_depth = 4 if name in LONG else 12
    if name in DUAL:
        # Same initialization as the other heads, separate weights and Adam moments.
        model.late_head = deepcopy(model.projector)
    model = model.to(device).train()
    return (model, deepcopy(model).eval().requires_grad_(False),
            torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.))


def backward(model, name, step, inputs, teacher):
    from patch_flow.diagonal_gaussian import DiagonalGaussian
    from patch_flow.repa import repa_loss, select_patch_mask
    x, truth, t, y = inputs
    w4, w12 = schedule(name, step)
    trace, hook = [], None
    if w4 and w12:
        hook = model.blocks[11].register_forward_hook(lambda m, args, z: trace.append(z))
    try:
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            result = model(x=x, t=t, y=y, return_uncertainty=True, return_z=bool(w4 or w12))
            pred, logvar = result[:2]
            mse = (pred-truth).square().mean()
            sigma = DiagonalGaussian(mean=pred.detach(), std=(.5*logvar).exp()).nll(truth).mean()
            shallow = deep = mse.new_zeros(())
            if w4:
                if step <= 1000 or name == 'uniform4':
                    shallow = repa_loss(result[2], teacher)
                else:
                    mask, _ = select_patch_mask(logvar, 2, 'hard', fraction=.25)
                    shallow = repa_loss(result[2], teacher, mask, 'selected', uniform_share=.75)
            if w12:
                if w4:
                    h = trace[0]
                    z = model.late_head(h.flatten(0,1)).reshape_as(teacher)
                else:
                    z = result[2]
                if name in ('dual_low','low_fast30'):
                    weights = t.detach().float()
                    weights = weights / weights.mean().clamp_min(1e-12)
                    deep = (-F.cosine_similarity(z.float(), teacher.float(), dim=-1)*weights).mean()
                else:
                    deep = repa_loss(z, teacher)
            loss = mse + .01*sigma + w4*shallow + w12*deep
        (loss/4).backward()
        return torch.stack([x.detach() for x in (mse, sigma, shallow, deep)]).float()
    finally:
        if hook is not None:
            hook.remove()


class Order(Dataset):
    """Previous ordering for seed 2025. Restarting never changes the augmentation."""
    def __init__(self, dataset, start, end, seed):
        self.data, self.start, self.seed = dataset, start, seed
        n = len(dataset)
        parts = []
        while start < end:
            epoch, offset = divmod(start, n)
            take = min(n-offset, end-start)
            idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed+epoch))
            parts.append(idx[offset:offset+take])
            start += take
        self.indices = torch.cat(parts)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        i = int(self.indices[j])
        epoch = (self.start+j)//len(self.data)
        torch.random.default_generator.manual_seed(self.seed + 5000000 + i + epoch*len(self.data))
        return self.data[i]


def save(out, groups, step, history, seed):
    state = {k:[obj.state_dict() for obj in group] for k,group in groups.items()}
    tmp = out/'training.tmp'
    torch.save(dict(arms=state, step=step, history=history, seed=seed), tmp)
    tmp.replace(out/'training.pt')


def load_arms(out, prototype, seed, device):
    path = out/'training.pt'
    ck = torch.load(path, map_location='cpu', mmap=True, weights_only=True) if path.exists() else None
    names = tuple(ck['arms']) if ck else ALL
    if ck and (ck['seed']!=seed or names not in (ALL, LONG)):
        raise ValueError('Incompatible training checkpoint')
    arms = {k:make_group(prototype,k,device) for k in names}
    if not ck:
        return arms, 0, []
    for k, group in arms.items():
        for obj, state in zip(group,ck['arms'][k],strict=True):
            obj.load_state_dict(state)
    return arms, ck['step'], ck['history']


def train(out, data, arms, start, end, vae, teacher, flow, history, seed, smoke):
    from patch_flow.trainer import update_ema
    order = Order(data, start*64, end*64, seed)
    loader = iter(DataLoader(order, batch_size=16, num_workers=4, pin_memory=True,
                             generator=torch.Generator().manual_seed(seed)))
    tic = time.monotonic()
    for step in range(start+1,end+1):
        point = {1:20000, 2:25000, 3:30000, 4:50000, 5:100000}.get(step,step) if smoke else step
        lr = 1e-4 * min(1., (step-1)/1000.)
        totals = torch.zeros((len(arms),4),device='cuda')
        for _,_,opt in arms.values():
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr'] = lr
        for micro in range(4):
            key = 4*(step-1)+micro
            batch = next(loader)
            images, labels = batch['image'].cuda(), batch['label'].cuda()
            torch.manual_seed(seed+100000+key)
            with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
                latent = vae.encode(images)
                xt,ut,times = flow.get_interpolants(x1=latent)
                tokens = teacher(images).float()
            for j,(k,(model,_,_)) in enumerate(arms.items()):
                torch.manual_seed(seed+600000+key)
                totals[j] += backward(model,k,point,(xt,ut,times,labels),tokens)/4
        for model,ema,opt in arms.values():
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            update_ema(ema,model,decay=.9999)
        if step in (1,2,10) or step%100==0 or step==end:
            for k,(mse,sigma,l4,l12) in zip(arms,totals.tolist()):
                a,b = schedule(k,point)
                history.append(dict(step=step, arm=k, lr=lr, mse=mse, sigma=sigma,
                                    weight4=a, weight12=b, loss4=l4, loss12=l12))
            print(f'update {step}/{end}  elapsed {time.monotonic()-tic:.1f}s  MSE',totals[:,0].tolist())
            write_csv(out/'training.csv',history)
        if step%1000==0 or step==end or step==10:
            save(out,arms,step,history,seed)

def contrasts(scores):
    changes = {'dual_low_minus_hard4':scores['dual_low']-scores['hard4'],
               'dual_low_minus_dual_uniform':scores['dual_low']-scores['dual_uniform'],
               'dual_low_minus_uniform4':scores['dual_low']-scores['uniform4']}
    if 'low_fast30' in scores:
        changes['low_fast30_minus_fast30'] = scores['low_fast30']-scores['fast30']
    return changes


def evaluate(out, step, arms, vae, flow, dev, ids, plan, final):
    scores = {}
    nfe = plan['nfe']
    for k, (_,ema,_) in arms.items():
        path = out/f'fid-{step}-{k}.json'
        if not path.exists():
            print('Sampling',step,k)
            v = evaluate_fid(ema,vae,flow,dev,ids,nfe,out/f'{step}-{k}.png',torch.device('cuda'))
            write_json(path, dict(arm=k,step=step,fid=v,samples=len(ids),nfe=nfe))
        scores[k] = json.loads(path.read_text())['fid']
    report = dict(step=step,seed=plan['seed'],smoke=plan['smoke'],samples=len(ids),
                  fid=scores,delta=contrasts(scores))
    print(report)
    write_json(out/f'fid-{step}.json',report)
    if final:
        write_json(out/'fid.json',report)
    # Milestone archives stay available even if the 100k job runs out of time.
    name = 'review.zip' if final else f'review-{step}.zip'
    with zipfile.ZipFile(out/'review.tmp','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.suffix in ('.json','.csv') or (p.suffix=='.png' and p.name.startswith(str(step)+'-')):
                z.write(p,p.name)
    (out/'review.tmp').replace(out/name)
    print('Ready:',out/name)


def run(args,out):
    from omegaconf import OmegaConf
    from jutils import instantiate_from_config as build
    from patch_flow.repa import DinoV2Teacher
    from patch_flow.validation_subset import balanced_validation_indices
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Requires BF16 CUDA')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    seed = args.seed
    ends = [1,4,5] if args.smoke else [20000,50000,100000]
    cfg = OmegaConf.load(DEPTH/'reference.yaml')
    torch.manual_seed(VAL_SEED)
    dev = build(cfg.data.params.validation)
    ids = balanced_validation_indices(dev.images.targets,10,VAL_SEED)
    if args.smoke:
        ids = ids[:64]
    digest = hashlib.sha256()
    for file in sorted([Path(__file__), DEPTH/'reference.yaml', *DEPTH.glob('*.py'),
                        *(ROOT/'patch-forcing/patch_flow').rglob('*.py')]):
        digest.update(file.read_bytes().replace(b'\r\n',b'\n'))
    plan = dict(seed=seed,smoke=args.smoke,code=digest.hexdigest(),torch=str(torch.__version__),
                through50=list(ALL),through100=list(LONG),steps=ends,weights='EMA',
                validation_seed=VAL_SEED,fid_images=len(ids),nfe=2 if args.smoke else 50,
                primary='50k: dual_low minus hard4, average paired difference over seeds',
                controls=['dual_low minus dual_uniform','low_fast30 minus fast30'],
                coefficients={str(s):{k:list(schedule(k,s)) for k in ALL} for s in [20000,25000,30000]})
    for file,value in [('plan.json',plan),('indices.json',dict(fid=ids))]:
        if (out/file).exists() and json.loads((out/file).read_text())!=value:
            raise ValueError('Changed run plan, use a different run ID')
        write_json(out/file,value)
    print(plan)
    if (out/'done.json').exists() and (out/'review.zip').exists():
        print('Already complete',out)
        return
    vae = build(cfg.autoencoder).eval().requires_grad_(False).cuda()
    dataset = build(cfg.data.params.train)
    if len(dataset)!=1281167 or dataset.classes!=dev.classes:
        raise ValueError('ImageNet inventory mismatch')
    torch.manual_seed(seed)
    prototype = build(cfg.model)
    flow = build(cfg.trainer.params.flow)
    teacher = DinoV2Teacher().eval().requires_grad_(False).cuda()
    arms,start,history = load_arms(out,prototype,seed,torch.device('cuda'))
    if not 0<=start<=ends[-1] or tuple(arms)!=(ALL if start<=ends[1] else LONG):
        raise ValueError('Unexpected checkpoint')
    print('Starting at',start)
    for end in ends:
        if start>end:
            continue
        if end==ends[-1]:
            arms = {k:arms[k] for k in LONG}
            torch.cuda.empty_cache()
        if start<end:
            train(out,dataset,arms,start,end,vae,teacher,flow,history,seed,args.smoke)
        write_csv(out/'training.csv',history)
        if end!=ends[-1]:
            # The next atomic replace leaves this earlier checkpoint intact.
            saved = out/f'training-{end}.pt'
            if not saved.exists():
                try:
                    os.link(out/'training.pt', saved)
                except OSError as exc:
                    print('Could not retain milestone hardlink:',exc)
        evaluate(out,end,arms,vae,flow,dev,ids,plan,end==ends[-1])
        start=end
    write_json(out/'done.json',dict(job=os.environ.get('SLURM_JOB_ID'),archive='review.zip'))
    print('Completed:',out/'review.zip')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--run-id', default=os.environ.get('SLURM_JOB_ID'))
    args=parser.parse_args()
    if not args.run_id or not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_id):
        parser.error('Use a simple run ID')
    import fcntl
    out = ROOT/'results'/('repa-paired-'+('smoke-' if args.smoke else '')+str(args.seed)+'-'+args.run_id)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args,out)
