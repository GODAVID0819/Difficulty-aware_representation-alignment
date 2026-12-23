"""Branch from Dual Low at 20k. Finish fixed through 100k before the other arms."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import zipfile

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'paired'))
import paired as base

SOURCE_JOBS = {2025:27264917, 1002025:27264918}
PHASES = {'fixed':('fixed',), 'extra':('stop20','medium50')}
SOURCE_HASH = '2c11382c6e89d79363e701f4234929979e629309abd187d27951534dcb51bd7b'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def loss_point(name, step):
    """Only reparameterize the old 20k-30k cosine. All data, RNG and Adam clocks stay real.
    The shallow Hard-W rule in paired.backward is constant after update 1000.
    """
    if step <= 20000:
        return step
    if name == 'fixed':
        return 20000
    if name == 'stop20':
        return 30000
    if name == 'medium50':
        return 20000 + min(30000, step-20000)/3
    raise ValueError(name)


def validate_source(src, seed, ids):
    plan = read(src/'plan.json')
    if (plan['seed'] != seed or plan['smoke'] or plan['weights'] != 'EMA' or
            plan['code'] != SOURCE_HASH or plan['coefficients']['20000']['dual_low'] != [.5,.25] or
            plan['fid_images'] != 10000 or plan['nfe'] != 50):
        raise ValueError(f'Incompatible 20k source: {src}')
    if read(src/'indices.json') != {'fid':ids}:
        raise ValueError('Validation images or order changed')
    files = [Path(base.__file__),base.DEPTH/'reference.yaml',*base.DEPTH.glob('*.py'),
             *(base.ROOT/'patch-forcing/patch_flow').rglob('*.py')]
    digest = hashlib.sha256()
    for f in sorted(files):
        digest.update(f.read_bytes().replace(b'\r\n',b'\n'))
    if digest.hexdigest() != SOURCE_HASH:
        raise ValueError('Source code changed since the paired experiment')
    controls = {}
    for step in (50000,100000):
        report = read(src/f'fid-{step}.json')
        if (report['seed']!=seed or report['step']!=step or report['samples']!=10000 or report['smoke']):
            raise ValueError(f'Invalid historical control at {step}')
        controls[str(step)] = {k:report['fid'][k] for k in ['hard4','dual_low','dual_uniform','uniform4']}
    return controls


def load_groups(src, folder, prototype, names, seed, device):
    path = folder/'training.pt'
    fork = not path.exists()
    if fork:
        path = src/'training-20000.pt'
    ck = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if ck['seed'] != seed:
        raise ValueError('Checkpoint belongs to another seed')
    if fork:
        if ck['step'] != 20000 or 'dual_low' not in ck['arms']:
            raise ValueError('Expected the original 20k dual_low checkpoint')
    elif tuple(ck['arms'])!=names:
        raise ValueError('Invalid resume arms')
    groups = {}
    for name in names:
        items = base.make_group(prototype, 'dual_low', device)
        source = ck['arms']['dual_low' if fork else name]
        for obj,state in zip(items,source,strict=True):
            # CPU step counters can otherwise alias one another across forks.
            if isinstance(obj,torch.optim.Optimizer) and fork:
                state = deepcopy(state)
            obj.load_state_dict(state)
        groups[name] = items
    print('Forked' if fork else 'Resumed', names, 'from',path,'at',ck['step'])
    return groups, ck['step'], [] if fork else ck['history']


def train(folder, dataset, groups, start, end, vae, teacher, flow, history, seed, smoke):
    from patch_flow.trainer import update_ema
    order = base.Order(dataset, start*64, end*64, seed)
    loader = iter(DataLoader(order, batch_size=16, num_workers=4, pin_memory=True,
                             generator=torch.Generator().manual_seed(seed)))
    begin = time.monotonic()
    for step in range(start+1,end+1):
        ref = (35000 if step == 20001 else 50000) if smoke else step
        points = {k:loss_point(k,ref) for k in groups}
        totals = torch.zeros((len(groups),4),device='cuda')
        for _,_,opt in groups.values():
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr'] = 1e-4
        for micro in range(4):
            key = 4*(step-1)+micro
            batch = next(loader)
            images, labels = batch['image'].cuda(), batch['label'].cuda()
            torch.manual_seed(seed+100000+key)
            with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
                latent = vae.encode(images)
                xt,ut,times = flow.get_interpolants(x1=latent)
                tokens = teacher(images).float()
            for j,(k,(model,_,_)) in enumerate(groups.items()):
                torch.manual_seed(seed+600000+key)
                totals[j] += base.backward(model,'dual_low',points[k],(xt,ut,times,labels),tokens)/4
        for model,ema,opt in groups.values():
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            update_ema(ema,model,decay=.9999)
        if step==20001 or step%100==0 or step==end:
            for k,(mse,sigma,l4,l12) in zip(groups,totals.tolist()):
                a,b = base.schedule('dual_low',points[k])
                history.append(dict(step=step, arm=k, lr=1e-4, mse=mse, sigma=sigma,
                                    weight4=a, weight12=b, loss4=l4, loss12=l12))
            print(folder.name, f'update {step}/{end} elapsed {time.monotonic()-begin:.1f}s MSE',
                  totals[:,0].tolist())
            base.write_csv(folder/'training.csv',history)
        if step%1000==0 or step==end or step==20001:
            base.save(folder,groups,step,history,seed)


def bundle(out, name, phases):
    with zipfile.ZipFile(out/'review.tmp','w',zipfile.ZIP_DEFLATED) as z:
        for folder in [out]+[out/k for k in phases]:
            for p in sorted(folder.iterdir()):
                if p.suffix in ('.json','.csv','.png'):
                    z.write(p,p.relative_to(out).as_posix())
    (out/'review.tmp').replace(out/name)
    print('Ready:',out/name)


def evaluate(out,phase,step,groups,vae,flow,dev,ids,plan,final):
    folder = out/phase
    scores = {}
    for k,(_,ema,_) in groups.items():
        path = folder/f'fid-{step}-{k}.json'
        if not path.exists():
            print('Sampling',step,k)
            fid = base.evaluate_fid(ema,vae,flow,dev,ids,plan['nfe'],
                                    folder/f'{step}-{k}.png',torch.device('cuda'))
            base.write_json(path,dict(arm=k,step=step,fid=fid,samples=len(ids),nfe=plan['nfe']))
        scores[k] = read(path)['fid']
    if phase=='extra':
        scores.update(read(out/f'fixed/fid-{step}.json')['fid'])
    report = dict(step=step,seed=plan['seed'],samples=len(ids),smoke=plan['smoke'],fid=scores)
    if not plan['smoke']:
        control = plan['controls'][str(step)]
        report['historical'] = control
        report['minus_fast30'] = {k:v-control['dual_low'] for k,v in scores.items()}
        report['minus_hard4'] = {k:v-control['hard4'] for k,v in scores.items()}
    print(report)
    base.write_json(folder/f'fid-{step}.json',report)
    if phase=='fixed':
        if final:
            bundle(out,'fixed.zip',['fixed'])
    else:
        base.write_json(out/f'fid-{step}.json',report)
        if final:
            base.write_json(out/'fid.json',report)
        bundle(out,'review.zip' if final else f'review-{step}.zip',['fixed','extra'])

def run(args, out):
    from omegaconf import OmegaConf
    from jutils import instantiate_from_config as build
    from patch_flow.repa import DinoV2Teacher
    from patch_flow.validation_subset import balanced_validation_indices
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Requires BF16 CUDA')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    seed = args.seed
    source_job = SOURCE_JOBS[seed]
    src = base.ROOT/'results'/f'repa-paired-{seed}-{source_job}'
    ends = [20001,20002] if args.smoke else [50000,100000]
    cfg = OmegaConf.load(base.DEPTH/'reference.yaml')
    torch.manual_seed(base.VAL_SEED)
    dev = build(cfg.data.params.validation)
    ids = balanced_validation_indices(dev.images.targets,10,base.VAL_SEED)
    controls = validate_source(src,seed,ids)
    if args.smoke:
        ids, controls = ids[:64], {}
    plan = dict(seed=seed, source_job=source_job, source_hash=SOURCE_HASH, source_step=20000,
                source_arm='dual_low', code=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
                torch=str(torch.__version__), smoke=args.smoke, steps=ends, weights='EMA',
                validation_seed=base.VAL_SEED, fid_images=len(ids), nfe=2 if args.smoke else 50,
                primary='100k FID: fixed minus previous dual_low (Fast30), positive favors fade',
                controls=controls, coefficients={str(s):{
                    k:list(base.schedule('dual_low',loss_point(k,s))) for k in ('fixed','stop20','medium50')}
                    for s in [20000,20001,30000,35000,50000,100000]})
    for filename,value in [('plan.json',plan),('indices.json',dict(fid=ids))]:
        if (out/filename).exists() and read(out/filename)!=value:
            raise ValueError('Run settings changed; use a new run ID')
        base.write_json(out/filename,value)
    print(plan)
    vae = build(cfg.autoencoder).eval().requires_grad_(False).cuda()
    dataset = build(cfg.data.params.train)
    if len(dataset)!=1281167 or dataset.classes!=dev.classes:
        raise ValueError('ImageNet inventory mismatch')
    torch.manual_seed(seed)
    prototype = build(cfg.model)
    flow = build(cfg.trainer.params.flow)
    teacher = DinoV2Teacher().eval().requires_grad_(False).cuda()
    for phase,names in PHASES.items():
        if args.fixed_only and phase=='extra':
            break
        folder = out/phase
        folder.mkdir(exist_ok=True)
        archive = out/('fixed.zip' if phase=='fixed' else 'review.zip')
        if (folder/'done.json').exists() and archive.exists():
            print('Already complete',phase)
            continue
        groups,start,history = load_groups(src,folder,prototype,names,seed,torch.device('cuda'))
        if not 20000<=start<=ends[-1]:
            raise ValueError('Invalid resume step')
        for end in ends:
            if start>end:
                continue
            if start<end:
                train(folder,dataset,groups,start,end,vae,teacher,flow,history,seed,args.smoke)
            base.write_csv(folder/'training.csv',history)
            evaluate(out,phase,end,groups,vae,flow,dev,ids,plan,end==ends[-1])
            start=end
        base.write_json(folder/'done.json',dict(job=os.environ.get('SLURM_JOB_ID'),step=start))
        print('Completed:',phase,archive)
        del groups
        torch.cuda.empty_cache()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,required=True,choices=tuple(SOURCE_JOBS))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--fixed-only',action='store_true')
    parser.add_argument('--run-id',default=os.environ.get('SLURM_JOB_ID'))
    args=parser.parse_args()
    if not args.run_id or not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_id):
        parser.error('Use a simple run ID')
    import fcntl
    out = base.ROOT/'results'/('repa-ablate-'+('smoke-' if args.smoke else '')+str(args.seed)+'-'+args.run_id)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args,out)
