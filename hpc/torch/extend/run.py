"""Block-12 target ablation and paired long-horizon training."""
import argparse
import csv
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'depth'
ROOT = HERE.parents[2]
sys.path.insert(0, str(BASE))
from study import write_csv, write_json, finish
from intervention import backward, evaluate_fid
from readout import patches, cache_inputs, measure, split_indices, summarize

TARGETS = ('vanilla','dino_12','shuffle','global_mean','wrong_image','mlp_12')
LONG = ('vanilla','dino_12','fade','boost')


def weight(name, step):
    if name == 'vanilla':
        return 0.
    if name == 'fade':
        u = min(1., max(0., (step-20000)/60000))
        return .25*(1+math.cos(math.pi*u))
    if name == 'boost':
        return .5 + .81*min(1., max(0., (step-20000)/5000))
    return .5


def controls(tokens, key):
    b, n, c = tokens.shape
    assert b > 1
    rng = torch.Generator().manual_seed(9000000+key)
    perm = torch.stack([torch.randperm(n, generator=rng) for _ in range(b)]).to(tokens.device)
    return dict(shuffle=tokens.gather(1, perm.unsqueeze(-1).expand(-1,-1,c)),
                global_mean=tokens.mean(1,keepdim=True).expand_as(tokens),
                wrong_image=tokens.roll(1,0))


class Order(Dataset):
    def __init__(self, dataset, start, end):
        self.dataset = dataset
        self.start = start
        n = len(dataset)
        parts = []
        while start < end:
            epoch, offset = divmod(start,n)
            take = min(n-offset,end-start)
            order = torch.randperm(n, generator=torch.Generator().manual_seed(2025+epoch))
            parts.append(order[offset:offset+take])
            start += take
        self.indices = torch.cat(parts)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        i = int(self.indices[j])
        epoch = (self.start+j)//len(self.dataset)
        torch.random.default_generator.manual_seed(5002025+i+epoch*len(self.dataset))
        return self.dataset[i]


def restore(path, arms, mlp, fork):
    ck = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    if fork:
        if ck['step'] != 20000 or ck['depths']['dino_12'] != 12 or ck['depths']['vanilla'] is not None:
            raise ValueError('Expected depth 20k checkpoint')
    elif tuple(ck['arms']) != tuple(arms):
        raise ValueError('Unexpected checkpoint arms')
    mlp.load_state_dict(ck['target'])
    for name, group in arms.items():
        src = 'dino_12' if fork and name != 'vanilla' else name
        for item, state in zip(group, ck['arms'][src], strict=True):
            # Adam can retain CPU step counters by reference. Never share them across forks.
            if isinstance(item, torch.optim.Optimizer):
                state = deepcopy(state) if fork else state
            item.load_state_dict(state)
    return ck['step'], [] if fork else ck['history']


def save(path, arms, mlp, step, history):
    tmp = path.with_suffix('.tmp')
    torch.save(dict(step=step, history=history, target=mlp.state_dict(),
                    arms={k:[x.state_dict() for x in g] for k,g in arms.items()}), tmp)
    tmp.replace(path)


def evaluate(out, step, arms, flow, vae, dev, ids, nfe, final):
    scores = {}
    for name, (_, model, _) in arms.items():
        path = out/f'fid-{step}-{name}.json'
        if not path.exists():
            print('Sampling', step, name)
            value = evaluate_fid(model, vae, flow, dev, ids['fid'], nfe, out/f'{step}-{name}.png', torch.device('cuda'))
            write_json(path, dict(step=step, arm=name, fid=value, samples=len(ids['fid']), nfe=nfe))
        scores[name] = json.loads(path.read_text())['fid']
    report = dict(step=step, fid=scores, samples=len(ids['fid']), smoke=nfe==2,
                  minus_dino12={k:v-scores['dino_12'] for k,v in scores.items()})
    print(report)
    write_json(out/f'fid-{step}.json', report)
    if final:
        write_json(out/'fid.json', report)
        fit = cache_inputs(vae,dev,ids['fit'],torch.device('cuda'),491000)
        test = cache_inputs(vae,dev,ids['test'],torch.device('cuda'),492000)
        rows = []
        for name, (_, model, _) in arms.items():
            path = out/f'images-{name}.csv'
            if not path.exists():
                write_csv(path,measure(model,name,fit,test,ids['test']))
            with path.open() as stream:
                rows.extend(csv.DictReader(stream))
        write_csv(out/'probe.csv',summarize(rows,'dino_12'))


def run(args,out):
    from omegaconf import OmegaConf
    from jutils import instantiate_from_config as build
    from patch_flow.validation_subset import balanced_validation_indices
    from patch_flow.repa import DinoV2Teacher
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_bf16_supported()
    device = torch.device('cuda')
    long = args.task == 'long'
    names = LONG if long else TARGETS
    milestones = ([1,2] if long else [2]) if args.smoke else ([50000,100000] if long else [20000])
    cfg = OmegaConf.load(BASE/'reference.yaml')
    torch.manual_seed(2025)
    dev = build(cfg.data.params.validation)
    labels = dev.images.targets
    fid = balanced_validation_indices(labels,10,2025)
    fit,test = split_indices(labels,set(fid),args.smoke)
    ids = dict(fit=fit,test=test,fid=fid[:64] if args.smoke else fid)
    source = Path(os.environ.get('DEPTH_SOURCE', Path('/scratch') / os.environ.get('USER', Path.home().name) / 'repa-depth/results/repa-depth-26997680'))
    fork = long and not args.smoke and not args.fresh
    digest = hashlib.sha256()
    for file in sorted([Path(__file__), *BASE.glob('*.py'), BASE/'reference.yaml',
                        *(ROOT/'patch-forcing/patch_flow').rglob('*.py')]):
        digest.update(file.read_bytes().replace(b'\r\n', b'\n'))
    plan = dict(task=args.task,seed=2025,arms=list(names),source=str(source) if fork else None,
                code=digest.hexdigest(),milestones=milestones,smoke=args.smoke,torch=str(torch.__version__),
                layer=12,weights='EMA',fid_images=len(ids['fid']),sampler_steps=2 if args.smoke else 50,
                primary='fade minus dino_12 at 100k' if long else 'shuffle minus dino_12 at 20k',
                coefficients={str(s):{k:weight(k,s) for k in names} for s in [20000,25000,50000,80000,100000]})
    for file,value in [('plan.json',plan),('indices.json',ids)]:
        if (out/file).exists() and json.loads((out/file).read_text()) != value:
            raise ValueError('Run changed. Use a new --run-id')
        write_json(out/file,value)
    print(plan)
    if (out/'done.json').exists() and (out/'review.zip').exists():
        return
    path = out/'training.pt'
    if fork and not path.exists():
        old = json.loads((source/'plan.json').read_text())
        if (old['task'],old['seed'],old['steps'],old['coefficients']['dino_12'],old['smoke']) != ('depth',2025,20000,.5,False) or json.loads((source/'indices.json').read_text()) != ids:
            raise ValueError('Incompatible source')
    vae = build(cfg.autoencoder).eval().requires_grad_(False).to(device)
    dataset = build(cfg.data.params.train)
    assert len(dataset)==1281167 and dataset.classes==dev.classes
    torch.manual_seed(2025)
    prototype = build(cfg.model)
    flow = build(cfg.trainer.params.flow)
    teacher = DinoV2Teacher().eval().requires_grad_(False).to(device)
    torch.manual_seed(2002025)
    mlp = nn.Sequential(nn.Linear(16,1024,bias=False), nn.GELU(),
                        nn.Linear(1024,768,bias=False)).eval().requires_grad_(False).to(device)
    arms = {}
    for name in names:
        model = deepcopy(prototype).to(device).train()
        if name != 'vanilla':
            model.encoder_depth = 12
        arms[name] = model, deepcopy(model).requires_grad_(False).eval(), torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0.)
    start,history = 0,[]
    if path.exists():
        start,history = restore(path,arms,mlp,False)
    elif fork:
        start,history = restore(source/'training.pt',arms,mlp,True)
    print('Starting at',start)
    for end in milestones:
        if end < start:
            continue
        if start < end:
            train(dataset,arms,vae,teacher,mlp,flow,start,end,history,out,long,args.smoke)
        write_csv(out/'training.csv',history)
        evaluate(out,end,arms,flow,vae,dev,ids,plan['sampler_steps'],end==milestones[-1])
        start=end
    finish(out)


def train(dataset,arms,vae,teacher,mlp,flow,start,end,history,out,long,smoke):
    from patch_flow.trainer import update_ema
    seed,device = 2025,torch.device('cuda')
    schedule = Order(dataset, start*64, end*64)
    loader = iter(DataLoader(schedule, batch_size=16, num_workers=4, pin_memory=True,
                             generator=torch.Generator().manual_seed(seed)))
    tic = time.monotonic()
    for step in range(start+1, end+1):
        point = (25000 if step==1 else 80000) if smoke and long else step
        weights = {name:weight(name,point) for name in arms}
        lr = 1e-4 * min(1., (step-1)/1000.)
        log = step in (1, 2, 10) or step % 100 == 0 or step == end
        totals = torch.zeros((len(arms), 3), device=device)
        diagnostics = {}
        for model, _, opt in arms.values():
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr'] = lr
        for micro in range(4):
            key = 4*(step-1)+micro
            batch = next(loader)
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            torch.manual_seed(seed + 100000 + key)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
                z = vae.encode(images)
                xt, ut, times = flow.get_interpolants(x1=z)
                tokens = teacher(images).float()
                target = {k:tokens if weights[k] else None for k in arms}
                if not long:
                    target.update(controls(tokens,key))
                    with torch.autocast('cuda',enabled=False):
                        target['mlp_12'] = mlp(patches(z))
            for j, (name, (model, _, _)) in enumerate(arms.items()):
                torch.manual_seed(seed + 600000 + key)
                values, diag = backward(model, (xt, ut, times, labels), target[name], log and micro == 0, weights[name])
                totals[j] += values/4
                if micro == 0:
                    diagnostics[name] = diag
        for model, ema, opt in arms.values():
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            update_ema(ema, model, decay=.9999)
        if log:
            for name, (mse, sigma, align) in zip(arms, totals.tolist()):
                row = dict(step=step, arm=name, layer=12 if name!="vanilla" else None, weight=weights[name], lr=lr, mse=mse, sigma=sigma, neg_cos=align,
                           mse_grad=None, align_grad=None, cosine=None,
                           b4_mse_grad=None, b4_align_grad=None, b4_cosine=None)
                row.update(diagnostics[name])
                history.append(row)
            print(f'update {step}/{end}  elapsed {time.monotonic()-tic:.1f}s  MSE', totals[:,0].tolist())
            write_csv(out/'training.csv', history)
        if step % 500 == 0 or step == end or step == 10:
            save(out/'training.pt', arms, mlp, step, history)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task',choices=['targets','long'])
    parser.add_argument('--run-id',default=os.environ.get('SLURM_JOB_ID'))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--fresh',action='store_true')
    args = parser.parse_args()
    if not args.run_id or not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_id):
        parser.error('Specify a simple --run-id')
    import fcntl
    out = ROOT/'results'/('repa-'+args.task+('-smoke-' if args.smoke else '-')+args.run_id)
    out.mkdir(exist_ok=True,parents=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args,out)
