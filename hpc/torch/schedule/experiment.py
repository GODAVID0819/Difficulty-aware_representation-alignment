"""Noise-dependent patch alignment and earlier removal of block-12 REPA."""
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
from torch.nn import functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEPTH = HERE.parent / 'depth'
EXTEND = HERE.parent / 'extend'
sys.path[:0] = [str(EXTEND), str(DEPTH), str(ROOT/'patch-forcing')]
from run import Order, restore, save
from study import write_csv, write_json, finish
from intervention import gradients, evaluate_fid
from readout import cache_inputs, measure, split_indices, summarize

NOISE = ('vanilla', 'uniform', 'high', 'mid', 'low', 'high_only')
CUTOFF = {'stop20': 20000, 'fast30': 30000, 'medium50': 50000}
SEED = 2025
PRIOR = HERE/'reference-long.json'


def coefficient(name, step):
    if name == 'vanilla':
        return 0.
    if name not in CUTOFF or step <= 20000:
        return .5
    if step >= CUTOFF[name]:
        return 0.
    return .25 * (1 + math.cos(math.pi * (step - 20000) / (CUTOFF[name] - 20000)))


def patch_weights(name, times):
    """t is the clean coefficient. Normalize over images AND patches together."""
    t = times.detach().float()
    if name == 'high':
        raw = 1 - t
    elif name == 'mid':
        raw = 4 * t * (1 - t)
    elif name == 'low':
        raw = t
    elif name == 'high_only':
        raw = (t < .5).float()
    elif name == 'uniform' or name in CUTOFF:
        return torch.ones_like(t)
    else:
        raise ValueError(name)
    # A completely empty hard mask contributes zero, never an unrelated target.
    return raw / raw.mean().clamp_min(1e-12)


def backward(model, inputs, tokens, name, coeff, diagnose):
    from patch_flow.diagonal_gaussian import DiagonalGaussian
    xt, ut, times, labels = inputs
    active = coeff > 0
    trace, hooks, diag = {}, [], {}
    if active and diagnose:
        for layer in (4, 12):
            def capture(module, args, output, idx=layer):
                trace[idx] = output
            hooks.append(model.blocks[layer-1].register_forward_hook(capture))
    try:
        with torch.autocast(xt.device.type, dtype=torch.bfloat16, enabled=xt.is_cuda):
            result = model(x=xt, t=times, y=labels, return_uncertainty=True, return_z=active)
            velocity, logvar = result[:2]
            mse = (velocity-ut).square().mean()
            sigma = DiagonalGaussian(mean=velocity.detach(), std=(.5*logvar).exp()).nll(ut).mean()
            align = mse.new_zeros(())
            if active:
                if tokens.shape != result[2].shape or times.shape != tokens.shape[:2]:
                    raise ValueError('Expected matching [image, patch] axes')
                weights = patch_weights(name, times)
                losses = -F.cosine_similarity(result[2].float(), tokens.float(), dim=-1)
                align = (weights * losses).mean()
            loss = mse + .01*sigma + coeff*align
        if trace:
            diag = gradients(mse, coeff*align, trace, 12)
            diag.update(patch_mean=float(weights.mean()), active_fraction=float((weights > 0).float().mean()),
                        weighted_t=float((times*weights).sum()/weights.sum().clamp_min(1e-12)))
        (loss/4).backward()
        return torch.stack([mse.detach(), sigma.detach(), align.detach()]).float(), diag
    finally:
        for hook in hooks:
            hook.remove()


def train(dataset, arms, vae, teacher, mlp, flow, start, end, history, out, smoke):
    from patch_flow.trainer import update_ema
    schedule = Order(dataset, start*64, end*64)
    loader = iter(DataLoader(schedule, batch_size=16, num_workers=4, pin_memory=True,
                             generator=torch.Generator().manual_seed(SEED)))
    tic = time.monotonic()
    for step in range(start+1, end+1):
        # Early smoke loads the real fork and exercises both teacher paths.
        point = {20001: 25000, 20002: 50000}.get(step, step) if smoke else step
        coefs = {name: coefficient(name, point) for name in arms}
        need_teacher = any(coefs.values())
        lr = 1e-4 * min(1., (step-1)/1000.)
        log = step in (1, 2, 10, 20001) or step % 100 == 0 or step == end
        totals = torch.zeros((len(arms), 3), device='cuda')
        diagnostics = {}
        for model, _, opt in arms.values():
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr'] = lr
        for micro in range(4):
            key = 4*(step-1)+micro
            batch = next(loader)
            images, labels = batch['image'].cuda(), batch['label'].cuda()
            torch.manual_seed(SEED + 100000 + key)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                z = vae.encode(images)
                xt, ut, times = flow.get_interpolants(x1=z)
                tokens = teacher(images).float() if need_teacher else None
            for j, (name, (model, _, _)) in enumerate(arms.items()):
                torch.manual_seed(SEED + 600000 + key)
                values, diag = backward(model, (xt, ut, times, labels), tokens, name,
                                        coefs[name], log and micro == 0)
                totals[j] += values/4
                if micro == 0:
                    diagnostics[name] = diag
        for model, ema, opt in arms.values():
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            update_ema(ema, model, decay=.9999)
        if log:
            for name, (mse, sigma, align) in zip(arms, totals.tolist()):
                row = dict(step=step, arm=name, layer=12 if name!='vanilla' else None,
                           weight=coefs[name], lr=lr, mse=mse, sigma=sigma, neg_cos=align,
                           mse_grad=None, align_grad=None, cosine=None, b4_mse_grad=None,
                           b4_align_grad=None, b4_cosine=None, patch_mean=None,
                           active_fraction=None, weighted_t=None)
                row.update(diagnostics[name])
                history.append(row)
            print(f'update {step}/{end}  elapsed {time.monotonic()-tic:.1f}s  MSE', totals[:,0].tolist())
            write_csv(out/'training.csv', history)
        if step % 500 == 0 or step == end or step in (10, 20001):
            save(out/'training.pt', arms, mlp, step, history)


def report_fid(scores, step, n, prior):
    result = dict(step=step, samples=n, smoke=n != 10000, fid=scores)
    if prior:
        result['historical_job'] = prior['job']
        result['historical_fid'] = prior['fid'][str(step)]
        refs = {k:result['historical_fid'][k] for k in ('vanilla','dino_12','fade')}
    else:
        refs = {k:scores[k] for k in ('uniform','vanilla','stop20') if k in scores}
    for name, ref in refs.items():
        result['minus_'+name] = {k:s-ref for k,s in scores.items()}
    return result


def evaluate(out, step, arms, flow, vae, dev, ids, nfe, prior, final):
    device = torch.device('cuda')
    scores = {}
    for name, (_, model, _) in arms.items():
        path = out/f'fid-{step}-{name}.json'
        if not path.exists():
            print('Sampling', step, name)
            fid = evaluate_fid(model, vae, flow, dev, ids['fid'], nfe, out/f'{step}-{name}.png', device)
            write_json(path, dict(step=step, arm=name, fid=fid, samples=len(ids['fid']), nfe=nfe))
        scores[name] = json.loads(path.read_text())['fid']
    report = report_fid(scores, step, len(ids['fid']), prior)
    print(report)
    write_json(out/f'fid-{step}.json', report)
    if final:
        write_json(out/'fid.json', report)
        fit = cache_inputs(vae, dev, ids['fit'], device, 491000)
        test = cache_inputs(vae, dev, ids['test'], device, 492000)
        rows = []
        for name, (_, model, _) in arms.items():
            path = out/f'images-{name}.csv'
            if not path.exists():
                write_csv(path, measure(model, name, fit, test, ids['test']))
            with path.open() as stream:
                part = list(csv.DictReader(stream))
            if len(part) != len(ids['test'])*24 or any(r['arm'] != name for r in part):
                raise ValueError(f'Invalid readout for {name}')
            rows.extend(part)
        write_csv(out/'probe.csv', summarize(rows, 'uniform' if 'uniform' in arms else 'stop20'))

def check_source(source, ids, prior):
    old = json.loads((source/'plan.json').read_text())
    if (old['task'], old['seed'], old['steps'], old['coefficients']['dino_12'],
        old['alignment_layers']['dino_12'], old['smoke']) != ('depth', SEED, 20000, .5, 12, False):
        raise ValueError('Need original depth job 26997680, not the 100k checkpoint')
    if json.loads((source/'indices.json').read_text()) != ids:
        raise ValueError('Source validation split differs')
    if old['code'] != prior['depth_code']:
        raise ValueError('Source training code differs from the historical control')


def run(args, out):
    from omegaconf import OmegaConf
    from jutils import instantiate_from_config as build
    from patch_flow.validation_subset import balanced_validation_indices
    from patch_flow.repa import DinoV2Teacher
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Requires BF16 CUDA')
    early = args.task == 'early'
    names = tuple(CUTOFF) if early else NOISE
    milestones = [50000,100000] if early else [20000,50000]
    if args.smoke:
        milestones = [20001,20002] if early else [1,2]
    cfg = OmegaConf.load(DEPTH/'reference.yaml')
    torch.manual_seed(SEED)
    dev = build(cfg.data.params.validation)
    labels = dev.images.targets
    fid = balanced_validation_indices(labels, 10, SEED)
    fit, test = split_indices(labels, set(fid), False)
    ids = dict(fit=fit, test=test, fid=fid)
    path = out/'training.pt'
    source = None
    prior = None
    if early:
        source = Path(os.environ.get('DEPTH_SOURCE', Path('/scratch') / os.environ.get('USER', Path.home().name) / 'repa-depth/results/repa-depth-26997680'))
        prior = json.loads(PRIOR.read_text())
        if hashlib.sha256(json.dumps(ids,sort_keys=True).encode()).hexdigest() != prior['indices_sha256']:
            raise ValueError('Historical FID cohort differs')
        if not path.exists():
            check_source(source,ids,prior)
    if args.smoke:
        ids = dict(fit=fit[:32], test=test[:16], fid=fid[:64])
        prior = None
    digest = hashlib.sha256()
    for file in sorted([Path(__file__), PRIOR, EXTEND/'run.py', *DEPTH.glob('*.py'),
                        DEPTH/'reference.yaml', *(ROOT/'patch-forcing/patch_flow').rglob('*.py')]):
        digest.update(file.read_bytes().replace(b'\r\n', b'\n'))
    plan = dict(task=args.task, seed=SEED, arms=list(names), source=str(source) if early else None,
                code=digest.hexdigest(), milestones=milestones, smoke=args.smoke, torch=str(torch.__version__),
                layer=12, weights='EMA', fid_images=len(ids['fid']), sampler_steps=2 if args.smoke else 50,
                historical_job=prior['job'] if prior else None, batch_size=64,
                primary='stop20 minus historical vanilla at 100k' if early else 'high minus uniform at 50k',
                patch_rule='uniform' if early else 'unit mean per 16 x 256 microbatch; t is clean fraction',
                coefficients={str(s):{k:coefficient(k,s) for k in names}
                              for s in [20000,20001,25000,30000,35000,50000,100000]})
    for file, value in [('plan.json',plan), ('indices.json',ids)]:
        if (out/file).exists() and json.loads((out/file).read_text()) != value:
            raise ValueError('Run settings changed. Use a new --run-id')
        write_json(out/file, value)
    print(plan)
    if (out/'done.json').exists() and (out/'review.zip').exists():
        print('Already complete', out)
        return
    vae = build(cfg.autoencoder).eval().requires_grad_(False).cuda()
    dataset = build(cfg.data.params.train)
    if len(dataset)!=1281167 or dataset.classes!=dev.classes:
        raise ValueError('ImageNet inventory mismatch')
    torch.manual_seed(SEED)
    prototype = build(cfg.model)
    flow = build(cfg.trainer.params.flow)
    # Kept only to read and write the existing depth checkpoint schema.
    torch.manual_seed(SEED + 2000000)
    mlp = nn.Sequential(nn.Linear(16,1024,bias=False), nn.GELU(),
                        nn.Linear(1024,768,bias=False)).eval().requires_grad_(False)
    arms = {}
    for name in names:
        model = deepcopy(prototype).cuda().train()
        if name != 'vanilla':
            model.encoder_depth = 12
        arms[name] = (model, deepcopy(model).requires_grad_(False).eval(),
                      torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.))
    start, history = 0, []
    if path.exists():
        start, history = restore(path, arms, mlp, False)
    elif early:
        start, history = restore(source/'training.pt', arms, mlp, True)
    if not (20000 if early else 0) <= start <= milestones[-1]:
        raise ValueError('Unexpected checkpoint step')
    print('Starting at',start)
    teacher = None
    for end in milestones:
        if end < start:
            continue
        if start < end:
            if teacher is None and (not early or start < 50000):
                teacher = DinoV2Teacher().eval().requires_grad_(False).cuda()
            train(dataset, arms, vae, teacher, mlp, flow, start, end, history, out, args.smoke)
        write_csv(out/'training.csv', history)
        if early and end >= 50000:
            teacher = None
        evaluate(out, end, arms, flow, vae, dev, ids, plan['sampler_steps'], prior, end==milestones[-1])
        start = end
    finish(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=['noise','early'])
    parser.add_argument('--run-id', default=os.environ.get('SLURM_JOB_ID'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not args.run_id or not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id):
        parser.error('Specify a simple --run-id')
    import fcntl
    out = ROOT/'results'/('repa-'+args.task+('-smoke-' if args.smoke else '-')+args.run_id)
    out.mkdir(exist_ok=True, parents=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args, out)
