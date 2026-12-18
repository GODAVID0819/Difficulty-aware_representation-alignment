"""NYU Torch paired representation experiments. Run from the project root."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import zipfile
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/'patch-forcing'))
from readout import cache_inputs, measure, split_indices, summarize
from intervention import ARMS, evaluate_fid, train


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def write_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def reference_files(root, modes, fid_paths):
    refs = {}
    for arm in modes:
        exp = 'imnet-pft-b-repa' + ('' if arm == 'uniform' else '-'+arm)
        suite = root / ('alignment-25881870-train-'+exp)
        source = suite / exp
        meta = json.loads((suite/'suite.json').read_text())
        run = meta['runs'][exp]
        cohort = json.loads((source/'validation_subset.json').read_text())
        if meta['status'] != 'passed' or run['status'] != 'passed':
            raise ValueError(f'Incomplete reference {exp}')
        if [s['path'] for s in cohort['samples']] != fid_paths:
            raise ValueError(f'Unexpected reference cohort {arm}')
        path = suite / run['checkpoint']
        if not path.is_file():
            raise FileNotFoundError(f'{path} missing. Check PFT_REFERENCE_RESULTS or --arms.')
        refs[arm] = dict(path=str(path.resolve()), size=path.stat().st_size,
                         modified_ns=path.stat().st_mtime_ns)
    return refs


def load_model(cfg, ref, device):
    from jutils import instantiate_from_config
    # Only the user's trusted Lightning outputs from the original 25881870 array.
    ck = torch.load(ref['path'], mmap=True, map_location='cpu', weights_only=False)
    if ck['global_step'] != 100000:
        raise ValueError("Expected a 100k EMA model")
    model = instantiate_from_config(cfg.model)
    model.load_state_dict({k.removeprefix('ema_model.'): v for k,v in ck['state_dict'].items()
                           if k.startswith('ema_model.')}, strict=True)
    return model.eval().requires_grad_(False).to(device)


def run(args, out):
    from omegaconf import OmegaConf
    import patch_flow
    from jutils import instantiate_from_config
    from patch_flow.validation_subset import balanced_validation_indices
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Requires a BF16-capable CUDA allocation')
    device = torch.device('cuda')
    cfg = OmegaConf.load(HERE/'reference.yaml')
    dev = instantiate_from_config(cfg.data.params.validation)
    labels = dev.images.targets
    fid_ids = balanced_validation_indices(labels, 10, 2025)
    paths = [Path(p).relative_to(dev.images.root).as_posix() for p, _ in dev.images.samples]
    fit_ids, test_ids = split_indices(labels, set(fid_ids), args.smoke)
    steps = 2 if args.smoke else 20000
    nfe = 2 if args.smoke else 50
    refs = {}
    if args.task == 'probe':
        refs = reference_files(Path(os.environ['PFT_REFERENCE_RESULTS']), args.arms,
                               [paths[i] for i in fid_ids])
    if args.smoke:
        fid_ids = fid_ids[:64]
    digest = hashlib.sha256()
    for file in sorted([*HERE.glob('*.py'), HERE/'reference.yaml',
                        *(ROOT/'patch-forcing/patch_flow').rglob('*.py')]):
        digest.update(file.read_bytes().replace(b'\r\n', b'\n'))
    plan = dict(task=args.task, seed=args.seed, smoke=args.smoke, weights='EMA',
                arms=list(refs or ARMS), references=refs, code=digest.hexdigest(),
                torch=str(torch.__version__), steps=100000 if refs else steps,
                clean_t=[.25,.5,.75], ridge=1e-3, layers=[4,8,12],
                fit=len(fit_ids), test=len(test_ids), fid_images=0 if refs else len(fid_ids),
                sampler_steps=0 if refs else nfe, val_hash=hashlib.sha256('\n'.join(paths).encode()).hexdigest(),
                primary='noisy+h4 at t=0.50, reference minus arm MSE' if refs else
                        'EMA FID: dino_flip - dino and mlp_flip - mlp, each checked against vanilla')
    manifest = out/'plan.json'
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        raise ValueError('Run settings, sources or references changed. Use a new run ID.')
    write_json(manifest, plan)
    write_json(out/'indices.json', dict(fit=fit_ids, test=test_ids, fid=fid_ids))
    print(json.dumps(plan), flush=True)
    if (out/'done.json').exists() and (out/'review.zip').exists():
        print('Already complete', out)
        return
    vae = instantiate_from_config(cfg.autoencoder).eval().requires_grad_(False).to(device)
    models = {}
    if not refs:
        dataset = instantiate_from_config(cfg.data.params.train)
        if len(dataset) != 1281167 or dataset.classes != dev.classes:
            raise ValueError('ImageNet train inventory mismatch')
        models, flow = train(cfg, dataset, vae, out, args.seed, steps, device, write_csv)
        del dataset
        torch.cuda.empty_cache()
    fit = cache_inputs(vae, dev, fit_ids, device, 491000)
    test = cache_inputs(vae, dev, test_ids, device, 492000)
    rows = []
    for name in plan['arms']:
        path = out/f'images-{name}.csv'
        if not path.exists():
            print('Measuring', name, flush=True)
            model = load_model(cfg, refs[name], device) if refs else models[name]
            write_csv(path, measure(model, name, fit, test, test_ids))
            del model
        with path.open() as stream:
            part = list(csv.DictReader(stream))
        if len(part) != len(test_ids)*24 or any(r['arm'] != name for r in part):
            raise ValueError(f'Invalid readout for {name}')
        rows.extend(part)
    del fit, test
    summary = summarize(rows, 'uniform' if refs else 'vanilla')
    write_csv(out/'probe.csv', summary)
    for row in summary:
        if row['reader'] == 'noisy+h4' and row['clean_t'] == .5:
            print(row, flush=True)
    if not refs:
        scores = {}
        for arm, model in models.items():
            path = out/f'fid-{arm}.json'
            if not path.exists():
                print('Sampling', arm, flush=True)
                value = evaluate_fid(model, vae, flow, dev, fid_ids, nfe, out/f'{arm}.png', device)
                write_json(path, dict(arm=arm, fid=value, samples=len(fid_ids), nfe=nfe, steps=steps))
            scores[arm] = json.loads(path.read_text())['fid']
        results = dict(fid=scores, flip_minus_correct={k:scores[k+'_flip']-scores[k] for k in ('dino','mlp')},
                       vanilla_minus_arm={k:scores['vanilla']-v for k,v in scores.items()}, smoke=args.smoke)
        print(results, flush=True)
        write_json(out/'fid.json', results)
    archive = out/'review.zip'
    with zipfile.ZipFile(out/'review.tmp', 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(out.iterdir()):
            if path.suffix in ('.json','.csv','.png') and path.name != 'done.json':
                bundle.write(path, path.name)
    (out/'review.tmp').replace(archive)
    write_json(out/'done.json', dict(job=os.environ.get('SLURM_JOB_ID'), archive=archive.name))
    print('Completed:', archive, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['probe','flip'])
    parser.add_argument('--run-id', default=os.environ.get('SLURM_JOB_ID'))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--arms', nargs='+', choices=['uniform','hard','random'])
    args = parser.parse_args()
    if args.arms and args.task != 'probe':
        parser.error('--arms applies only to probe')
    args.arms = args.arms or ['uniform','hard','random']
    if len(set(args.arms)) != len(args.arms) or 'uniform' not in args.arms:
        parser.error('Require a unique list that includes uniform')
    if not args.run_id or not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id):
        parser.error('Specify a simple --run-id')
    import fcntl
    out = ROOT/'results'/('mechanism-'+args.task+('-smoke-' if args.smoke else '-')+args.run_id)
    out.mkdir(exist_ok=True, parents=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args, out)
