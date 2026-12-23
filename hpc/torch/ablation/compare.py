"""Compare both seeds using result directories or their fixed.zip / review.zip archives."""
import argparse
import json
from pathlib import Path
import zipfile


def read(path, name):
    if path.is_dir():
        return json.loads((path/name).read_text())
    with zipfile.ZipFile(path) as bundle:
        return json.loads(bundle.read(name))


def compare(paths, step, full):
    results = {}
    cohort = None
    for path in paths:
        plan = read(path, 'plan.json')
        if plan['smoke'] or plan['fid_images']!=10000 or plan['nfe']!=50:
            raise ValueError('Expected production results')
        ids = read(path, 'indices.json')
        signature = (ids,plan['code'],plan['source_hash'],plan['coefficients'],plan['weights'])
        if cohort is not None and cohort!=signature:
            raise ValueError('Runs have different settings')
        cohort = signature
        seed = plan['seed']
        name = ('' if full else 'fixed/')+f'fid-{step}.json'
        try:
            r = read(path,name)
        except (FileNotFoundError,KeyError):
            raise SystemExit(f'{name} not ready in {path}. Use --full only after both extra arms finish.')
        if r['seed']!=seed or r['step']!=step or r['samples']!=10000 or r['smoke']:
            raise ValueError('Invalid FID report')
        h = r['historical']
        results[seed] = dict(hard4=h['hard4'], fast30=h['dual_low'], **r['fid'])
    if set(results)!={2025,1002025}:
        raise ValueError('Need exactly one result per training seed')
    print(f'EMA FID-10k at {step:6d}       2025   1002025       mean')
    def show(k,a,b):
        print(f'{k:<24} {a:9.3f} {b:9.3f} {(a+b)/2:9.3f}')
    for k in results[2025]:
        show(k, results[2025][k],results[1002025][k])
    print('Fast30 = paired dual_low. Positive fixed - fast30 favors removing the deep loss.')
    for a,b in [('fixed','fast30'),('fixed','hard4'),('stop20','fast30'),('medium50','fast30')]:
        if a in results[2025]:
            show(a+' - '+b,*(results[s][a]-results[s][b] for s in (2025,1002025)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('paths', type=Path, nargs=2)
    parser.add_argument('--step', type=int, choices=(50000,100000), default=100000)
    parser.add_argument('--full',action='store_true')
    args = parser.parse_args()
    compare(args.paths,args.step,args.full)
