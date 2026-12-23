"""Audit the six PFT-B jobs. Run with Python 3.10+ from any working directory."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / 'hpc/torch'
JOBS = ['depth', 'strong', 'targets', 'long', 'noise', 'early']


# The archive keeps the original job digests. The public files use portable scratch paths.
PUBLIC_DIGESTS = {
    "9c27d09dd03c8f8c76e1f9cee330cff6f783991dda01779b685108b01c7bde1d": "b6a83a004d2acbb35f315cf90dd7b37d0b8d6530491a139b02388ca7f023400b",
    "ee9bf49425913549730f96f7f8c4476117e78a27d62cfbf360950a7d3a10d1e3": "b2ac1f10efbca3813596132413cd7519f87dfad279cf0881ab3298e75230c970"
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def source_digest(task):
    files = [*(BASE/'depth').glob('*.py'), BASE/'depth/reference.yaml',
             *(ROOT/'patch-forcing/patch_flow').rglob('*.py')]
    if task not in ('depth', 'strong'):
        files.append(BASE/'extend/run.py')
    if task in ('noise', 'early'):
        files += [BASE/'schedule/experiment.py', BASE/'schedule/reference-long.json']
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.read_bytes().replace(b'\r\n', b'\n'))
    return digest.hexdigest()


def verify_probe(folder, plan, test):
    strong = plan['task'] == 'strong'
    keys = ['arm', 'clean_t', 'layer' if strong else 'reader']
    fields = (['clean_mse', 'dino_cos', 'top1', 'top5', 'masked_mse', 'donor_mse', 'context_gain']
              if strong else ['mse', 'cosine', 'norm_mae'])
    cells = {}
    for file in folder.glob('images-*.csv.gz'):
        with gzip.open(file, 'rt', newline='') as stream:
            for r in csv.DictReader(stream):
                k = tuple(r[x] for x in keys)
                seen, sums = cells.setdefault(k, (set(), [0.]*len(fields)))
                idx = int(r['image'])
                assert idx not in seen and r['arm'] in plan['arms'], (file, k, idx)
                seen.add(idx)
                for i, field in enumerate(fields):
                    sums[i] += float(r[field])
    table = records(folder / ('information.csv' if strong else 'probe.csv'))
    assert len(cells) == len(table) == len(plan['arms'])*(18 if strong else 24)
    for r in table:
        seen, sums = cells.pop(tuple(r[x] for x in keys))
        assert seen == test
        for field, total in zip(fields, sums):
            assert abs(total / len(test) - float(r[field])) < 1e-9, (folder, field)
    return len(table)*len(test)


def main():
    if not __debug__:
        raise RuntimeError('Run without -O so checks are enabled')
    ids = read(HERE/'depth/indices.json')
    test = set(ids['test'])
    assert len(test) == 2000 and len(ids['fid']) == 10000
    scores = {}
    for task in JOBS:
        folder = HERE/task
        p = read(folder/'plan.json')
        assert p['task'] == task and not p['smoke'] and p['weights'] == 'EMA'
        assert p.get('seed', p.get('source_seed')) == 2025
        assert source_digest(task) == PUBLIC_DIGESTS.get(p['code'], p['code']), f'Source mismatch: {task}'
        cohort = read(folder/'indices.json')
        assert len(set(sum(cohort.values(), []))) == sum(map(len, cohort.values()))
        if task == 'strong':
            assert set(cohort['fid_excluded']) == set(ids['fid'])
        else:
            assert cohort == ids and p['fid_images'] == 10000
            for step in p.get('milestones', [20000]):
                stem = 'fid' if task == 'depth' else f'fid-{step}'
                result = read(folder/(stem + '.json'))
                assert set(result['fid']) == set(p['arms']) and not result['smoke']
                for arm, value in result['fid'].items():
                    record = read(folder / f'{stem}-{arm}.json')
                    assert record['arm'] == arm and record['samples'] == 10000
                    assert record['nfe'] == 50 and record.get('step', record.get('steps')) == step
                    assert record['fid'] == value and math.isfinite(value)
                scores[p['job'], step] = result['fid']
                if task == 'early':
                    assert result['historical_fid'] == scores[27083726, step]
            assert result == read(folder/'fid.json')
        count = verify_probe(folder, p, test)
        print(task, p['job'], count, 'rows OK')
    table = records(HERE/'schedule-fid.csv')
    assert len(table) == 24
    for row in table:
        job, step = int(row['job']), int(row['step'])
        arm = row['method'].lower().replace(' ', '_')
        arm = {'fade80':'fade', 'uniform':'dino_12' if job == 27083726 else 'uniform'}.get(arm,arm)
        val = scores[job, step][arm]
        ref = scores[27083726 if step==100000 else 27194838, step]
        assert float(row['FID10k']) == val
        assert float(row['delta_vs_vanilla']) == val - ref['vanilla']
        assert float(row['delta_vs_uniform']) == val - ref.get('uniform', ref.get('dino_12'))
    for a,b in [('uniform','dino_12'),('vanilla','vanilla')]:
        assert scores[27194838,50000][a] == scores[27083726,50000][b]
    print('All plans, source hashes, cohorts, probe means and FID records agree.')


if __name__ == '__main__':
    main()
