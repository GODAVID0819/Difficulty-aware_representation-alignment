"""Verify the four PFT-B archives using only the Python standard library."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parents[1]


def records(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def verify(name, package):
    folder = DOCS/name
    plan = json.loads((folder/'plan.json').read_text())
    code = ROOT/'hpc/torch'/package
    digest = hashlib.sha256()
    for f in sorted([*code.glob('*.py'),code/'reference.yaml',*(ROOT/'patch-forcing/patch_flow').rglob('*.py')]):
        digest.update(f.read_bytes().replace(b'\r\n',b'\n'))
    assert digest.hexdigest()==plan['code'], f"Source revision differs for {name}"
    ids = json.loads((folder/'indices.json').read_text())
    assert len(set(sum(ids.values(),[]))) == sum(map(len,ids.values()))
    test = set(map(str,ids['test']))
    assert len(test)==2000 and not plan['smoke']
    info = plan['task']=='info'
    key = ('arm','clean_t','layer' if info else 'reader')
    metrics = ('clean_mse','dino_cos','top1','top5','masked_mse','donor_mse','context_gain') if info else ('mse','cosine','norm_mae')
    summary = records(folder/('information.csv' if info else 'probe.csv'))
    cells = {}
    for f in folder.glob('images-*.csv.gz'):
        with gzip.open(f,'rt',newline='') as stream:
            for row in csv.DictReader(stream):
                k = tuple(row[t] for t in key)
                seen,sums = cells.setdefault(k,(set(),[0.]*len(metrics)))
                assert row['image'] not in seen
                seen.add(row['image'])
                for i,m in enumerate(metrics):
                    sums[i] += float(row[m])
    assert len(summary)==len(cells)==len(plan['arms'])*(18 if info else 24)
    for row in summary:
        seen,sums = cells.pop(tuple(row[t] for t in key))
        assert seen==test
        for m,total in zip(metrics,sums):
            assert math.isclose(total/len(test),float(row[m]),abs_tol=1e-9), (name,m)
    if (folder/'fid.json').exists():
        scores=json.loads((folder/'fid.json').read_text())['fid']
        for arm in plan['arms']:
            record=json.loads((folder/f'fid-{arm}.json').read_text())
            assert (record['fid'],record['steps'],record['samples'],record['nfe'])==(scores[arm],20000,10000,50)
        assert {r['arm'] for r in records(folder/'training.csv') if r['step']=='20000'}==set(plan['arms'])
    print(name,'OK',len(summary)*len(test),'rows')


if __name__ == '__main__':
    for name in ['clean-latent-probe','spatial-flip','information-probe','gradient-calibration']:
        verify(name,'mechanism' if name in ('clean-latent-probe','spatial-flip') else 'followup')
