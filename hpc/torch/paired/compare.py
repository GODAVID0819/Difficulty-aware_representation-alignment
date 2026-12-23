"""Read the two run folders or two milestone zips. Does not require torch."""
import argparse
import json
from pathlib import Path
import zipfile


def read(path, name):
    if path.is_dir():
        return json.loads((path/name).read_text())
    with zipfile.ZipFile(path) as bundle:
        return json.loads(bundle.read(name))


def compare(paths, step):
    runs = []
    for path in paths:
        p = read(path, 'plan.json')
        if p['smoke'] or p['fid_images']!=10000 or p['nfe']!=50:
            raise ValueError('Need production runs')
        result = read(path, f'fid-{step}.json')
        if result['seed']!=p['seed'] or result['step']!=step or result['samples']!=10000:
            raise ValueError('Inconsistent FID metadata')
        if set(result['fid'])!=set(p['through100' if step==100000 else 'through50']):
            raise ValueError('Incomplete FID cohort')
        runs.append((p.pop('seed'),p,read(path,'indices.json'),result['fid']))
    runs.sort(key=lambda x:x[0])
    if [r[0] for r in runs]!=[2025,1002025] or runs[0][1:3]!=runs[1][1:3]:
        raise ValueError('Need two different training seeds, matching plans and same validation images')
    def show(label, vals):
        print(f'{label:<30} {vals[0]:9.3f} {vals[1]:9.3f} {sum(vals)/2:9.3f}')
    print(f'FID-10k @ {step} steps               2025   1002025      mean')
    for k in runs[0][3]:
        show(k,[r[3][k] for r in runs])
    print('Paired differences (negative favors first arm)')
    for a,b in [('dual_low','hard4'),('dual_low','dual_uniform'),('dual_low','uniform4'),
                ('low_fast30','fast30')]:
        if a in runs[0][3]:
            show(a+' - '+b,[r[3][a]-r[3][b] for r in runs])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('paths',nargs=2,type=Path)
    parser.add_argument('--step',type=int,choices=(20000,50000,100000),default=50000)
    args=parser.parse_args()
    compare(args.paths,args.step)
