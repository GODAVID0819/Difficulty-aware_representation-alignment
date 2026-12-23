"""Integrity, resume and paired summaries for the controlled image interventions."""
from pathlib import Path
from itertools import product
from collections import defaultdict
import json, os, csv, io, hashlib, math, statistics

ROOT=Path(__file__).resolve().parent
REF=ROOT.parent/"20261221_rae_vae_interpolation"
WORK=Path(os.environ.get("REPRO_WORK",f"/scratch/{os.environ['USER']}/imagenet-repro-dec05"))
NAMES=["base"]+[kind+"_"+mode for kind in ["move","color"] for mode in
               ["true","permuted","random","permuted_matched","random_matched"]]
STAGES=["direct","first","final"]
def encode(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,ensure_ascii=False,separators=(",",":")).encode()

def sha(data):
    return hashlib.sha256(data).hexdigest()

def atomic(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.partial")
    tmp.write_bytes(data)
    tmp.replace(path)

def source(i):
    return WORK/"data/imagenet/val"/f"{i:04d}"/"000.JPEG"

def config(root=ROOT,extra=()):
    cfg=json.loads((root/"plan.json").read_text())
    files=[ROOT/n for n in ["book.py","edits.py","probe.py","environment.sh","plan.json"]]
    files += [REF/n for n in ["adapters.py","study.py","paths.py","environment.sh"]]
    files.append(ROOT.parent/"20261222_interpolation_mechanisms"/"geometry.py")
    files += list(extra)
    cfg["images"]={str(i):sha(source(i).read_bytes()) for i in cfg["classes"]}
    cfg["sig"]=sha(encode(cfg)+b''.join(p.read_bytes() for p in files))
    cfg["root"]=root
    assert cfg["gpus"]==1 and len(NAMES)*2<=cfg["batch_limit"]
    return cfg

def tasks(c,models=None):
    for m,scene,idx,s,t in product(models or c["models"],c["scenes"],range(len(c["classes"])),c["seeds"],c["noise"]):
        yield (m,scene,idx,s,t)

def path(c,job):
    return c["root"]/"shards"/c["sig"]/("-".join(map(str,job))+".json")

def store(c,j,rows,png):
    f=path(c,j)
    obj=dict(task=list(j),sig=c["sig"],rows=rows,png=sha(png))
    obj["checksum"]=sha(encode(obj))
    atomic(f.with_suffix(".png"),png)
    atomic(f,encode(obj))

def read(c,j):
    f=path(c,j)
    try:
        obj=json.loads(f.read_bytes())
        if obj.pop("checksum")!=sha(encode(obj)) or obj["sig"]!=c["sig"] or list(j)!=obj["task"]:
            return
        rows=obj["rows"]
        if [(r["stage"],r["schedule"],r["edit"]) for r in rows]!=[
              (a,b,e) for a in STAGES for b in (["none"] if a=="direct" else ["fixed","base_snr"]) for e in NAMES]:
            return
        if any(not math.isfinite(r["rgb_rmse"]) for r in rows):
            return
        img=f.with_suffix(".png").read_bytes()
        if (sha(img)==obj["png"] and img[:8]==b"\x89PNG\r\n\x1a\n"
            and int.from_bytes(img[16:20],"big")==256*len(NAMES)
            and int.from_bytes(img[20:24],"big")==256*5):
            return rows
    except (OSError,TypeError,KeyError,ValueError):
        return

def csv_file(f,rows):
    if not rows:return
    b=io.StringIO()
    w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for a in rows for k in a)))
    w.writeheader()
    w.writerows(rows)
    atomic(f,b.getvalue().encode())

def report(c,partial=False):
    rows=[]
    jobs=list(tasks(c))
    count=0
    for job in jobs:
        group=read(c,job)
        if group is None:
            if partial:continue
            raise ValueError(f"Missing {job}")
        count+=1
        m,scene,i,s,t=job
        for x in group:
            if x["stage"]=="direct" and (t!=c["noise"][0]): continue
            rows.append(dict(model=m,scene=scene,image=c["classes"][i],seed=s,t=t if x["stage"]!="direct" else 0.,**x))
    print(count,'/',len(jobs),'verified',len(rows),'records after deduplication')
    if not rows:return
    out=c["root"]/("cache/partial" if partial else "results")
    csv_file(out/"measurements.csv",rows)
    keys=["model","scene","t","stage","schedule","edit"]
    fields=["rgb_projection","latent_projection","rgb_rmse","relative_error","latent_gain","outside_rmse","red_dx","red_mass","edit_rms","input_rms","relative_edit","snr","actual_t"]
    def group_avgs(rows,keys,n):
        groups=defaultdict(list)
        for r in rows:groups[tuple(r[k] for k in keys)].append(r)
        for u,items in groups.items():
            a=dict(zip(keys,u))
            a[n]=len(items)
            for field in fields:
                xs=[z[field] for z in items if z[field] is not None]
                a[field]=statistics.mean(xs) if xs else None
            yield a
    by_image=[x for x in group_avgs(rows,keys+["image"],"seeds")
              if x["seeds"]==len(c["seeds"])]
    csv_file(out/"by_image.csv",by_image)
    csv_file(out/"summary.csv",list(group_avgs(by_image,keys,"images")))
    contrasts=[]
    for a,b in c.get("comparisons",[["vanilla","rae"],["vanilla","repa"]]):
        ix={tuple(x[k] for k in keys[1:]+["image"]):x for x in by_image if x["model"]==a}
        for r in by_image:
            z=ix.get(tuple(r[k] for k in keys[1:]+["image"]))
            if r["model"]!=b or z is None:continue
            u={k:r[k] for k in keys+["image"]}
            u["model"]=b+" minus "+a
            for f in fields:u[f]=r[f]-z[f] if r[f]!=None and z[f]!=None else None
            contrasts.append(u)
    csv_file(out/"deltas.csv",list(group_avgs(contrasts,keys,"images")))
    atomic(out/"coverage.json",encode(dict(verified=count,total=len(jobs),complete=count==len(jobs),signature=c["sig"])))
