"""One durable result per codec, network, image pair, seed and noise level."""
import hashlib
import json
import math
import os
from pathlib import Path
from itertools import product
import sys

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent/"20261221_rae_vae_interpolation"
SPACES = {"vanilla":"vae","repa":"vae","rae":"rae","raev2":"raev2","raev2_ig":"raev2"}
WORK = Path(os.getenv("REPRO_WORK",f"/scratch/{os.environ['USER']}/imagenet-repro-dec05"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(d):
    return json.dumps(d, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",",":")).encode()


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+f".{os.getpid()}.partial")
    tmp.write_bytes(data)
    tmp.replace(path)


def source(c):
    return WORK/"data/imagenet/val"/f"{c:04d}"/"000.JPEG"


def config():
    cfg = json.loads((ROOT/"plan.json").read_text())
    if cfg["reference"] != json.loads((PARENT/"plan.json").read_text()):
        raise ValueError("Changed reference")
    if not cfg["cases"] or not cfg["denoisers"] or not cfg["seeds"] or not cfg["noise"]:
        raise ValueError("Empty run")
    for k in ["denoisers","seeds","noise","layers","control_grid","grid","controls"]:
        if len(set(cfg[k]))!=len(cfg[k]):
            raise ValueError(f"Duplicate {k}")
    if not set(cfg["denoisers"]) <= SPACES.keys() or cfg["gpus"]<1 or cfg["batch_limit"]<1:
        raise ValueError("Invalid variant or resources")
    for k in ("control_grid","grid"):
        g=cfg[k]
        if g!=sorted(g) or g[0]!=0 or g[-1]!=1 or .5 not in g:
            raise ValueError("Invalid grid")
    if not set(cfg["control_grid"])<=set(cfg["grid"]) or len(cfg["grid"])>cfg["batch_limit"]:
        raise ValueError("Grid must fit in one forward pass")
    if not all(0<cfg["final_noise"]<t<1 for t in cfg["noise"]):
        raise ValueError("Invalid noise grid")
    if not all(1<=n<=28 for n in cfg["layers"]):
        raise ValueError("Invalid SiT block")
    for i,case in enumerate(cfg["cases"]):
        a,b=case["classes"]
        if (a==b)!=bool(case.get("shift")) or not (0<=a<1000 and 0<=b<1000):
            raise ValueError(f"Invalid image pair {i}")
        if case.get("masks") and not case["controls"]:
            raise ValueError("Missing local protocol")
    paths=[ROOT/n for n in ["geometry.py","ledger.py","probe.py","environment.sh"]]
    paths += [PARENT/n for n in ["adapters.py","paths.py","study.py","environment.sh"]]
    cfg["inputs"]={str(c):digest(source(c).read_bytes()) for c in sorted({c for q in cfg["cases"] for c in q["classes"]})}
    cfg["signature"]=digest(encode(cfg)+b"".join(p.read_bytes() for p in paths))
    return cfg


def tasks(cfg):
    # Finish the inexpensive direct comparisons for all codecs before diffusion.
    for space in dict.fromkeys(SPACES[m] for m in cfg["denoisers"]):
        for p,case in enumerate(cfg["cases"]):
            yield (space,"direct",p,None,0.)
    for m in cfg["denoisers"]:
        for p,s,t in product(range(len(cfg["cases"])),cfg["seeds"],cfg["noise"]):
            yield (SPACES[m],m,p,s,t)


def layout(cfg,task):
    """Labels in strip order. Salted controls never replace the linear baseline."""
    space,m,p,s,t=task
    case=cfg["cases"][p]
    entries=[("linear",a) for a in cfg["grid"]]
    if m=="direct":
        entries.extend(("pixels",a) for a in cfg["grid"])
        entries.extend(("encode_blend",a) for a in cfg["grid"])
    if case["controls"]:
        for mode in cfg["controls"]:
            if mode in ("radial","slerp") or (t and mode in ("snr","label_a","label_b")):
                entries.extend((mode,a) for a in cfg["control_grid"])
            elif mode=="patch":
                entries.extend(("patch_"+k,cfg["patch_fraction"]) for k in case["masks"])
            elif mode=="small" and t:
                f=cfg["fraction"]
                entries.extend([("a_toward",f),("a_random",None),("b_toward",1-f),("b_random",None)])
            elif mode not in ("snr","label_a","label_b","small"):
                raise ValueError(mode)
    return entries


def path(cfg,task):
    space,m,p,s,t=task
    return ROOT/"shards"/cfg["signature"]/f"{space}-{m}-p{p}-s{s}-t{t}.json"


def save(cfg,task,png,rows,layers):
    filename=path(cfg,task)
    d=dict(signature=cfg["signature"],task=task,png=digest(png),rows=rows,layers=layers)
    d["hash"]=digest(encode(d))
    write(filename.with_suffix(".png"),png)
    write(filename,encode(d))


def read(cfg,task):
    filename=path(cfg,task)
    try:
        obj=json.loads(filename.read_bytes())
        if obj.pop("hash")!=digest(encode(obj)) or tuple(obj["task"])!=task or obj["signature"]!=cfg["signature"]:
            return None
        rows=obj["rows"]
        if [(r["path"],r["alpha"]) for r in rows] !=layout(cfg,task):
            return None
        if not all(0<=r["top1"]<1000 and math.isfinite(r["margin"]) for r in rows):
            return None
        expected=[(n,a) for n in cfg["layers"] for a in cfg["grid"]] if need_layers(cfg,task) else []
        if [(r["layer"],r["alpha"]) for r in obj["layers"]]!=expected:
            return None
        data=filename.with_suffix(".png").read_bytes()
        if digest(data)!=obj["png"] or not data.startswith(b"\x89PNG\r\n\x1a\n"):
            return None
        if int.from_bytes(data[16:20],"big")!=len(rows)*256 or int.from_bytes(data[20:24],"big")!=256:
            return None
        return obj
    except (KeyError,OSError,ValueError,TypeError,AttributeError):
        return None


def need_layers(cfg,task):
    return task[1] in ("vanilla","repa") and cfg["cases"][task[2]]["controls"]


def completed(cfg):
    return all(read(cfg,t) is not None for t in tasks(cfg))


if __name__=="__main__":
    cfg=config()
    if sys.argv[1:]==["check"]:
        sys.exit(0 if completed(cfg) else 3)
    elif sys.argv[1:]==["resources"]:
        print(cfg["gpus"],cfg["cpus_per_gpu"],cfg["ram_per_gpu_gb"],cfg["walltime"],cfg["signature"])
    elif sys.argv[1:]==["status"]:
        jobs=list(tasks(cfg))
        verified=[t for t in jobs if read(cfg,t)]
        print(f"{len(verified)}/{len(jobs)} verified shards")
        print(f"{sum(len(layout(cfg,t)) for t in verified)}/{sum(len(layout(cfg,t)) for t in jobs)} panel records")
    else:
        sys.exit("Use check, resources or status")

