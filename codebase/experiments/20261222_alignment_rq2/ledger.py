"""Read state from atomic checkpoint receipts and verified PNG + JSON shards."""
from pathlib import Path
import hashlib
import os
import json
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"20261222_perturbation_rq1"))
import book

DATA = Path("/scratch") / os.environ["USER"] / "datasets/imagenet1k/squashfs"


def config():
    specs = sorted(DATA.glob("train-?????.json"))
    assert sum(json.loads(p.read_bytes())["sample_count"] for p in specs) == 1281167
    files = [ROOT/k for k in ["ledger.py","paired.py","environment.sh","plan.json"]]
    c = book.config(ROOT, files + specs)
    f = c["train"]
    assert f["micro_batch"] * f["accumulate"] == f["global_batch"]
    assert f["time"] == "uniform" and f["precision"] == "bf16"
    return c


def directory(c,m):
    return c["root"]/"checkpoints"/c["sig"]/m


def checksum(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(8<<20), b""):
            h.update(block)
    return h.hexdigest()


def receipt(c,m,name,deep=False):
    p = directory(c,m)/name
    try:
        obj = json.loads(p.with_suffix(".json").read_bytes())
        if (obj["model"] == m and obj["sig"] == c["sig"] and
            obj["bytes"] == p.stat().st_size and 0 < obj["step"] <= c["train"]["updates"]
            and (name!="ema.pt" or obj["step"]==c["train"]["updates"])
            and (not deep or obj["sha256"] == checksum(p))):
            return obj
    except (KeyError,TypeError,OSError,ValueError):
        pass


def candidates(c,m):
    slots = ["resume0.pt","resume1.pt"]
    choices = [(obj["step"],slot) for slot in slots if (obj:=receipt(c,m,slot))]
    return sorted(choices, reverse=True)


def finished(c):
    return all(receipt(c,m,"ema.pt") for m in c["models"]) and all(book.read(c,j) for j in book.tasks(c))


if __name__=="__main__":
    c = config()
    mode = sys.argv[1]
    if mode=="resources":
        print(c["gpus"],c["cpus_per_gpu"],c["ram_per_gpu_gb"],c["walltime"],c["sig"])
    elif mode=="check":
        sys.exit(0 if finished(c) else 3)
    elif mode=="status":
        for m in c["models"]:
            last = receipt(c,m,"ema.pt")
            step = last["step"] if last else max(candidates(c,m),default=(0,None))[0]
            jobs = list(book.tasks(c,[m]))
            print(m,"saved updates",step,"/",c["train"]["updates"],
                  "probe",sum(book.read(c,j)!=None for j in jobs),"/",len(jobs))
    elif mode in ["report","partial"]:
        if mode=="report" and not finished(c):
            raise ValueError("Incomplete job")
        book.report(c,mode=="partial")
    else:
        raise ValueError(mode)

