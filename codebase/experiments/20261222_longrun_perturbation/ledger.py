"""Re-use the verified RQ1 probe, with an independent identity for these weights."""
from pathlib import Path
import csv
import json
import sys

from weights import ROOT
sys.path.append(str(ROOT.parent/"20261222_perturbation_rq1"))
import book

ORIGINAL = "0d3a0401a8781bb000dd95c9ebcba504f7bc600dac26f26dc2b16c463ff9c727"
PLAN = ROOT/"plan.json"
MODES = ("reuse-rae", "rerun-both")


def reference():
    ref = book.config()
    if ref["sig"] != ORIGINAL:
        raise ValueError("The original data or probe implementation has changed")
    return ref


def choose(mode):
    if mode not in MODES:
        raise ValueError(mode)
    reference()
    settings = json.loads((book.ROOT/"plan.json").read_text())
    settings.update(purpose="RQ1 long-trained releases", models=["sit_release","rae"],
                    comparisons=[["sit_release","rae"]], primary="base_snr",
                    original_signature=ORIGINAL, mode=mode)
    if PLAN.exists() and json.loads(PLAN.read_text())!=settings:
        raise ValueError("Do not change a running experiment in place")
    book.atomic(PLAN, (json.dumps(settings,indent=2)+"\n").encode())


def config():
    ref = reference()
    files = [ROOT/s for s in ("ledger.py","official_sit.py","weights.py","run_release.py","environment.sh")]
    files.append(ROOT.parents[1]/"src/diffusion_alignment/models/sit.py")
    files.append(ROOT.parents[2]/"irepa/ldm/models/autoencoder.py")
    c = book.config(ROOT, files)
    assert c["original_signature"]==ref["sig"] and c["mode"] in MODES
    assert c["models"]==["sit_release","rae"] and c["primary"]=="base_snr"
    for key,value in ref.items():
        if key not in {"root","sig","purpose","models"} and c[key]!=value:
            raise ValueError("Unmatched reference field: "+key)
    return c


def imported(c):
    """Copy previously verified RAE rows and PNGs without touching the source."""
    if c["mode"]!="reuse-rae":
        return
    ref=reference()
    provenance=[]
    for j in book.tasks(c,["rae"]):
        rows=book.read(ref,j)
        if rows is None:
            raise RuntimeError(f"Invalid RAE source {j}")
        path=book.path(ref,j)
        src=json.loads(path.read_bytes())
        if book.read(c,j)!=rows or json.loads(book.path(c,j).read_bytes())["png"]!=src["png"]:
            book.store(c,j,rows,path.with_suffix(".png").read_bytes())
        if book.read(c,j)!=rows:
            raise RuntimeError(f"Incorrect imported data {j}")
        provenance.append({"source":str(path.relative_to(book.ROOT)),"sha256":src["checksum"],"png":src["png"]})
    book.atomic(c["root"]/"cache"/"rae-import.json",
                book.encode(dict(original=ref["sig"],current=c["sig"],files=provenance)))
    print("Verified original RAE results",len(provenance),flush=True)


def report(c,partial=False):
    book.report(c,partial)
    root=c["root"]/("cache/partial" if partial else "results")
    if not (root/"summary.csv").is_file():
        return
    for filename in ("summary","deltas"):
        src=root/(filename+".csv")
        if src.exists():
            with src.open() as f:
                values=[r for r in csv.DictReader(f) if r["schedule"]=="base_snr" and r["stage"]=="final"]
            book.csv_file(root/(filename+"_matched_snr.csv"),values)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="choose":
        choose(sys.argv[2])
        sys.exit(0)
    c=config()
    if op=="resources":
        print(c["gpus"],c["cpus_per_gpu"],c["ram_per_gpu_gb"],c["walltime"],c["sig"])
    elif op=="check":
        sys.exit(0 if all(book.read(c,j) for j in book.tasks(c)) else 3)
    elif op=="import":
        imported(c)
    elif op=="status":
        for m in c["models"]:
            jobs=list(book.tasks(c,[m]))
            print(m,sum(book.read(c,j) is not None for j in jobs),"/",len(jobs))
    elif op in ("partial","report"):
        report(c,op=="partial")
    else:
        raise ValueError(op)

