"""Shard ledger and worker entry point. Slurm monitors need only the standard library."""
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT/"plan.json").read_text())
CODECS = {"vanilla":"vae", "repa":"vae", "rae":"rae", "raev2":"raev2", "raev2_ig":"raev2"}
SPACES = tuple(dict.fromkeys(CODECS.values()))
PREV = ROOT.parent/"20261221_rae_vae_interpolation"
BANK = ROOT.parent/PLAN["inventory"]
MANIFEST = BANK/"results/val_train/images.csv"
CASES = PLAN["cases"]
with MANIFEST.open() as f:
    IMAGES = list(csv.DictReader(f))
assert len(CASES) == 17 and len({q[k] for q in CASES for k in "abc"}) == 51
for case in CASES:
    ids = [case[k] for k in "abc"]
    assert 0 <= ids[0] < ids[2] < len(IMAGES)
    assert len({IMAGES[i]["label"] for i in ids}) == 1
    assert case["name"] == IMAGES[ids[0]]["name"]
assert list(CODECS) == PLAN["denoisers"] and PLAN["alpha"] == .5
assert PLAN["sampler"] == "sde" and PLAN["steps"] == 250 and PLAN["conditioning"] == 1000
assert PLAN["gpus"] == 1 and 0 < PLAN["final_noise"] < min(PLAN["noise"])
assert set(PLAN["seeds"]) == {0,1}
assert all(PLAN["per_proc_batch_size"][k] >= 3 for k in SPACES)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def js(d):
    return json.dumps(d, sort_keys=True, allow_nan=False, separators=(",",":")).encode()


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name+f".{os.getpid()}.partial")
    tmp.write_bytes(data)
    tmp.replace(path)


SOURCES = [MANIFEST]
for folder, names in [
    (ROOT, ["plan.json","environment.sh","driver.py","sample_midpoints.py"]),
    (PREV, ["environment.sh","study.py","paths.py","adapters.py"]),
    (BANK, ["encode.py","environment.sh","plan.json","retrieve.py","examples.py"]),
]:
    SOURCES += [folder/name for name in names]
SIG = sha(js([sha(p.read_bytes()) for p in SOURCES]))
SHARDS = ROOT/"shards"/SIG
RESULTS = ROOT/"results"
SUMMARY = RESULTS/"complete.json"


def tasks():
    for space in SPACES:
        for idx in range(len(CASES)):
            yield (space,"direct",idx,-1,0.)
        for model in PLAN["denoisers"]:
            if CODECS[model] == space:
                for t in PLAN["noise"]:
                    for seed in PLAN["seeds"]:
                        for idx in range(len(CASES)):
                            yield (space,model,idx,seed,t)


def path(task):
    space,model,idx,seed,t = task
    return SHARDS/space/model/f"t{t:.2f}_s{seed}_p{idx:02d}.png"


def write_shard(task, data):
    p = path(task)
    save(p,data)
    save(p.with_suffix(".json"),js(dict(sig=SIG,task=task,sha256=sha(data))))


def valid(task):
    p = path(task)
    try:
        m = json.loads(p.with_suffix(".json").read_text())
        return (m["sig"] == SIG and tuple(m["task"]) == task
                and m["sha256"] == sha(p.read_bytes()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def complete():
    try:
        m = json.loads(SUMMARY.read_text())
        if (m["sig"] != SIG or m["analysis"] != sha((ROOT/"score.py").read_bytes())
                or m["count"] != len(list(tasks())) or not m["outputs"]):
            return False
        return (all(sha((ROOT/name).read_bytes()) == digest for name,digest in m["outputs"].items())
                and all(valid(q) for q in tasks()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run():
    assert os.environ["RUN_SIGNATURE"] == SIG
    job_list = list(tasks())
    pending = [q for q in job_list if not valid(q)]
    print("Shards",len(job_list),"pending",len(pending),Counter(q[1] for q in pending),flush=True)
    import torch
    torch.backends.cuda.matmul.allow_tf32 = PLAN["tf32"]
    torch.backends.cudnn.allow_tf32 = PLAN["tf32"]
    with torch.inference_mode():
        if pending:
            from sample_midpoints import generate
            generate(pending)
        assert all(valid(q) for q in job_list)
        print("Sampling complete. Evaluating against original A, B, C.",flush=True)
        analysis = sha((ROOT/"score.py").read_bytes())
        from score import evaluate
        outputs = evaluate(job_list)
        assert analysis == sha((ROOT/"score.py").read_bytes())
        save(SUMMARY,js(dict(sig=SIG,count=len(job_list),analysis=analysis,
            outputs={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in outputs})))
        print("Finished",len(outputs),"reports and image grids",flush=True)


if __name__=="__main__":
    if sys.argv[1:] == ["resources"]:
        print(*(PLAN[k] for k in ("gpus","cpus_per_gpu","ram_per_gpu_gb","walltime")),SIG)
    elif sys.argv[1:] == ["check"]:
        raise SystemExit(0 if complete() else 3)
    elif sys.argv[1:] == ["status"]:
        print("Verified shards by model",Counter(q[1] for q in tasks() if valid(q)))
        print("Expected",Counter(q[1] for q in tasks()))
    elif sys.argv[1:] == ["run"]:
        # The sampler, scoring process and command line all reference this ledger.
        sys.modules["driver"] = sys.modules[__name__]
        run()
    else:
        raise SystemExit("Choose resources, check, status or run")
