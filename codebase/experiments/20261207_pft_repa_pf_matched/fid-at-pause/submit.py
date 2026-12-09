"""Resume one snapshot evaluation with an afterany monitor; each sample shard is atomic."""
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from control import ARMS, FINISHED, GPU_QUEUES, command, job_state, worker_ended


def submit(account,*args):
    result=command("sbatch","--parsable",f"--account={account}",f"--chdir={OUT}",
                   f"--output={OUT}/%x-%j.log",*args)
    return result.split(";")[0]


def run(arm,account,partitions,after=None):
    with (OUT/"submit.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if (OUT/"fid50k.paused").exists() and arm in ARMS:
            return
        is_20k = arm in {f"fid20k-{a}" for a in ARMS}
        if is_20k and (OUT / arm.removeprefix("fid20k-") / "fid-20k.json").is_file():
            if all((OUT/a/"fid-20k.json").is_file() for a in ARMS):
                scores = {a: json.loads((OUT/a/"fid-20k.json").read_text())[a] for a in ARMS}
                tmp = OUT / "comparison-20k.tmp"
                tmp.write_text(json.dumps(dict(sorted(scores.items(), key=lambda x: x[1]["fid20k"])), indent=2))
                tmp.replace(OUT / "comparison-20k.json")
            return
        preview = arm == "preview" or is_20k
        if arm == "preview" and (OUT/"comparison-5k.json").exists():
            return
        if not preview and (OUT/arm/"fid.json").exists():
            if all((OUT/a/"fid.json").exists() for a in ARMS):
                summary=json.loads((OUT/"snapshots.json").read_text())
                for a in summary:
                    summary[a].update(json.loads((OUT/a/"fid.json").read_text()))
                baseline = summary["uniform"]["fid50k"]
                for row in summary.values():
                    row["delta_vs_uniform"] = row["fid50k"] - baseline
                summary = dict(sorted(summary.items(), key=lambda item: item[1]["fid50k"]))
                temp=OUT/"comparison.tmp"
                temp.write_text(json.dumps(summary,indent=2))
                temp.replace(OUT/"comparison.json")
            return
        ledger=OUT/"jobs.tsv"
        rows=[line.split() for line in ledger.read_text().splitlines()] if ledger.exists() else []
        prev=next((row for row in reversed(rows) if row[0]==arm),None)
        if prev:
            if (after and after!=prev[1]) or not worker_ended(prev[1]):
                return
            if not after and job_state(prev[2]) not in FINISHED:
                return
        script = OUT/("preview.sbatch" if preview else "run.sbatch")
        worker=submit(account,f"--partition={partitions}",f"--job-name=fidnow-{arm}",str(script),str(OUT),arm)
        wrap=shlex.join(["python3",str(OUT/"submit.py"),arm,account,partitions,worker])
        try:
            monitor=submit(account,f"--dependency=afterany:{worker}",f"--job-name=fidnow-{arm}-watch",
                           "--time=00:08:00","--cpus-per-task=1","--mem=1G",f"--wrap={wrap}")
        except Exception:
            command("scancel",worker)
            raise
        with ledger.open("a") as stream:
            print(arm,worker,monitor,account,partitions,sep="\t",file=stream)
        print(arm,worker,monitor,flush=True)

if __name__=="__main__":
    arm,account,parts,*after=sys.argv[1:]
    assert ((arm=="preview" or arm in {f"fid20k-{a}" for a in ARMS}) and parts=="cpu_short") or arm in ARMS and set(parts.split(",")).issubset({p for a,ps in GPU_QUEUES if a==account for p in ps.split(",")})
    run(arm,account,parts,*after)
