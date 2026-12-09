"""Submit each GPU worker with an afterany monitor. Run again to reconcile jobs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

OUT = Path(__file__).resolve().parent
GPU_QUEUES = (
    ("torch_pr_41_cilvr", "a100_cilvr"),
    ("torch_pr_41_courant", "l40s_courant,h200_courant,b200_courant_short"),
    ("torch_pr_41_tandon_advanced", "a100_tandon,h200_tandon"),
    ("torch_pr_41_general", "l40s_public,h200_public"),
)
ARMS = ("uniform", "hard", "easy", "random")
FINISHED = {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "NODE_FAIL", "BOOT_FAIL",
            "OUT_OF_MEMORY", "PREEMPTED", "DEADLINE", "REVOKED", "SPECIAL_EXIT"}


def command(*argv):
    return subprocess.check_output(argv, text=True).strip()


def done(stage):
    path = OUT / stage / "done.json"
    if not path.is_file():
        return False
    result = json.loads(path.read_text())
    expected = 20000 if stage == "warmup" else 100000
    return result["step"] == expected and (path.parent / result["checkpoint"]).is_file()


def job_state(job):
    rows = command("sacct", "-X", "-nP", "-j", job, "-o", "JobIDRaw,State")
    for row in rows.splitlines():
        ident, state = row.split("|")[:2]
        if ident == job and state:
            return state.split()[0].rstrip("+")
    return "UNKNOWN"


def worker_ended(job):
    live = command("squeue", "--me", "-h", "-o", "%i").splitlines()
    return job not in live and job_state(job) in FINISHED


def select_queue(accounts):
    profile = OUT / "resource-profile.json"
    if profile.exists():
        selected = json.loads(profile.read_text())
        return selected["account"], selected["partition"], selected["gpus"]
    options = [(account, part, n) for account, parts in GPU_QUEUES if account in accounts
               for part in parts.split(",") for n in (1,2)]

    def forecast(option):
        account, part, n = option
        args = ["sbatch", "--test-only", f"--account={account}", f"--partition={part}",
                f"--gres=gpu:{n}", f"--cpus-per-task={6*n}", f"--mem={48*n}G", str(OUT/"run.sbatch")]
        probe = subprocess.run(args, capture_output=True, text=True)
        match = re.search(r"to start at ([0-9T:-]{19})", probe.stdout + probe.stderr)
        if probe.returncode == 0 and match:
            return datetime.fromisoformat(match[1]).timestamp(), option
        return None

    with ThreadPoolExecutor(max_workers=3) as pool:
        estimates = [x for x in pool.map(forecast, options) if x]
    if not estimates:
        raise RuntimeError("No eligible Slurm start estimate")
    earliest = min(t for t, _ in estimates)
    _, (account, part, n) = min((x for x in estimates if x[0] <= earliest+600),
                                key=lambda x: (-x[1][2], x[0], options.index(x[1])))
    tmp = profile.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(account=account, partition=part, gpus=n, estimates=estimates), indent=2))
    tmp.replace(profile)
    return account, part, n


def submit_job(account, *args):
    out = command("sbatch", "--parsable", f"--account={account}", f"--chdir={OUT}",
                  f"--output={OUT}/%x-%j.log", *args)
    job = out.split(";")[0]
    if not job.isdigit():
        raise RuntimeError(f"Unexpected sbatch result {out!r}")
    return job


def record(stage, attempt, job, monitor, account, partitions):
    with (OUT / "jobs.tsv").open("a") as stream:
        stream.write(f"{stage}\t{attempt}\t{job}\t{monitor}\t{account}\t{partitions}\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(stage, attempt, job, monitor, flush=True)


def watch(stage, job, account):
    wrapped = shlex.join(["python3", str(OUT / "control.py"), "--after", stage, job])
    return submit_job(account, f"--job-name=pfmatch-{stage}-watch", "--cpus-per-task=1", "--mem=1G",
                      "--time=00:10:00", f"--dependency=afterany:{job}", f"--wrap={wrapped}")


def ensure(stage, records, triggering_monitor, accounts):
    if done(stage):
        return
    attempt = 0
    if stage in records:
        attempt, job, monitor, account, partitions = records[stage]
        if not worker_ended(job):
            # Reattach a monitor if it was interrupted while the worker survived.
            if job_state(monitor) in FINISHED:
                record(stage, attempt, job, watch(stage, job, account), account, partitions)
            return
        if monitor != triggering_monitor and job_state(monitor) not in FINISHED:
            return  # the existing monitor owns this retry
    account, partitions, n = select_queue(accounts)
    worker = submit_job(account, f"--partition={partitions}", f"--job-name=pfmatch-{stage}",
                        f"--gres=gpu:{n}", f"--cpus-per-task={6*n}", f"--mem={48*n}G",
                        str(OUT / "run.sbatch"), str(OUT), stage, str(n))
    try:
        monitor = watch(stage, worker, account)
    except Exception:
        command("scancel", worker)
        raise
    record(stage, attempt+1, worker, monitor, account, partitions)


def reconcile(after=None):
    if after:
        for _ in range(45):
            if worker_ended(after[1]):
                break
            time.sleep(4)
        else:
            raise RuntimeError(f"Cannot verify terminal state of worker {after[1]}")
    with (OUT / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (OUT / "training.paused").exists():
            return
        stages = ARMS if done("warmup") else ("warmup",)
        if all(done(s) for s in stages):
            return
        accounts = command("sshare", "-U", "-nP", "-o", "Account").splitlines()
        accounts = {line.split("|")[0].strip() for line in accounts}
        records = {}
        ledger = OUT / "jobs.tsv"
        if ledger.exists():
            for row in ledger.read_text().splitlines():
                stage, attempt, job, monitor, account, partitions = row.split("\t")
                records[stage] = int(attempt), job, monitor, account, partitions
        if after and (after[0] not in records or records[after[0]][1] != after[1]):
            return
        for stage in stages:
            ensure(stage, records, os.environ.get("SLURM_JOB_ID") if after else None, accounts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--after", nargs=2, metavar=("STAGE", "WORKER"))
    args = parser.parse_args()
    # A transient Slurm RPC error during fan-out can be retried idempotently.
    for attempt in range(3):
        try:
            reconcile(args.after)
            break
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            time.sleep(5)
