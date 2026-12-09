"""Continue the paired ImageNet PFT-B experiment from its uniform 2k state."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from pilot import (
    ARMS, METRICS, OUT, ImageNetFolderDataset, build, evaluate, latest, report,
    sample_fid, save, summarize, train_segment, write_json,
)

FORK = 20_000
MILESTONES = (30_000, 50_000, 100_000)
INTERVAL = 1_000


def load_start(stage, directory, trainer, optimizer, scheduler):
    try:
        step = latest(directory, trainer, optimizer, scheduler)
    except RuntimeError as error:
        if not str(error).startswith("No valid checkpoint remains"):
            raise
        step = None
    if step is None:
        source, expected = ((OUT / "seed/uniform", 2000) if stage == "warmup"
                            else (OUT / "warmup", FORK))
        step = latest(source, trainer, optimizer, scheduler)
        if step != expected:
            raise RuntimeError(f"Expected step {expected} in {source}, found {step}")
    if scheduler.last_epoch != step or any(int(v["step"]) != step for v in optimizer.state.values()):
        raise RuntimeError(f"Optimizer or scheduler disagrees with step {step}")
    return step


def compare_when_ready(parent, step):
    with (parent / "summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if all((parent / arm / "result.json").is_file() for arm in ARMS):
            summarize(parent, fork_step=FORK)
            if step == MILESTONES[-1]:
                summary = json.loads((parent / "summary.json").read_text())
                write_json(OUT / "summary.json", dict(summary, step=step))


def assess(stage, step, trainer, val, ids):
    parent = OUT / "evaluation" / f"step-{step:06d}"
    directory = parent / stage
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / "result.json").is_file():
        values = evaluate(trainer, val, ids)
        report(directory, values, ids)
        fid = sample_fid(trainer, val, ids, directory)
        write_json(directory / "result.json", {
            "step": step, "fid_1000": fid, "means_by_t": dict(zip(METRICS, values.mean(0).T.tolist())),
        })
    if stage != "warmup":
        compare_when_ready(parent, step)


def run(stage):
    directory = OUT / stage
    directory.mkdir(exist_ok=True)
    target = FORK if stage == "warmup" else MILESTONES[-1]
    trainer = build("cuda", config_dir=directory)
    opts = trainer.configure_optimizers()
    optimizer, scheduler = opts["optimizer"], opts["lr_scheduler"]
    step = load_start(stage, directory, trainer, optimizer, scheduler)
    print(f"Restored {stage} at optimizer step {step}, target {target}, EMA disabled", flush=True)
    train = ImageNetFolderDataset("/imagenet/train", train=False)
    val = ImageNetFolderDataset("/imagenet/val", train=False)
    assert train.classes == val.classes and (len(train), len(val)) == (1281167, 50000)
    assert np.all(np.asarray(val.images.targets).reshape(1000, 50) == np.arange(1000)[:, None])
    ids = (50*np.arange(1000) + np.random.default_rng(6221).integers(0, 50, 1000)).tolist()

    while True:
        if (stage == "warmup" and step == FORK) or (stage != "warmup" and step in MILESTONES):
            assess(stage, step, trainer, val, ids)
        if step == target:
            break
        if step > target:
            raise RuntimeError(f"Checkpoint {step} exceeds target {target}")
        end = min(step + INTERVAL, target)
        train_segment(trainer, train, optimizer, scheduler, stage, step, end)
        step = end
        save(directory, step, trainer, optimizer, scheduler)
        # Keep milestone checkpoints and two most recent restart points.
        for path in sorted(directory.glob("step-*.pt"))[:-2]:
            if int(path.stem.split("-")[-1]) not in (FORK, *MILESTONES):
                path.unlink()
    write_json(directory / "done.json", {
        "step": step, "checkpoint": f"step-{step:06d}.pt", "ema_rate": 0,
        "policy": "uniform" if stage == "warmup" else stage,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("warmup", *ARMS))
    run(parser.parse_args().stage)
