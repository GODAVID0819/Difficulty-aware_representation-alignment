"""Matched ImageNet update probes. submit/summary require only Python's standard library."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[2]
EXP = "imnet-pft-b-repa"
STAGES = (20000, 60000, 100000)
SEEDS = (3781, 14783, 28433, 54251)
TRIALS, DEV_SIZE = 16, 64
HORIZONS = (1, 8)
ARMS = ("uniform", "hard", "random", "easy")
BINS = ("all", "0-0.25", "0.25-0.5", "0.5-0.75", "0.75-1")
ARRAY = 25881870
DEFAULT_ROOT = Path("/scratch") / os.environ.get("USER", Path.home().name) / "torch-imagenet-alignment-669ccde/results/torch"


def reference(root, step):
    source = root / f"alignment-{ARRAY}-train-{EXP}" / EXP
    suite = json.loads((source.parent / "suite.json").read_text())
    run = suite["runs"][EXP]
    if suite["status"] != "passed" or run["status"] != "passed":
        raise ValueError("Incomplete Uniform reference")
    filename = f"step{step:06d}.ckpt"
    candidates = [source / "checkpoints" / filename]
    if not candidates[0].is_file():
        inventory = source / "checkpoint_inventory.json"
        if inventory.is_file():
            candidates.extend(Path(r["source_path"]) for r in json.loads(inventory.read_text())
                              if Path(r["source_path"]).name == filename and Path(r["source_path"]).is_absolute())
        project = root.parents[1]
        logs = project / "patch-forcing/logs/nyu-torch" / EXP / source.parent.name
        candidates.extend(sorted(logs.glob(f"*/{ARRAY}/checkpoints/{filename}")))
    found = {p.resolve() for p in candidates if p.is_file() and p.stat().st_size}
    if len(found) != 1:
        raise ValueError(f"Expected one {filename} for Uniform, found {found}; searched {candidates}")
    return source, found.pop()


def submit(root):
    job = PROJECT / "hpc/torch/probe_study.sbatch"
    if not (job.parent / "one_step_probe.py").is_file():
        raise FileNotFoundError("Missing hpc/torch/one_step_probe.py")
    for step in STAGES:
        print("Reference", step, reference(root, step)[1], flush=True)
    (PROJECT / "hpc/logs").mkdir(exist_ok=True)
    output = subprocess.check_output(
        ["sbatch", "--parsable", str(job)], cwd=PROJECT,
        env=dict(os.environ, PFT_REFERENCE_RESULTS=str(root)), text=True)
    job_id = output.strip().split(";")[0]
    print("Study:", job_id)
    print(f"Results: results/probe-study-{job_id}/summary.csv")


def schedules(train_count, labels, group):
    # Shared permutation, disjoint pools between cohorts; same images at every checkpoint.
    ntrain = TRIALS * HORIZONS[-1] * 64
    train = random.Random(90631).sample(range(train_count), len(SEEDS) * ntrain)
    train = train[group*ntrain:(group+1)*ntrain]
    rng = random.Random(71023)
    buckets = defaultdict(list)
    for i, label in labels:
        buckets[label].append(i)
    if len(buckets) != 1000 or min(map(len, buckets.values())) < 5:
        raise ValueError("Incomplete held-out class coverage")
    for bucket in buckets.values():
        rng.shuffle(bucket)
    dev = []
    while len(dev) < len(SEEDS)*TRIALS*DEV_SIZE:
        classes = sorted(buckets)
        rng.shuffle(classes)
        dev.extend(buckets[c].pop() for c in classes)
    ndev = TRIALS * DEV_SIZE
    dev = dev[group*ndev:(group+1)*ndev]
    local = random.Random(SEEDS[group])
    local.shuffle(train)
    local.shuffle(dev)
    return train, dev


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def run_stage(root, step, tasks, out, smoke=False):
    import torch
    from torch.utils.data import DataLoader, Subset
    from one_step_probe import measure, one_update, reset_arm
    from jutils import instantiate_from_config
    from omegaconf import OmegaConf
    from train import add_global_step_setter

    src, path = reference(root, step)
    cfg = OmegaConf.load(src / "config.yaml")
    if (cfg.trainer.params.selection_mode, cfg.trainer.params.selection_fraction,
        cfg.trainer.params.repa_normalization, cfg.data.params.batch_size,
        cfg.train_params.accumulate_grad_batches) != ("uniform", 0.25, "selected", 16, 4):
        raise ValueError("Unexpected archived training settings")
    ckpt = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    if ckpt["global_step"] != step:
        raise ValueError(f"Unexpected checkpoint step in {path}")
    torch.manual_seed(SEEDS[0])
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    module = instantiate_from_config(cfg.trainer).to(device).eval()
    module.load_state_dict(ckpt["state_dict"], strict=True)
    add_global_step_setter(module)
    opt = module.configure_optimizers()["optimizer"]
    adam, = ckpt["optimizer_states"]
    weights = {k[6:]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    calls = ckpt["state_dict"]["selection_calls"]
    train = instantiate_from_config(cfg.data.params.train)
    val = instantiate_from_config(cfg.data.params.validation)
    excluded = {r["path"] for r in json.loads((src / "validation_subset.json").read_text())["samples"]}
    pool = [(i, c) for i, (p,c) in enumerate(val.images.samples)
            if Path(p).relative_to(val.images.root).as_posix() not in excluded]
    if (len(train), len(val), len(excluded), len(pool)) != (1281167, 50000, 10000, 40000) or train.classes != val.classes:
        raise ValueError("Unexpected ImageNet splits")
    def loader(dataset, indices, size, rng_seed):
        return iter(DataLoader(Subset(dataset, indices), batch_size=size, num_workers=2,
                               generator=torch.Generator().manual_seed(rng_seed)))
    for task in tasks:
        group = task % len(SEEDS)
        seed = SEEDS[group]
        train_ids, dev_ids = schedules(len(train), pool, group)
        trains = loader(train, train_ids, 16, seed)
        devs = loader(val, dev_ids, 32, seed+1)
        rows = []
        for trial in range(1 if smoke else TRIALS):
            base = seed * 10000 + trial * 100
            updates = [[{k: v.to(device) for k, v in next(trains).items()} for _ in range(4)]
                       for _ in range(HORIZONS[-1])]
            probes = []
            torch.manual_seed(base+80)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(DEV_SIZE//32):
                    batch = next(devs)
                    latent = module.encode(batch["image"].to(device))
                    probes.append((*module.flow.get_interpolants(x1=latent), batch["label"].to(device)))
            def evaluate():
                results = [measure(module.model, p, module.flow.patch_size[0]) for p in probes]
                counts = [sum(n[i] for _, n in results) for i in range(len(BINS))]
                return [sum(v[i]*n[i] for v,n in results)/counts[i] for i in range(len(BINS))], counts
            after = {}
            for arm in ARMS:
                reset_arm(module, opt, weights, adam, calls)
                if arm == "uniform":
                    before, counts = evaluate()
                for u, batches in enumerate(updates, 1):
                    module.global_step = step+u-1
                    opt.zero_grad(set_to_none=True)
                    one_update(module, opt, batches, arm, base+8*(u-1), cfg.train_params.clip_grad_norm, device)
                    if u in HORIZONS:
                        after[arm,u], _ = evaluate()
            dev_slice = dev_ids[trial*DEV_SIZE:(trial+1)*DEV_SIZE]
            train_slice = train_ids[trial*512:(trial+1)*512]
            pairing = hashlib.sha256(json.dumps([train_slice,dev_slice,base]).encode()).hexdigest()
            for h in HORIZONS:
                for i, b in enumerate(BINS):
                    rows.append(dict(step=step,seed=seed,trial=trial+1,pairing=pairing,updates=h,
                                     noise_bin=b,patches=counts[i],before=before[i],
                                     **{arm:after[arm,h][i] for arm in ARMS}))
            print(f"{step=} {seed=} trial={trial+1} random-hard={after['random',8][0]-after['hard',8][0]:+.8f}", flush=True)
        write_csv(out / f"task-{task}.csv", rows)

def run_all(root, out):
    for stage_index, step in enumerate(STAGES):
        first = stage_index * len(SEEDS)
        tasks = [task for task in range(first, first + len(SEEDS))
                 if not (out / f"task-{task}.csv").is_file()]
        if tasks:
            print(f"Uniform checkpoint {step}: {len(tasks)} cohorts to run", flush=True)
            run_stage(root, step, tasks, out)
    summarize(out)



def summarize(out):
    # Each trial repeats across checkpoints and arms. Pair stages before computing uncertainty.
    groups = defaultdict(dict)
    pairs = {}
    for task in range(len(STAGES)*len(SEEDS)):
        step, seed = STAGES[task//len(SEEDS)], SEEDS[task%len(SEEDS)]
        with (out/f"task-{task}.csv").open() as f:
            records = list(csv.DictReader(f))
        if len(records) != TRIALS*len(HORIZONS)*len(BINS):
            raise ValueError(f"Incomplete task {task}")
        for r in records:
            trial, h, b = int(r["trial"]),int(r["updates"]),r["noise_bin"]
            key = seed,trial
            group = groups[step,h,b]
            if ((int(r["step"]),int(r["seed"])) != (step,seed) or h not in HORIZONS or b not in BINS
                or not 1 <= trial <= TRIALS or key in group or int(r["patches"]) < 1
                or pairs.setdefault(key,r["pairing"]) != r["pairing"]):
                raise ValueError(f"Invalid pairing or cell in task {task}")
            values = {arm: float(r[arm]) for arm in ARMS}
            if not all(math.isfinite(x) for x in [float(r["before"]),*values.values()]):
                raise ValueError("Nonfinite MSE")
            group[key] = values
    rows = []
    for step in (*STAGES, "mean"):
        stages = STAGES if step == "mean" else (step,)
        for h in HORIZONS:
            for b in BINS:
                for control in ("random","uniform","easy"):
                    values = [statistics.mean(groups[s,h,b][k][control]-groups[s,h,b][k]["hard"] for s in stages)
                              for k in sorted(pairs)]
                    n = len(values)
                    if n != TRIALS*len(SEEDS):
                        raise ValueError("Missing trial pairs")
                    mean = statistics.mean(values)
                    # t(63) two-sided 95%; conditional on this training run.
                    margin = 1.99834 * statistics.stdev(values) / math.sqrt(n)
                    rows.append(dict(step=step,updates=h,noise_bin=b,delta=control+"_minus_hard",
                                     pairs=n,mean=mean,lo95=mean-margin,hi95=mean+margin,
                                     hard_win_fraction=sum(x>0 for x in values)/n))
    write_csv(out/"summary.csv", rows)
    for r in rows:
        if r["updates"] == 8 and r["noise_bin"] == "all" and r["delta"] == "random_minus_hard":
            print(f"{str(r['step']):>6}  Random-Hard = {r['mean']:+.8f}  95% interval [{r['lo95']:+.8f}, {r['hi95']:+.8f}]")
    print("Primary = mean across the three fixed checkpoints at 8 updates; all secondary cells:",out/"summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("submit")
    actions.add_parser("all").add_argument("output", type=Path)
    sub = actions.add_parser("run")
    sub.add_argument("task", type=int, choices=range(12))
    sub.add_argument("output", type=Path)
    sub.add_argument("--smoke", action="store_true")
    actions.add_parser("summary").add_argument("output",type=Path)
    args = parser.parse_args()
    root = Path(os.environ.get("PFT_REFERENCE_RESULTS", DEFAULT_ROOT))
    if args.action == "submit":
        submit(root)
    elif args.action == "run":
        run_stage(root, STAGES[args.task // len(SEEDS)], [args.task], args.output, args.smoke)
    elif args.action == "all":
        run_all(root, args.output)
    else:
        summarize(args.output)
