"""Paired one-update probe from a trained Uniform model. Run with one_step_probe.sbatch."""
import argparse
import copy
import csv
import json
import math
from pathlib import Path
import random
import statistics
import sys

import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "patch-forcing"))
METHODS = ("uniform", "hard", "random")
BINS = ("all", "0-0.25", "0.25-0.5", "0.5-0.75", "0.75-1")


def reset_arm(module, optimizer, weights, adam, calls):
    module.model.load_state_dict(weights, strict=True)
    # Adam's step counter may live on the CPU. Do not alias the archived state.
    optimizer.load_state_dict(copy.deepcopy(adam))
    optimizer.zero_grad(set_to_none=True)
    module.selection_calls.copy_(calls)


def one_update(module, optimizer, batches, mode, seed, clip, device):
    module.model.train()
    module.selection_mode = mode
    module.uniform_share = 0.0 if mode == "uniform" else 0.75
    module.selection_seed = seed
    for i, batch in enumerate(batches):
        # Identical VAE samples, patch times, noise and class dropout across arms.
        torch.manual_seed(seed + i)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, _ = module(batch)
        (loss / len(batches)).backward()
    torch.nn.utils.clip_grad_norm_(module.model.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()


@torch.no_grad()
def measure(model, probe, patch):
    model.eval()
    xt, target, t, labels = probe
    velocity, _ = model(x=xt.float(), t=t.float(), y=labels, return_uncertainty=True)
    error = F.avg_pool2d((velocity.float() - target.float()).square().mean(1, keepdim=True),
                         patch).flatten(1)
    if t.shape != error.shape or not torch.isfinite(error).all():
        raise ValueError("Invalid patch errors or noise grid")
    bins = ((1 - t.float()) * 4).long().clamp(0, 3)
    counts = torch.bincount(bins.flatten(), minlength=4)
    sums = torch.stack([error[bins == i].sum(dtype=torch.float64) for i in range(4)])
    counts = torch.cat((counts.sum().view(1), counts))
    if (counts == 0).any():
        raise ValueError("Empty noise bin in probe batch")
    return (torch.cat((sums.sum().view(1), sums)) / counts).tolist(), counts.tolist()


def report(rows, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".csv.tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(output)
    print("bin          Random-Hard MSE (paired SE)     Uniform-Hard MSE (paired SE)")
    for name in BINS:
        selected = [r for r in rows if r["noise_bin"] == name]
        cells = []
        for field in ("random_minus_hard", "uniform_minus_hard"):
            v = [r[field] for r in selected]
            se = statistics.stdev(v) / math.sqrt(len(v))
            cells.append(f"{statistics.mean(v):+.8f} ({se:.8f})")
        print(f"{name:<12} {cells[0]:<31} {cells[1]}")
    print(f"Completed {len(rows) // len(BINS)} paired trials. CSV: {output.resolve()}")


def run(args):
    from jutils import instantiate_from_config
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader, Subset
    from train import add_global_step_setter

    exp = "imnet-pft-b-repa"
    directory = args.root / f"alignment-{args.array_id}-train-{exp}"
    suite = json.loads((directory / "suite.json").read_text())
    record = suite["runs"][exp]
    if suite["status"] != "passed" or record["status"] != "passed":
        raise ValueError("Reference Uniform run did not complete")
    cfg = OmegaConf.load(directory / exp / "config.yaml")
    path = directory / record["checkpoint"]
    ckpt = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    if ckpt["global_step"] != 100000 or cfg.trainer.params.selection_mode != "uniform":
        raise ValueError("Expected the 100k Uniform checkpoint")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    module = instantiate_from_config(cfg.trainer).to(device).eval()
    module.load_state_dict(ckpt["state_dict"], strict=True)
    add_global_step_setter(module)
    module.global_step = ckpt["global_step"]
    optimizer = module.configure_optimizers()["optimizer"]
    adam, = ckpt["optimizer_states"]
    weights = {k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    calls = ckpt["state_dict"]["selection_calls"]
    # Dataset indices are sampled without replacement and have independent RNGs.
    train = instantiate_from_config(cfg.data.params.train)
    val = instantiate_from_config(cfg.data.params.validation)
    manifest = json.loads((directory / exp / "validation_subset.json").read_text())
    excluded = {r["path"] for r in manifest["samples"]}
    val_root = Path(val.images.root)
    pool = [i for i, (p, _) in enumerate(val.images.samples)
            if Path(p).relative_to(val_root).as_posix() not in excluded]
    if len(excluded) != 10000 or len(val) - len(pool) != len(excluded):
        raise ValueError("Cannot isolate the archived 10k FID cohort")
    if len(train) != 1281167 or train.classes != val.classes:
        raise ValueError("Unexpected ImageNet training inventory")
    batch_size = int(suite["settings"]["batch_size"])
    accum = int(suite["settings"]["grad_accum"])
    probe_size = 32
    def batches(dataset, indices, size, seed):
        return iter(DataLoader(Subset(dataset, indices), batch_size=size, num_workers=2,
                               generator=torch.Generator().manual_seed(seed)))
    train_ids = random.Random(args.seed).sample(range(len(train)), args.trials * batch_size * accum)
    dev_ids = random.Random(args.seed + 1).sample(pool, args.trials * probe_size)
    train_iter = batches(train, train_ids, batch_size, args.seed)
    dev_iter = batches(val, dev_ids, probe_size, args.seed + 1)
    rows = []
    print(f"Reference: {path}; seed={args.seed}; trials={args.trials}; update={batch_size}x{accum}; probe={probe_size}")
    for trial in range(args.trials):
        seed = args.seed + 100 * trial
        update = [{k: v.to(device) for k, v in next(train_iter).items()} for _ in range(accum)]
        dev = next(dev_iter)
        torch.manual_seed(seed + 80)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            latent = module.encode(dev["image"].to(device))
            probe = (*module.flow.get_interpolants(x1=latent), dev["label"].to(device))
        patch = module.flow.patch_size[0]
        scores = {}
        for mode in METHODS:
            reset_arm(module, optimizer, weights, adam, calls)
            if mode == "uniform":
                before, counts = measure(module.model, probe, patch)
            one_update(module, optimizer, update, mode, seed, cfg.train_params.clip_grad_norm, device)
            scores[mode], _ = measure(module.model, probe, patch)
        for i, name in enumerate(BINS):
            u, h, r = (scores[m][i] for m in METHODS)
            rows.append(dict(trial=trial + 1, seed=seed, noise_bin=name, patches=counts[i],
                             before=before[i], uniform=u, hard=h, random=r,
                             random_minus_hard=r-h, uniform_minus_hard=u-h))
        print(f"Trial {trial + 1}/{args.trials}: Random-Hard all={scores['random'][0]-scores['hard'][0]:+.8f}", flush=True)
    report(rows, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--array-id", type=int, default=25881870)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--seed", type=int, default=8137)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("Need at least two paired trials")
    run(args)
