"""Compare archived 100k EMA models on identical noisy latents and Uniform-defined regions."""
import argparse
import csv
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "patch-forcing"))


def patch_groups(scores, t):
    # Same stable descending rank as the training selector. The last quartile is easy.
    ranks = scores.argsort(dim=1, descending=True, stable=True).argsort(dim=1)
    quarter = scores.shape[1] // 4
    region = torch.ones_like(ranks)
    region[ranks < quarter] = 0
    region[ranks >= scores.shape[1] - quarter] = 2
    noise_bin = ((1 - t.float()) * 4).long().clamp(0, 3)
    return noise_bin * 3 + region


def load_part(config, state, prefix):
    from jutils import instantiate_from_config
    part = instantiate_from_config(config)
    weights = {name.removeprefix(prefix): value for name, value in state.items() if name.startswith(prefix)}
    part.load_state_dict(weights, strict=True)
    return part.eval().cuda()


def accumulate_batch(totals, models, xt, target, t, labels, features, patch_size):
    from patch_flow.repa import select_patch_mask
    # Evaluate the reference first so callers can pass the models in any order.
    for mode in ("uniform", "hard", "random"):
        velocity, logvar, projected = models[mode](x=xt, t=t, y=labels, return_uncertainty=True, return_z=True)
        if mode == "uniform":
            _, scores = select_patch_mask(logvar, patch_size[0])
            groups = patch_groups(scores, t).flatten().cpu()
        error = F.avg_pool2d((velocity.float() - target.float()).square().mean(1, keepdim=True),
                             patch_size).flatten().cpu()
        gap = (1 - F.cosine_similarity(projected.float(), features.float(), dim=-1)).flatten().cpu()
        totals[mode][0] += torch.bincount(groups, minlength=12)
        for row, values in enumerate((error, gap), start=1):
            totals[mode][row] += torch.bincount(groups, weights=values.double(), minlength=12)


@torch.inference_mode()
def analyze(root, array_id, output):
    from jutils import instantiate_from_config
    from omegaconf import OmegaConf
    import patch_flow  # register config resolvers

    models = {}
    for mode in ("uniform", "hard", "random"):
        experiment = "imnet-pft-b-repa" + ("" if mode == "uniform" else "-" + mode)
        suite_dir = root / f"alignment-{array_id}-train-{experiment}"
        suite = json.loads((suite_dir / "suite.json").read_text())
        run = suite["runs"][experiment]
        if suite["status"] != "passed" or run["status"] != "passed" or suite["settings"]["steps"] != 100000:
            raise ValueError(f"Incomplete reference run: {suite_dir}")
        source = suite_dir / experiment
        cfg = OmegaConf.load(source / "config.yaml")
        manifest = json.loads((source / "validation_subset.json").read_text())
        checkpoint = torch.load(suite_dir / run["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
        if checkpoint["global_step"] != 100000:
            raise ValueError("Expected the 100k checkpoint")
        state = checkpoint["state_dict"]
        models[mode] = load_part(cfg.model, state, "ema_model.")
        if mode == "uniform":
            reference = manifest
            teacher = load_part(cfg.trainer.params.teacher, state, "teacher.")
            vae = load_part(cfg.autoencoder, state, "first_stage.")
            flow = instantiate_from_config(cfg.trainer.params.flow)
            data = instantiate_from_config(cfg.data)
            data.setup(None)
            if reference != data.validation_manifest or len(reference["samples"]) != 10000:
                raise ValueError("Reconstructed validation cohort differs from the 10k reference")
        elif manifest != reference:
            raise ValueError(f"{mode} validation images differ from Uniform")
        del state, checkpoint

    torch.manual_seed(2025)
    totals = {mode: torch.zeros(3, 12, dtype=torch.float64) for mode in models}
    for batch in data.val_dataloader():
        images = batch["image"].cuda()
        labels = batch["label"].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xt, target, t = flow.get_interpolants(x1=vae.encode(images))
            features = teacher(images)
            accumulate_batch(totals, models, xt, target, t, labels, features, flow.patch_size)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "noise_min", "noise_max", "uniform_region", "patch_count",
                         "mean_velocity_mse", "mean_dino_cosine_gap"])
        for mode, stats in totals.items():
            if stats[0].sum().item() != 10000 * 256 or not torch.isfinite(stats).all():
                raise RuntimeError(f"Incomplete or nonfinite diagnostic: {mode}")
            for group in range(12):
                count = int(stats[0, group])
                values = (stats[1:, group] / count).tolist() if count else ["", ""]
                writer.writerow([mode, (group // 3) / 4, (group // 3 + 1) / 4,
                                 ("hard", "middle", "easy")[group % 3], count, *values])
    temporary.replace(output)
    print(output.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--array-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root, args.array_id, args.output)
