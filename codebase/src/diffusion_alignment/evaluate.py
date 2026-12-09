"""Evaluate an online PFT checkpoint on identical images and noise at fixed flow times."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import ImageNetFolderDataset
from .difficulty import difficulty_error_correlation
from .flow import interpolate
from .train import autocast_context, build_model
from .vae import FrozenDiffusersVAE


@torch.inference_mode()
def evaluate(checkpoint, val_dir, batch_size, device, seed):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    config = state["config"]
    model = build_model(config["alignment"])
    model.load_state_dict(state["model"])
    step = state["step"]
    del state
    model = model.to(device).eval()
    vae = FrozenDiffusersVAE(config["vae"]).to(device).eval()
    val = ImageNetFolderDataset(val_dir, train=False)
    by_class = [[] for _ in val.classes]
    for idx, label in enumerate(val.images.targets):
        by_class[label].append(idx)
    rng = torch.Generator().manual_seed(seed)
    indices = [ids[torch.randint(len(ids), (), generator=rng).item()] for ids in by_class]
    totals = {level: torch.zeros(2, device=device) for level in (0.25, 0.5, 0.75)}
    torch.manual_seed(seed)
    for batch in DataLoader(val, sampler=indices, batch_size=batch_size, generator=rng):
        clean = vae.encode(batch["image"].to(device))
        noise = torch.randn_like(clean)
        labels = batch["label"].to(device)
        for level, total in totals.items():
            times = clean.new_full((len(labels), model.x_embedder.num_patches), level)
            x, target = interpolate(clean, noise, times, model.patch_size)
            with autocast_context(device):
                velocity, logvar = model(x, times, labels, return_uncertainty=True)
            mse = F.mse_loss(velocity.float(), target.float())
            pearson = difficulty_error_correlation(velocity, target, logvar, model.patch_size)
            total += len(labels) * torch.stack((mse, pearson))
    return dict(step=step, images=len(indices), seed=seed, batch_size=batch_size,
                by_time={t: dict(zip(("velocity_mse", "difficulty_pearson"), (v/len(indices)).tolist()))
                         for t, v in totals.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=6221)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.checkpoint, args.val_dir, args.batch_size, torch.device(args.device),
                              args.seed), indent=2))


if __name__ == "__main__":
    main()
