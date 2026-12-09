"""Frozen PFT-B paired context interventions on the staged ImageNet validation set."""
import argparse
import os
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import ImageFolder

from evaluate import crop, load_pf
from patch_flow.flow_pf import compute_xt_patched

GRID = 16
PATCH = 2
BATCH = 10
DRAWS = 2
RING = torch.tensor([-17, -16, -15, -1, 1, 15, 16, 17])
INTERIOR = torch.tensor([16 * y + x for y in range(1, 15) for x in range(1, 15)])


def select_targets(clean, ids):
    # Remove each channel's image-wide mean before comparing 2x2 latent patches.
    patches = F.unfold(clean - clean.mean((2, 3), keepdim=True), PATCH, stride=PATCH)
    unit = F.normalize(patches.transpose(1, 2), dim=-1)
    similarity = (unit[:, INTERIOR, None] * unit[:, INTERIOR[:, None] + RING]).sum(-1).mean(-1)
    order = similarity.argsort(dim=1).cpu()
    positions, remote = [], []
    for row, image_id in enumerate(ids):
        rng = np.random.default_rng(120000 + int(image_id))
        count = len(INTERIOR) // 4
        ranks = [rng.integers(count), len(INTERIOR) - 1 - rng.integers(count)]
        centers = INTERIOR[order[row, ranks]]
        # Shift the same ring seven grid positions along a randomly chosen axis.
        axis = torch.tensor(rng.choice([1, GRID], size=2))
        coord = centers.div(axis, rounding_mode="floor") % GRID
        positions.append(centers)
        remote.append(centers + torch.where(coord <= 7, 7 * axis, -7 * axis))
    targets = torch.stack(positions).to(clean.device)
    sim_map = clean.new_zeros((len(clean), GRID**2))
    sim_map[:, INTERIOR] = similarity
    return targets, torch.stack(remote).to(clean.device), sim_map.gather(1, targets)


def measure_batch(model, vae, scale, images, labels, ids):
    device = images.device
    # Posterior mode fixes the clean representation used for grouping and mixing.
    clean = vae.encode(images.float() / 127.5 - 1).latent_dist.mode() * scale
    targets, remote, score = select_targets(clean, ids)
    ring = RING.to(device)
    base = clean.new_full((len(clean), GRID**2), 0.5)
    results = clean.new_empty((len(clean), 2, DRAWS, 3, 2))
    for draw in range(DRAWS):
        noise = torch.stack([torch.randn(clean.shape[1:], generator=torch.Generator().manual_seed(
            300000 + DRAWS * int(i) + draw)) for i in ids]).to(device)

        def predict(times):
            xt = compute_xt_patched(clean, times, PATCH, x0=noise)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                velocity, logvar = model(xt, times, labels, return_uncertainty=True)
            mse = (velocity.float() - (clean - noise)).square().mean(1, keepdim=True)
            return F.avg_pool2d(torch.cat([mse, logvar.float()], 1), PATCH).flatten(2).transpose(1, 2)

        baseline = predict(base)
        rows = torch.arange(len(clean), device=device)
        for group in range(2):
            target = targets[:, group]
            results[:, group, draw, 0] = baseline[rows, target]
            for arm, center in enumerate([target, remote[:, group]], start=1):
                times = base.clone()
                times.scatter_(1, center[:, None] + ring, 0.75)
                assert torch.all(times[rows, target] == 0.5)
                results[:, group, draw, arm] = predict(times)[rows, target]
    return {k: v.cpu().numpy() for k, v in dict(target=targets, remote=remote, score=score,
                                                 difficulty=results).items()}


def valid_shard(path, ids):
    try:
        with np.load(path) as data:
            if not np.array_equal(data["image_id"], ids):
                return False
            for name, shape in (("target", (2,)), ("remote", (2,)), ("score", (2,)),
                                ("difficulty", (2, DRAWS, 3, 2))):
                item = data[name]
                if item.shape != (len(ids), *shape) or not np.isfinite(item).all():
                    return False
            return True
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return False


@torch.inference_mode()
def run(cpu_pilot):
    work = Path(os.environ["REPRO_WORK"])
    out = Path(os.environ["CONTEXT_OUT"])
    data = ImageFolder(work / "data/imagenet/val", transform=crop)
    assert data.targets == list(range(1000))
    device = "cpu" if cpu_pilot else "cuda"
    model, vae, scale, _ = load_pf(work / "assets", device)
    if cpu_pilot:
        out = out / "cpu-check"
        out.mkdir(exist_ok=True, parents=True)
        order = np.random.default_rng(99231).choice(1000, size=32, replace=False)
        batch = 2
    else:
        order = np.arange(len(data))
        batch = BATCH
    for start in range(0, len(order), batch):
        ids = order[start:start + batch]
        path = out / (f"check-{start:02d}.npz" if cpu_pilot else f"shard-{start:04d}.npz")
        if valid_shard(path, ids):
            continue
        images = torch.stack([data[int(i)][0] for i in ids]).to(device)
        values = measure_batch(model, vae, scale, images, torch.from_numpy(ids).to(device), ids)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, image_id=ids, **values)
        if not valid_shard(tmp, ids):
            raise ValueError(f"Invalid measurements in {tmp}")
        tmp.replace(path)
        if start % 100 == 0:
            print(f"{start + len(ids)}/{len(order)} images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-pilot", action="store_true")
    run(parser.parse_args().cpu_pilot)
