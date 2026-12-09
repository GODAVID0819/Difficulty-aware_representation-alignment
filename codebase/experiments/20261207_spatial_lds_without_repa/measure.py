"""Measure paired SiT trajectories and fixed-input controls at 100K updates."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from diffusion_alignment.models import SiT_models
from evaluate import load_sit
from latents import crop
from samplers import euler_sampler
from metrics.spatial_metrics import metric_lds
from utils import SpatialNormalization
from vision_encoder import load_encoders

WORK = Path(os.environ["REPRO_WORK"])
OUT = Path(os.environ["SPATIAL_OUT"])
TEACHERS = ("dinov2-vit-b", "pe-vit-g")
BATCH = 16
STEPS = 50
FIXED_T = (0.9, 0.5, 0.1)


def save(path, **values):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **values)
    tmp.replace(path)


def lds(tokens):
    if tokens.shape[1] != 256:
        raise ValueError(f"Expected a 16x16 grid, got {tokens.shape}")
    with torch.autocast("cuda", enabled=False):
        return metric_lds(tokens.float(), 16, 16)


def teacher_scores():
    from models import pe
    data = ImageFolder(WORK / "data/imagenet/val", transform=crop)
    assert data.targets == list(range(1000))
    for name in TEACHERS:
        target = OUT / f"teacher-{name}.npz"
        if target.exists():
            continue
        with ExitStack() as stack:
            if name == "pe-vit-g":
                stack.enter_context(patch.object(pe, "fetch_pe_checkpoint", return_value=str(WORK / "assets/PE-Core-G14-448.pt")))
            else:
                # Select the cached source explicitly on offline compute nodes.
                hub_load = torch.hub.load
                local = WORK / "torch/hub/facebookresearch_dinov2_main"
                stack.enter_context(patch.object(torch.hub, "load", side_effect=lambda repo, model: hub_load(str(local), model, source="local")))
            encoder, = load_encoders(name, "cuda", 256)
        config = json.loads((WORK / f"assets/sit-xl-2-{name}-irepa.json").read_text())
        norm = SpatialNormalization(config["spnorm_method"])
        scores = []
        for images, _ in DataLoader(data, batch_size=8, num_workers=2):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tokens = encoder.forward_features(encoder.preprocess(images.cuda()))["x_norm_patchtokens"]
                normalized = norm(tokens, zscore_alpha=config["zscore_alpha"])
            scores.append(torch.stack([lds(tokens), lds(normalized)], dim=1).cpu())
        result = torch.cat(scores)
        assert result.shape == (1000, 2) and result.isfinite().all()
        save(target, class_id=np.array(data.targets), raw_and_normalized=result.numpy())
        print("teacher", name, result.mean(0).tolist(), flush=True)
        del encoder


def trajectories(name, phase, baseline_checkpoint=None):
    count = 128 if phase == "pilot" else 2000
    out = OUT / phase / name
    out.mkdir(parents=True, exist_ok=True)
    remaining = [i for i in range(0, count, BATCH) if not (out / f"{i:04}.npz").exists()]
    if not remaining:
        return
    model, vae, scale, bias = load_sit(WORK / "assets", name, baseline_checkpoint=baseline_checkpoint,
                                      model_registry=SiT_models)
    assert len(model.blocks) == 28 and model.encoder_depth == 8
    # The validation moments were staged in class order (one image per class).
    moments = torch.load(WORK / "data/val-moments.pt", map_location="cpu", weights_only=True)
    assert moments.shape == (1000, 8, 32, 32)
    clean = (moments[:, :4].cuda() - bias) * scale
    permutation = torch.randperm(1000, generator=torch.Generator().manual_seed(403 if phase == "pilot" else 404))
    seed0 = 710000 if phase == "pilot" else 720000
    scores = []

    def collect(module, inputs, output):
        scores.append(lds(output))

    for start in remaining:
        ids = torch.arange(start, min(start + BATCH, count))
        labels = permutation[ids % 1000].cuda()
        noise = torch.stack([torch.randn(4, 32, 32, generator=torch.Generator().manual_seed(seed0 + i)) for i in ids.tolist()]).cuda()
        scores.clear()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with ExitStack() as hooks:
                for block in model.blocks:
                    hooks.enter_context(block.register_forward_hook(collect))
                latent = euler_sampler(model, noise, labels, num_steps=STEPS, cfg_scale=1.0)
            values = torch.stack(scores, dim=1).reshape(len(ids), STEPS, 28)
            fixed = []
            for t in FIXED_T:
                x = (1 - t) * clean[labels] + t * noise
                times = torch.full((len(ids),), t, device="cuda")
                tokens = model.forward_features(x, times, labels, encoder_depths=[8, 28], proj=False)
                fixed.append(torch.stack([lds(v) for v in tokens], dim=1))
            fixed = torch.stack(fixed, dim=1)
            rgb = vae.decode(latent.float() / scale + bias).sample
        for tensor in (values, fixed, rgb):
            assert tensor.isfinite().all(), (name, start)
        pixels = ((rgb.float() + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1)
        save(out / f"{start:04}.npz", ids=ids.numpy(), class_id=labels.cpu().numpy(),
             seed=(seed0 + ids).numpy(), lds=values.cpu().numpy(), fixed_lds=fixed.cpu().numpy(),
             rgb=pixels.cpu().numpy(), t=1-np.arange(STEPS)/STEPS, fixed_t=FIXED_T)
        if start % 128 == 0:
            print(phase, name, start + len(ids), "/", count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["teachers", "pilot", "main"])
    parser.add_argument("name", nargs="?")
    parser.add_argument("--baseline-checkpoint", type=Path)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        if args.phase == "teachers":
            teacher_scores()
        else:
            trajectories(args.name, args.phase, args.baseline_checkpoint)
