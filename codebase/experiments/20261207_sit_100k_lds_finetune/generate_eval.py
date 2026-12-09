"""Matched online-weight pilot FID with a fixed 1,000-image reference."""
import json
from pathlib import Path

import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision.utils import save_image

from evaluate import distance
from samplers import euler_sampler


@torch.inference_mode()
def sample_fid(model: torch.nn.Module, vae: torch.nn.Module, scale: torch.Tensor, bias: torch.Tensor,
               work: Path, directory: Path) -> None:
    """Input: Online SiT, frozen VAE, latent stats, reproduction assets and evaluation directory.
    Output: Saves resumable Inception feature shards, image preview, FID-1K and KID.
    Function: Generate one image per class with shared noise, 50 Euler steps and CFG=1.
    """
    directory.mkdir(exist_ok=True, parents=True)
    if (directory / "metrics.json").exists():
        return
    model.eval()
    reference = torch.load(work / "results/sit-xl-2-dinov2-vit-b-irepa/features.pt", weights_only=True)
    real, labels = reference["real"], torch.tensor(reference["order"])
    if real.shape != (1000, 2048) or sorted(labels.tolist()) != list(range(1000)):
        raise ValueError(f"Expected 1000 class-ordered reference IDs and Inception features, got {real.shape}")
    extractor = FrechetInceptionDistance().inception.cuda().eval()
    fake_features = []
    for start in range(0, 1000, 20):
        shard = directory / f"features-{start:04d}.pt"
        if not shard.exists():
            rng = torch.Generator(device="cuda").manual_seed(20261205 + start // 20)
            noise = torch.randn((20, 4, 32, 32), device="cuda", generator=rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                latent = euler_sampler(model, noise, labels[start:start+20].cuda(), num_steps=50, cfg_scale=1.0)
            samples = vae.decode(latent.float() / scale + bias).sample
            if not torch.isfinite(samples).all():
                raise ValueError(f"Nonfinite decoded images at index {start}")
            rgb = ((samples + 1) * 127.5).clamp(0, 255).byte()
            if start == 0:
                save_image(rgb[:16].float()/255, directory / "samples.png", nrow=4)
            tmp = shard.with_suffix(".tmp")
            torch.save(extractor(rgb).flatten(1).cpu(), tmp)
            tmp.replace(shard)
        fake_features.append(torch.load(shard, weights_only=True))
    metrics = distance(real, torch.cat(fake_features))
    tmp = directory / "metrics.tmp"
    tmp.write_text(json.dumps(metrics, indent=2, allow_nan=False))
    tmp.replace(directory / "metrics.json")
    model.train()
