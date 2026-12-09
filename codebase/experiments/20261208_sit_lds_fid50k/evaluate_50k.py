"""Matched ImageNet validation FID-50K for the four online 101K SiT models."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision.datasets import ImageFolder

from diffusion_alignment.models import SiT_models
from latents import crop
from models.autoencoder import VAE_F8D4
from samplers import euler_sampler
from score import fid

EXPERIMENT = Path(__file__).resolve().parent
OUT = EXPERIMENT / "runs/20261208_fid50k"
TRAIN = EXPERIMENT.parent / "20261207_sit_100k_lds_finetune/runs/20261207_100k_to_101k"
WORK = Path(os.environ["REPRO_WORK"])
ARMS = ("0", "0.01", "0.05", "0.2")
N = 50000
BATCH = 20
SHARD = 1000


def save_features(path: Path, features: list[Tensor]) -> None:
    """Input: Shard path and ordered CPU batches of Inception features.
    Output: Atomic float32 [1000,2048] tensor on disk.
    Function: Validate and persist one resumable group of 1,000 images.
    """
    values = torch.cat(features)
    if values.shape != (SHARD, 2048) or not torch.isfinite(values).all():
        raise ValueError(f"Expected finite [1000,2048] features for {path}, got {values.shape}")
    tmp = path.with_suffix(".tmp")
    torch.save(values, tmp)
    tmp.replace(path)


def moments(directory: Path) -> tuple[Tensor, Tensor]:
    """Input: Directory holding 50 ordered, 1,000-image feature shards.
    Output: Float64 CUDA mean [2048] and unbiased covariance [2048,2048].
    Function: Reduce 50,000 samples without a sample-by-sample Gram matrix.
    """
    total = torch.zeros(2048, device="cuda", dtype=torch.float64)
    outer = torch.zeros(2048, 2048, device="cuda", dtype=torch.float64)
    for start in range(0, N, SHARD):
        path = directory / f"{start:05d}.pt"
        values = torch.load(path, map_location="cuda", weights_only=True).double()
        if values.shape != (SHARD, 2048):
            raise ValueError(f"{path} has unexpected shape {values.shape}")
        total += values.sum(0)
        outer.addmm_(values.T, values)
    return total / N, (outer - torch.outer(total, total) / N) / (N - 1)


def reference(extractor: torch.nn.Module) -> tuple[Tensor, Tensor]:
    """Input: Prior run's uint8 Inception feature extractor in evaluation mode.
    Output: Shared ImageNet validation mean and covariance on the GPU.
    Function: Center crop all 50 images per class and atomically cache features and moments.
    """
    directory = OUT / "real"
    directory.mkdir(exist_ok=True)
    cache = directory / "moments.pt"
    with (directory / "reference.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not cache.exists():
            data = ImageFolder("/imagenet/val", transform=crop)
            if data.targets != [i for i in range(1000) for _ in range(50)]:
                raise ValueError("Expected 50 validation images per ImageNet class in ImageFolder order")
            for start in range(0, N, SHARD):
                path = directory / f"{start:05d}.pt"
                if path.exists():
                    continue
                images = Subset(data, range(start, start + SHARD))
                loader = DataLoader(images, batch_size=BATCH, num_workers=4)
                save_features(path, [extractor(batch.cuda()).flatten(1).cpu() for batch, _ in loader])
            mean, cov = moments(directory)
            torch.save((mean.cpu(), cov.cpu()), directory / "moments.tmp")
            (directory / "moments.tmp").replace(cache)
    return torch.load(cache, map_location="cuda", weights_only=True)


def sample(weight: str, directory: Path, extractor: torch.nn.Module) -> None:
    """Input: LDS arm, feature output directory and uint8 Inception extractor.
    Output: Fifty feature shards, each with one generated image per class.
    Function: Sample online SiT weights with paired batch seeds, BF16 Euler-50 and CFG=1.
    """
    ckpt = torch.load(TRAIN / weight / "latest.pt", mmap=True, map_location="cpu", weights_only=True)
    if ckpt["step"] != 1000 or ckpt["weight"] != float(weight):
        raise ValueError(f"Expected 101K endpoint for LDS arm {weight}")
    model = SiT_models["SiT-XL/2"](input_size=32, z_dims=[], use_cfg=True, encoder_depth=8,
                                   qk_norm=False, fused_attn=True)
    model.load_state_dict(ckpt["model"], strict=True, assign=True)
    model.cuda().eval()
    del ckpt
    vae = VAE_F8D4().eval()
    vae.load_state_dict(torch.load(WORK / "assets/sdvae-ft-mse-f8d4.pt", map_location="cpu"))
    vae.cuda()
    stats = torch.load(WORK / "assets/sdvae-ft-mse-f8d4-latents-stats.pt", map_location="cpu")
    scale, bias = (stats[k].cuda().view(1,4,1,1) for k in ("latents_scale", "latents_bias"))
    labels = torch.as_tensor(torch.load(WORK / "results/sit-xl-2-dinov2-vit-b-irepa/features.pt",
                                        weights_only=True)["order"], device="cuda")
    if sorted(labels.tolist()) != list(range(1000)):
        raise ValueError("Expected the previous FID run's permutation of ImageNet classes")
    for start in range(0, N, SHARD):
        path = directory / f"{start:05d}.pt"
        if path.exists():
            continue
        features = []
        for offset in range(0, SHARD, BATCH):
            rng = torch.Generator(device="cuda").manual_seed(20261205 + (start + offset) // BATCH)
            noise = torch.randn((BATCH, 4, 32, 32), device="cuda", generator=rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                latent = euler_sampler(model, noise, labels[offset:offset+BATCH], num_steps=50, cfg_scale=1.0)
            rgb = vae.decode(latent.float() / scale + bias).sample
            if not torch.isfinite(rgb).all():
                raise ValueError(f"Nonfinite decoded sample for arm {weight} in batch {start+offset}")
            rgb = ((rgb + 1) * 127.5).clamp(0, 255).byte()
            features.append(extractor(rgb).flatten(1).cpu())
        save_features(path, features)
        print(f"lambda={weight} generated {start+SHARD}/{N}", flush=True)


@torch.inference_mode()
def evaluate(weight: str) -> None:
    """Input: One of the four original LDS loss weights, formatted as a string.
    Output: Per-arm FID and a four-arm summary when all runs have finished.
    Function: Score paired generations and report differences against continued vanilla.
    """
    directory = OUT / weight
    directory.mkdir(exist_ok=True, parents=True)
    extractor = FrechetInceptionDistance().inception.cuda().eval()
    sample(weight, directory, extractor)
    real_mean, real_cov = reference(extractor)
    fake_mean, fake_cov = moments(directory)
    score = fid(real_mean, real_cov, fake_mean, fake_cov)
    tmp = directory / "metrics.tmp"
    tmp.write_text(json.dumps(dict(weight=float(weight), samples=N, real=N, fid_50k=score), allow_nan=False))
    tmp.replace(directory / "done.json")
    print(f"lambda={weight} FID-50K={score:.6f}", flush=True)
    with (OUT / "summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if all((OUT / arm / "done.json").exists() for arm in ARMS):
            results = {arm: json.loads((OUT / arm / "done.json").read_text()) for arm in ARMS}
            for arm in ARMS:
                results[arm]["delta_vs_vanilla"] = results[arm]["fid_50k"] - results["0"]["fid_50k"]
            tmp = OUT / "summary.tmp"
            tmp.write_text(json.dumps(results, indent=2, allow_nan=False))
            tmp.replace(OUT / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weight", choices=ARMS)
    evaluate(parser.parse_args().weight)
