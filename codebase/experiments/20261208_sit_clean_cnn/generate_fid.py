"""Resumable ImageNet FID-50K sampling with the reference SiT SDE sampler."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from diffusion_alignment.models import SiT_models
from samplers import euler_maruyama_sampler
from train import load_vae


@torch.inference_mode()
def generate(snapshot: Path, directory: Path, sample_batch: int = 16) -> None:
    """Input: EMA checkpoint, output directory, and per-GPU SiT batch (16 or 256).
    Output: Atomic NHWC uint8 shards, at most 64 images each.
    Function: Use 250 Euler-Maruyama steps, CFG 1, and fixed paired seeds/random class labels.
    """
    if sample_batch not in (16, 256):
        raise ValueError(f"Expected sampling batch 16 or 256, got {sample_batch}")
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = SiT_models["SiT-XL/2"](input_size=32, use_cfg=True, z_dims=[768],
                                    encoder_depth=8, fused_attn=True, qk_norm=False).to(device).eval()
    state = torch.load(snapshot, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(state["ema"])
    model.eval_mode = True
    vae, scale, bias = load_vae(Path(os.environ["REPRO_WORK"]), device)
    directory.mkdir(exist_ok=True, parents=True)
    # Retain the 64-image seed groups for in-progress batch-16 evaluations.
    group_size = max(64, sample_batch)
    for start in range(rank * group_size, 50000, world * group_size):
        end = min(start + group_size, 50000)
        shards = [(first, directory / f"rgb-{first:05}.npy") for first in range(start, end, 64)]
        if all(path.exists() for _, path in shards):
            continue
        torch.manual_seed(500000 + start)
        images = []
        for first in range(start, end, sample_batch):
            # Use a full sampling batch even for the final partial output shard.
            count = min(sample_batch, end - first)
            z = torch.randn(sample_batch, 4, 32, 32, device=device)
            labels = torch.randint(1000, (sample_batch,), device=device)
            latents = euler_maruyama_sampler(model, z, labels, num_steps=250, cfg_scale=1.)
            for chunk in latents[:count].split(16):
                rgb = vae.decode(chunk.float() / scale + bias).sample
                if not torch.isfinite(rgb).all():
                    raise ValueError(f"Nonfinite sample in {directory}, index {first}")
                images.append(((rgb+1)*127.5).clamp(0,255).byte().permute(0,2,3,1).cpu().numpy())
        group = np.concatenate(images)
        for first, path in shards:
            if path.exists():
                continue
            offset = first - start
            temp = path.with_suffix(".partial.npy")
            np.save(temp, group[offset:offset+64])
            temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sample-batch", type=int, choices=(16, 256), default=16)
    args = parser.parse_args()
    generate(args.snapshot, args.directory, args.sample_batch)
