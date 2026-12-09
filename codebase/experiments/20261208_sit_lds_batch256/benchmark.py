"""Time the existing online SiT FID generation pipeline at batch 20 and 256."""
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from torchmetrics.image.fid import FrechetInceptionDistance

from diffusion_alignment.models import SiT_models
from models.autoencoder import VAE_F8D4
from samplers import euler_sampler


@torch.inference_mode()
def benchmark(directory: Path) -> None:
    """Input: Output directory for the single-GPU benchmark.
    Output: JSON wall times, throughput, memory peaks and failure stage for each batch size.
    Function: Use paired real checkpoint inputs for full BF16 Euler, FP32 VAE and Inception passes.
    """
    work = Path(os.environ["REPRO_WORK"])
    train = Path(__file__).resolve().parents[1] / "20261207_sit_100k_lds_finetune/runs/20261207_100k_to_101k"
    name = torch.cuda.get_device_name()
    capacity = torch.cuda.get_device_properties(0).total_memory / 2**30
    if "A100" not in name or capacity < 75:
        raise ValueError(f"Benchmark requires A100 80GB, received {name} with {capacity:.1f} GiB")
    ckpt = torch.load(train / "0/latest.pt", mmap=True, map_location="cpu", weights_only=True)
    if ckpt["step"] != 1000 or ckpt["weight"] != 0:
        raise ValueError("Expected the online 101K vanilla continuation")
    model = SiT_models["SiT-XL/2"](input_size=32, z_dims=[], use_cfg=True, encoder_depth=8,
                                   qk_norm=False, fused_attn=True)
    model.load_state_dict(ckpt["model"], strict=True, assign=True)
    model.cuda().eval()
    del ckpt
    vae = VAE_F8D4().eval()
    vae.load_state_dict(torch.load(work / "assets/sdvae-ft-mse-f8d4.pt", map_location="cpu"))
    vae.cuda()
    extractor = FrechetInceptionDistance().inception.cuda().eval()
    stats = torch.load(work / "assets/sdvae-ft-mse-f8d4-latents-stats.pt", map_location="cpu")
    scale, bias = (stats[k].cuda().view(1, 4, 1, 1) for k in ("latents_scale", "latents_bias"))
    labels = torch.as_tensor(torch.load(work / "results/sit-xl-2-dinov2-vit-b-irepa/features.pt",
                                        weights_only=True)["order"], device="cuda")[:256]
    noise_groups = []
    for group in range(13):
        rng = torch.Generator(device="cuda").manual_seed(20261205 + group)
        noise_groups.append(torch.randn((20, 4, 32, 32), device="cuda", generator=rng))
    noise = torch.cat(noise_groups)[:256]
    output = {"gpu": name, "capacity_gib": capacity, "steps": 50, "cfg": 1, "trials": []}
    for size in (20, 256):
        # An unmeasured warm-up initializes the same shapes as each timed pass.
        for warmup in (True, False):
            count = size if warmup else 256
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            stage_seconds = {"sampling": 0., "decode": 0., "inception": 0.}
            start = perf_counter()
            completed = 0
            failure = None
            try:
                for i in range(0, count, size):
                    chunk = slice(i, min(i + size, count))
                    stage = "sampling"
                    tick = perf_counter()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        latent = euler_sampler(model, noise[chunk], labels[chunk], num_steps=50, cfg_scale=1.)
                    torch.cuda.synchronize()
                    stage_seconds[stage] += perf_counter() - tick
                    stage = "decode"
                    tick = perf_counter()
                    rgb = vae.decode(latent.float() / scale + bias).sample
                    if not torch.isfinite(rgb).all():
                        raise ValueError("Nonfinite decoded image")
                    pixels = ((rgb + 1) * 127.5).clamp(0, 255).byte()
                    torch.cuda.synchronize()
                    stage_seconds[stage] += perf_counter() - tick
                    stage = "inception"
                    tick = perf_counter()
                    features = extractor(pixels).flatten(1).cpu()
                    stage_seconds[stage] += perf_counter() - tick
                    if not torch.isfinite(features).all():
                        raise ValueError("Nonfinite Inception features")
                    completed += len(features)
                    del latent, rgb, pixels, features
            except torch.cuda.OutOfMemoryError as error:
                failure = {"stage": stage, "error": str(error)}
            elapsed = perf_counter() - start
            trial = dict(batch=size, warmup=warmup, completed=completed, seconds=elapsed,
                         stage_seconds=stage_seconds, images_per_second=completed / elapsed if not failure else None,
                         peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                         peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30, failure=failure)
            print(json.dumps(trial), flush=True)
            output["trials"].append(trial)
            tmp = directory / "measurements.tmp"
            tmp.write_text(json.dumps(output, indent=2))
            tmp.replace(directory / "measurements.json")
            if failure:
                break
    (directory / "done.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    benchmark(Path(os.environ["BENCH_OUT"]))
