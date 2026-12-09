"""Paired FID-10K for the four 110K EMA checkpoints."""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torchmetrics.image.fid import FrechetInceptionDistance

from diffusion_alignment.models import SiT_models
from models.autoencoder import VAE_F8D4
from samplers import euler_maruyama_sampler

EXPERIMENT = Path(__file__).resolve().parent
PREVIOUS = EXPERIMENT.parent / "20261208_sit_lds_fid50k"
sys.path.insert(0, str(PREVIOUS))
from score import fid


@torch.inference_mode()
def evaluate(weight: str, run: Path) -> None:
    """Input: Lambda arm name and shared experiment run directory.
    Output: Atomic feature shards, FID-10K, and delta from baseline when all arms finish.
    Function: Pair EMA EM-250 sampling seeds and ten images per ImageNet class across arms.
    """
    work = Path(os.environ["REPRO_WORK"])
    out = run / ("fid-" + weight)
    state = torch.load(run / weight / "ema_110k.pt", mmap=True, map_location="cpu", weights_only=True)
    if (state["step"], state["weight"]) != (110000, float(weight)):
        raise ValueError(f"Wrong EMA milestone for lambda {weight}")
    model = SiT_models["SiT-XL/2"](input_size=32, use_cfg=True, z_dims=[], encoder_depth=8,
                                   fused_attn=True, qk_norm=False)
    model.load_state_dict(state["ema"], assign=True)
    model.cuda().eval()
    del state
    vae = VAE_F8D4().eval()
    vae.load_state_dict(torch.load(work / "assets/sdvae-ft-mse-f8d4.pt", map_location="cpu", weights_only=True))
    vae.cuda()
    stats = torch.load(work / "assets/sdvae-ft-mse-f8d4-latents-stats.pt", weights_only=True)
    scale, bias = (stats[k].cuda().view(1,4,1,1) for k in ("latents_scale", "latents_bias"))
    extractor = FrechetInceptionDistance().inception.cuda().eval()
    order = torch.as_tensor(torch.load(work / "results/sit-xl-2-dinov2-vit-b-irepa/features.pt",
                                       weights_only=True)["order"], device="cuda")
    if sorted(order.tolist()) != list(range(1000)):
        raise ValueError("Expected the previous FID class permutation")
    feature_batches = []
    for start in range(0, 10000, 256):
        path = out / f"features-{start:05}.pt"
        count = min(256, 10000-start)
        if not path.exists():
            torch.manual_seed(20261205 + start // 256)
            noise = torch.randn((256,4,32,32), device="cuda")
            labels = order[torch.arange(start, start+256, device="cuda") % 1000]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                latents = euler_maruyama_sampler(model, noise, labels, num_steps=250, cfg_scale=1.0)
            features = []
            for latent in latents[:count].split(16):
                rgb = vae.decode(latent.float() / scale + bias).sample
                if not torch.isfinite(rgb).all():
                    raise ValueError(f"Nonfinite generated images for {weight} at {start}")
                features.append(extractor(((rgb + 1) * 127.5).clamp(0, 255).byte()).flatten(1).cpu())
            torch.save(torch.cat(features), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        batch = torch.load(path, map_location="cpu", weights_only=True)
        if batch.shape != (count, 2048) or not torch.isfinite(batch).all():
            raise ValueError(f"Invalid Inception features in {path}: {batch.shape}")
        feature_batches.append(batch)
    features = torch.cat(feature_batches).cuda().double()
    reference = PREVIOUS / "runs/20261208_fid50k/real/moments.pt"
    real_mean, real_cov = torch.load(reference, map_location="cuda", weights_only=True)
    value = fid(real_mean, real_cov, features.mean(0), features.T.cov())
    record = dict(weight=float(weight), fid_10k=value, reference=str(reference), samples=10000,
                  checkpoint_step=110000, weights="EMA", sampler="Euler-Maruyama", steps=250, cfg=1)
    (out / "done.tmp").write_text(json.dumps(record, indent=2, allow_nan=False))
    (out / "done.tmp").replace(out / "done.json")
    arms = ("0","0.01","0.05","0.2")
    if all((run / ("fid-"+arm) / "done.json").exists() for arm in arms):
        results = [json.loads((run / ("fid-"+arm) / "done.json").read_text()) for arm in arms]
        for result in results:
            result["delta_vs_zero"] = result["fid_10k"] - results[0]["fid_10k"]
        tmp = out / "summary.tmp"
        tmp.write_text(json.dumps(results, indent=2, allow_nan=False))
        tmp.replace(run / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weight", choices=("0","0.01","0.05","0.2"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    evaluate(args.weight, args.run)
