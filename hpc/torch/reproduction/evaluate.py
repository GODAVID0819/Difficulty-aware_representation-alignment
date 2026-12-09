"""Paired evaluation of released ImageNet checkpoints on one example per class."""
import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.utils import save_image
from torchmetrics.image.fid import FrechetInceptionDistance

from latents import crop
from models.autoencoder import VAE_F8D4
from models.sit import SiT_models
from samplers import euler_maruyama_sampler


def load_sit(assets, name, device="cuda", baseline_checkpoint=None, model_registry=SiT_models):
    stats = torch.load(assets / "sdvae-ft-mse-f8d4-latents-stats.pt", map_location="cpu")
    if baseline_checkpoint is None:
        args = json.loads((assets / f"{name}.json").read_text())
        ckpt = torch.load(assets / f"{name}.pt", mmap=True, map_location="cpu", weights_only=False)
    else:
        with torch.serialization.safe_globals([argparse.Namespace]):
            ckpt = torch.load(baseline_checkpoint, mmap=True, map_location="cpu", weights_only=True)
        args = vars(ckpt["args"])
        assert args["model"] == "SiT-XL/2" and args["proj_coeff"] == 0 and args["resume_step"] == 0
        assert args["continue_train_exp_dir"] is None and args["use_sd_vae_stats"]
        assert args["path_type"] == "linear" and args["prediction"] == "v"
        assert args["vae_ckpt"].endswith("sdvae-ft-mse-f8d4.pt") and args["resolution"] == 256
        for state_name in ("model", "ema"):
            state = ckpt[state_name]
            torch.testing.assert_close(state["bn.running_mean"], stats["latents_bias"].flatten())
            torch.testing.assert_close(state["bn.running_var"].rsqrt(), stats["latents_scale"].flatten())
    assert ckpt["steps"] == 100000
    model = model_registry[args["model"]](input_size=32, use_cfg=True, eval_mode=True,
                                     encoder_depth=args["encoder_depth"], fused_attn=True,
                                     qk_norm=args["qk_norm"])
    weights = {k: v for k, v in ckpt["ema"].items() if not k.startswith("projectors.")}
    if baseline_checkpoint is not None:
        # The earlier SiT stores the fixed VAE normalization in three buffers.
        for k in ("bn.running_mean", "bn.running_var", "bn.num_batches_tracked"):
            del weights[k]
    model.load_state_dict(weights, strict=True, assign=True)
    vae = VAE_F8D4()
    vae.load_state_dict(torch.load(assets / "sdvae-ft-mse-f8d4.pt", map_location="cpu"))
    scale, bias = (stats[k].view(1, -1, 1, 1).to(device) for k in ["latents_scale", "latents_bias"])
    return model.to(device).eval(), vae.to(device).eval(), scale, bias


def load_pf(assets, device="cuda"):
    from diffusers import AutoencoderKL
    from jutils import instantiate_from_config
    ckpt = torch.load(assets / "pft-b.ckpt", map_location="cpu", weights_only=False)
    config = ckpt["config"]
    config["params"]["compile"] = False
    model = instantiate_from_config(config)
    model.load_state_dict(ckpt["state_dict"], assign=True)
    vae = AutoencoderKL.from_pretrained(assets / "sd-vae-ft-ema").to(device).eval()
    return model.to(device).eval(), vae, vae.config.scaling_factor, 0


def distance(real, fake):
    # Exact sample-covariance FID via the singular values of the cross Gram matrix.
    real, fake = real.double(), fake.double()
    diff = (real.mean(0) - fake.mean(0)).square().sum()
    x, y = real - real.mean(0), fake - fake.mean(0)
    n = len(x)
    fid = diff + (x.square().sum() + y.square().sum() - 2 * torch.linalg.svdvals(x @ y.T).sum()) / (n - 1)
    def gram(a, b):
        return (a @ b.T / a.shape[1] + 1).pow(3)
    def offdiag(k):
        return (k.sum() - k.trace()) / (n * (n - 1))
    kid = offdiag(gram(real, real)) + offdiag(gram(fake, fake)) - 2 * gram(real, fake).mean()
    return {"fid_1k": fid.item(), "kid": kid.item()}


@torch.inference_mode()
def evaluate(name):
    from patch_flow.difficulty import difficulty_error_correlation
    from patch_flow.integrators import EulerPF, DualLoopSampler
    work = Path(os.environ["REPRO_WORK"])
    out = work / "results" / name
    out.mkdir(exist_ok=True, parents=True)
    is_pf = name.startswith("pft-")
    model, vae, scale, bias = load_pf(work / "assets") if is_pf else load_sit(work / "assets", name)
    extractor = FrechetInceptionDistance().inception.cuda().eval()
    dataset = ImageFolder(work / "data/imagenet/val", transform=crop)
    assert len(dataset) == len(dataset.classes) == 1000
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(1234)).tolist()
    reference, generated, correlations = [], [], []
    sampler = DualLoopSampler(p=0.4, n_inner=4) if name == "pft-dual" else EulerPF()
    steps = 8 if name == "pft-dual" else 32
    for i, (real, labels) in enumerate(DataLoader(Subset(dataset, order), batch_size=20, num_workers=4)):
        real, labels = real.cuda(), labels.cuda()
        torch.manual_seed(20261205 + i)
        z = torch.randn(len(real), 4, 32, 32, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if is_pf:
                latent = sampler(model=model, x=z, timesteps=torch.linspace(0, 1, steps+1, device="cuda"),
                                 progress=False, y=labels, cfg_scale=1.0)
            else:
                latent = euler_maruyama_sampler(model, z, labels, num_steps=250, cfg_scale=1.0)
        sample = vae.decode(latent.float() / scale + bias).sample
        if not torch.isfinite(sample).all():
            raise ValueError("Nonfinite samples")
        fake = ((sample + 1) * 127.5).clamp(0, 255).byte()
        if i == 0:
            save_image(fake[:16].float()/255, out / "samples.png", nrow=4)
            (out / "sample_classes.json").write_text(json.dumps(labels[:16].tolist()))
        reference.append(extractor(real).flatten(1).cpu())
        generated.append(extractor(fake).flatten(1).cpu())
        if name == "pft-euler":
            clean = vae.encode(real.float()/127.5-1).latent_dist.sample() * scale
            noise = torch.randn_like(clean)
            batch_corr = []
            for t in [0.25, 0.5, 0.75]:
                times = torch.full((len(clean), 256), t, device="cuda")
                v, logvar = model((1-t)*noise+t*clean, times, labels, return_uncertainty=True)
                batch_corr.append(torch.stack([
                    difficulty_error_correlation(vi[None], ui[None], li[None], 2)
                    for vi, ui, li in zip(v, clean-noise, logvar)
                ]).cpu())
            correlations.append(torch.stack(batch_corr, dim=1))
        if i % 10 == 0:
            print(name, "images", 20*(i+1), flush=True)
    real, fake = torch.cat(reference), torch.cat(generated)
    metrics = distance(real, fake)
    if correlations:
        corr = torch.cat(correlations)
        metrics["difficulty_pearson"] = corr.mean(0).tolist()
        metrics["difficulty_se"] = (corr.std(0) / len(corr)**0.5).tolist()
    torch.save({"real": real, "fake": fake, "order": order}, out / "features.pt")
    metrics.update(name=name, n=len(fake), nfe=32 if is_pf else 250, cfg=1.0)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment")
    evaluate(parser.parse_args().experiment)
