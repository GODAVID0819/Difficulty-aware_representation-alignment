"""Evaluate both PFT samplers on one GPU, using the released ImageNet-256 FID stats."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from torchmetrics.image.fid import FrechetInceptionDistance

from evaluate import load_pf
from patch_flow.integrators import DualLoopSampler, EulerPF


def fid_from_stats(features, ref_mean, ref_cov):
    # tr(sqrt(C1*C2)) via the eigenvalues of the symmetric PSD product.
    features = features.double()
    mu = features.mean(0)
    cov = torch.cov(features.T)
    ev, vec = torch.linalg.eigh(ref_cov)
    root = (vec * ev.clamp_min(0).sqrt()) @ vec.T
    cross = root @ cov @ root
    trace = torch.linalg.eigvalsh((cross + cross.T) / 2).clamp_min(0).sqrt().sum()
    return ((mu-ref_mean).square().sum() + cov.trace() + ref_cov.trace() - 2*trace).item()


@torch.inference_mode()
def main():
    work = Path(os.environ["REPRO_WORK"])
    out = work / "results/pft-10k"
    out.mkdir(exist_ok=True, parents=True)
    ref = Path(__file__).resolve().parents[3] / "irepa/jit/fid_stats/jit_in256_stats.npz"
    with np.load(ref) as a:
        mu, cov = (torch.from_numpy(a[k]).double() for k in ("mu","sigma"))
    model, vae, scale, bias = load_pf(work/"assets")
    extractor = FrechetInceptionDistance().inception.cuda().eval()
    labels = torch.arange(1000).repeat(10)
    order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(1924))
    results = {}
    for name, sampler, steps in [("euler", EulerPF(), 32), ("dual", DualLoopSampler(p=0.4, n_inner=4), 8)]:
        features = []
        noise = torch.Generator().manual_seed(413)
        times = torch.linspace(0, 1, steps+1, device="cuda")
        for i, idx in enumerate(order.split(32)):
            y = labels[idx].cuda()
            z = torch.randn((len(y), 4, 32, 32), generator=noise).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                latent = sampler(model=model, x=z, timesteps=times, progress=False, y=y, cfg_scale=1.0)
            samples = vae.decode(latent.float()/scale+bias).sample
            if not torch.isfinite(samples).all():
                raise ValueError("Nonfinite samples")
            u8 = ((samples+1)*127.5).clamp(0,255).byte()
            features.append(extractor(u8).flatten(1).cpu())
            if i % 40 == 0:
                print(name, "batch", i, flush=True)
        x = torch.cat(features)
        torch.save(x, out / f"{name}-features.pt")
        results[name] = fid_from_stats(x, mu, cov)
        print(name, results[name], flush=True)
        (out/"metrics.json").write_text(json.dumps(dict(n=10000, nfe=32, cfg=1, reference=ref.name,
            gpu=torch.cuda.get_device_name(), fid=results), indent=2)+"\n")


if __name__=="__main__":
    main()
