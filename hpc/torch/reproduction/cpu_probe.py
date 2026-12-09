"""Small paired CPU probe on the existing allocation while production GPU jobs queue."""
import argparse
import json
import os
from pathlib import Path

import torch
from torchvision.datasets import ImageFolder
from torchvision.utils import save_image

from evaluate import load_sit, load_pf
from latents import crop
from patch_flow.difficulty import difficulty_error_correlation
from patch_flow.integrators import EulerPF, DualLoopSampler
from samplers import euler_maruyama_sampler


@torch.inference_mode()
def probe(name, count):
    work = Path(os.environ["REPRO_WORK"])
    out = work / "cpu-probe" / name
    out.mkdir(exist_ok=True, parents=True)
    is_pf = name == "pft"
    model, vae, scale, bias = load_pf(work/"assets", "cpu") if is_pf else load_sit(work/"assets", name, "cpu")
    data = ImageFolder(work/"data/imagenet/val", transform=crop)
    selection = torch.randperm(len(data), generator=torch.Generator().manual_seed(1234))[:count]
    results = []
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for j, index in enumerate(selection):
            im, label = data[index]
            y = torch.tensor([label])
            image = im[None].float() / 127.5 - 1
            torch.manual_seed(101+j)
            if is_pf:
                clean = vae.encode(image).latent_dist.sample().float() * scale
            else:
                clean = (vae.encode(image).sample().float()-bias) * scale
            noise = torch.randn_like(clean)
            entry = {"label": label}
            for t in (0.25, 0.5, 0.75):
                if is_pf:
                    v, uq = model((1-t)*noise+t*clean, torch.full((1, 256), t), y, return_uncertainty=True)
                    entry[f"r{t}"] = difficulty_error_correlation(v, clean-noise, uq, 2).item()
                else:
                    v = model((1-t)*clean+t*noise, torch.tensor([t]), y)[0]
                    entry[f"mse{t}"] = (v.float()-noise+clean).square().mean().item()
            results.append(entry)
            if j==0:
                print(name, "first held-out image", entry, flush=True)
        (out / "validation.json").write_text(json.dumps(results, indent=2))
        y = torch.tensor([data[i][1] for i in selection[:2]])
        torch.manual_seed(907)
        z = torch.randn(len(y), 4, 32, 32)
        for sampler in (["euler", "dual"] if is_pf else ["sde"]):
            if is_pf:
                fn, steps = (EulerPF(), 32) if sampler == "euler" else (DualLoopSampler(p=0.4,n_inner=4), 8)
                pred = fn(model=model, x=z.clone(), timesteps=torch.linspace(0,1,steps+1), y=y, progress=False)
            else:
                pred = euler_maruyama_sampler(model,z,y,num_steps=16,cfg_scale=1.)
            image = vae.decode(pred.float()/scale+bias).sample.float()
            assert torch.isfinite(image).all()
            save_image((image+1)/2, out / f"{sampler}.png", nrow=2)
        print(name, "done", len(results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--count",type=int,default=32)
    args=p.parse_args()
    probe(args.name,args.count)
