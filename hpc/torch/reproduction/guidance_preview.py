"""Compare class guidance on the first four columns of the ImageNet pilot."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision.models import ResNet50_Weights

from evaluate import load_pf, load_sit
from patch_flow.integrators import DualLoopSampler
from samplers import euler_maruyama_sampler


@torch.inference_mode()
def main():
    work = Path(os.environ["REPRO_WORK"])
    labels = torch.randperm(1000, generator=torch.Generator().manual_seed(1234))[:20].cuda()
    names = ResNet50_Weights.DEFAULT.meta["categories"]
    fig, axes = plt.subplots(4, 4, figsize=(8.6, 7.6))
    models = ["sit-xl-2-dinov2-vit-b-irepa", "pft-dual"]
    for index, name in enumerate(models):
        recorded = json.loads((work / "results" / name / "sample_classes.json").read_text())
        assert labels[:16].tolist() == recorded
        is_pf = name == "pft-dual"
        if is_pf:
            model, vae, scale, bias = load_pf(work / "assets")
        else:
            model, vae, scale, bias = load_sit(work / "assets", name)
        for offset, guidance in enumerate([1.0, 4.0]):
            # Reset the SDE noise stream as well as the initial latent in each arm.
            torch.manual_seed(20261205)
            z = torch.randn(len(labels), 4, 32, 32, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if is_pf:
                    latent = DualLoopSampler(p=0.4, n_inner=4)(
                        model=model, x=z, timesteps=torch.linspace(0, 1, 9, device="cuda"),
                        y=labels, uc_cond=torch.full_like(labels, 1000), cfg_scale=guidance, progress=False)
                else:
                    latent = euler_maruyama_sampler(model, z, labels, num_steps=250, cfg_scale=guidance)
            decoded = vae.decode(latent[:4].float() / scale + bias).sample
            assert torch.isfinite(decoded).all()
            pixels = ((decoded + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu()
            row = index * 2 + offset
            for col, im in enumerate(pixels):
                ax = axes[row, col]
                ax.imshow(im.numpy())
                ax.set_axis_off()
                if row == 0:
                    ax.set_title(names[labels[col].item()])
            title = "PFT-B\ndual-loop" if is_pf else "iREPA\nDINOv2-B"
            axes[row, 0].text(-0.07, 0.5, f"{title}\nCFG {guidance:g}", ha="right", va="center",
                              transform=axes[row, 0].transAxes)
            print(name, guidance, flush=True)
        del model, vae
    fig.subplots_adjust(left=0.13, right=0.995, top=0.96, bottom=0.01, wspace=0.025, hspace=0.035)
    path = Path(__file__).parent / "results" / "guidance-preview.jpg"
    fig.savefig(path, dpi=145)
    print(path, flush=True)


if __name__ == "__main__":
    main()
