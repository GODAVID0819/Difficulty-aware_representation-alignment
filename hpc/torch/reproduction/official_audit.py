"""Replay the authors' inputs and compare the saved pixels and the loaded denoisers."""
import json
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.utils import make_grid, save_image

from evaluate import load_pf, load_sit
from patch_flow.integrators import DualLoopSampler
from samplers import euler_maruyama_sampler


def compare_pixels(reference, replay):
    assert reference.shape == replay.shape
    delta = np.abs(reference.astype(np.float32) - replay.astype(np.float32))
    return dict(mae_0_255=float(delta.mean()), max_0_255=int(delta.max()),
                identical_fraction=float((delta == 0).mean()))


def check_loaded(model, path, key):
    state = torch.load(path, weights_only=False, mmap=True, map_location="cpu")[key]
    actual = model.state_dict()
    skipped = sorted(set(state) - set(actual))
    assert all(k.startswith("projectors.") for k in skipped)
    for k, value in actual.items():
        assert value.dtype == state[k].dtype and torch.equal(value.cpu(), state[k]), k
    return dict(identical_state_tensors=len(actual), unused_training_keys=skipped)


@torch.no_grad()
def main():
    assets = Path(os.environ["REPRO_WORK"]) / "assets"
    out = Path(os.environ["AUDIT_OUT"])
    result = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    torch.backends.cuda.matmul.allow_tf32 = True
    for name in ["sit-xl-2-dinov2-vit-b-irepa", "pft-b"]:
        pf = name == "pft-b"
        if pf:
            model, vae, scale, bias = load_pf(assets)
            reference = np.asarray(Image.open(out / "pft-official.png").convert("RGB"))
            weights = check_loaded(model, assets / "pft-b.ckpt", "state_dict")
        else:
            model, vae, scale, bias = load_sit(assets, name)
            with np.load(next((out / "sit").glob("*.npz"))) as archive:
                reference = archive["arr_0"]
            weights = check_loaded(model, assets / f"{name}.pt", "ema")
            save_image(torch.from_numpy(reference.copy()).permute(0, 3, 1, 2).float()/255,
                       out / "sit-official.png", nrow=4)
        entry = {"weights": weights}
        for precision in ["fp32_tf32", "bf16_autocast"]:
            torch.manual_seed(0)
            z = torch.randn((8 if pf else 4, 4, 32, 32), device="cuda")
            if pf:
                y = torch.tensor([207, 360, 387, 974, 88, 979, 417, 279], device="cuda")
            else:
                y = torch.randint(0, 1000, (4,), device="cuda")
            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16_autocast" else nullcontext()
            with ctx:
                if pf:
                    latent = DualLoopSampler(p=0.4, n_inner=4)(
                        model=model, x=z, timesteps=torch.linspace(0, 1, 101, device="cuda"),
                        y=y, uc_cond=torch.full_like(y, 1000), cfg_scale=4.0, progress=False)
                else:
                    latent = euler_maruyama_sampler(model, z, y, num_steps=250, cfg_scale=4.0)
            decoded = vae.decode(latent.float()/scale + bias).sample
            if pf:
                # The author's qualitative script rounds after converting the grid to [0,1].
                grid = make_grid(decoded, nrow=4, normalize=True, value_range=(-1, 1))
                replay = grid.mul(255).add_(0.5).clamp_(0,255).byte().permute(1,2,0).cpu().numpy()
            else:
                replay = ((decoded+1)*127.5).clamp(0,255).byte().permute(0,2,3,1).cpu().numpy()
            entry[precision] = compare_pixels(reference, replay)
            entry["class_ids"] = y.tolist()
        # Recreate the earlier evaluation batch and compare to its original lossless grid.
        pilot_name = "pft-dual" if pf else name
        pilot = Path(os.environ["REPRO_WORK"]) / "results" / pilot_name
        labels = torch.randperm(1000, generator=torch.Generator().manual_seed(1234))[:20].cuda()
        assert labels[:16].tolist() == json.loads((pilot/"sample_classes.json").read_text())
        torch.manual_seed(20261205)
        z = torch.randn(20, 4, 32, 32, device="cuda")
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if pf:
                latent = DualLoopSampler(p=0.4, n_inner=4)(
                    model=model, x=z, timesteps=torch.linspace(0, 1, 9, device="cuda"),
                    y=labels, cfg_scale=1.0, progress=False)
            else:
                latent = euler_maruyama_sampler(model, z, labels, num_steps=250, cfg_scale=1.0)
        decoded = vae.decode(latent.float()/scale + bias).sample
        pixels = ((decoded+1)*127.5).clamp(0,255).byte()
        grid = make_grid(pixels[:16], nrow=4).permute(1,2,0).cpu().numpy()
        entry["archived_cfg1_replay"] = compare_pixels(np.asarray(Image.open(pilot/"samples.png")), grid)
        torch.backends.cuda.matmul.allow_tf32 = True
        result[name] = entry
        print(name, entry, flush=True)
        del model, vae
    (out/"replay.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
