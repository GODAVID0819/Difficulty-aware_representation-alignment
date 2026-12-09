"""Evaluate the freshly trained online weights at common noise, labels, and t=0.5."""
import json
import os
from pathlib import Path

import torch
from diffusers import AutoencoderKL
from jutils import instantiate_from_config
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from latents import crop
from models.sit import SiT_models


def unique(paths):
    paths = list(paths)
    if len(paths) != 1:
        raise RuntimeError(f"Expected one completed run, found {paths}")
    return paths[0]


def model_from_run(path, kind):
    ckpt = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    if kind=="sit":
        assert ckpt["steps"] == 100
        model = SiT_models["SiT-B/2"](input_size=32, use_cfg=True, eval_mode=True, encoder_depth=4,
                                     fused_attn=True, qk_norm=False)
        state = {k:v for k,v in ckpt["model"].items() if not k.startswith("projectors.")}
    else:
        assert ckpt["global_step"] == 100
        config = ckpt["hyper_parameters"]["model"]
        config["params"]["compile"] = False
        model = instantiate_from_config(config)
        state = {k.removeprefix("model."):v for k,v in ckpt["state_dict"].items() if k.startswith("model.")}
    model.load_state_dict(state, strict=True, assign=True)
    return model.cuda().eval()


@torch.inference_mode()
def main():
    work = Path(os.environ["REPRO_WORK"])
    data = work/"data"
    moments = torch.load(data/"val-moments.pt")
    torch.manual_seed(1653)
    mean, std = moments.chunk(2, dim=1)
    stats = torch.load(work/"assets/sdvae-ft-mse-f8d4-latents-stats.pt", map_location="cpu")
    sit = (mean+std*torch.randn_like(mean)-stats["latents_bias"].view(1,-1,1,1))*stats["latents_scale"].view(1,-1,1,1)
    dataset = ImageFolder(data/"imagenet/val", transform=crop)
    vae = AutoencoderKL.from_pretrained(work/"assets/sd-vae-ft-ema").cuda().eval()
    pft = []
    for x, _ in DataLoader(dataset,batch_size=16,num_workers=4):
        posterior = vae.encode(x.cuda().float()/127.5-1).latent_dist
        pft.append((posterior.sample()*vae.config.scaling_factor).cpu())
    del vae
    pft = torch.cat(pft)
    noise = torch.randn(sit.shape, generator=torch.Generator().manual_seed(991))
    labels = torch.tensor(dataset.targets)
    assert labels.tolist() == list(range(1000))
    groups = {}
    for enc in ["dinov2-vit-b", "mocov3-vit-b"]:
        groups[enc] = [(m, "sit", unique(work.glob(f"training/{enc}-{m}-*/checkpoints/0000100.pt")))
                       for m in ["repa", "irepa"]]
    groups["patch_forcing"] = [(m, m, unique(work.glob(f"logs/repro/{e}/*/*/checkpoints/step000100.ckpt")))
                               for m, e in [("global", "imnet-dit-b_lognorm"),("patch","imnet-pft-b")]]
    results = {}
    for group, runs in groups.items():
        errors = []
        row = {}
        for name, kind, path in runs:
            model = model_from_run(path,kind)
            clean = sit if kind=="sit" else pft
            x = (noise+clean)/2
            target = (noise-clean) if kind=="sit" else (clean-noise)
            mse = []
            for xb,yb,tb in zip(x.split(20), labels.split(20),target.split(20)):
                t = torch.full((len(xb),256) if kind=="patch" else (len(xb),),0.5, device="cuda")
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    v = model(xb.cuda(),t,yb.cuda())
                if kind=="sit":
                    v = v[0]
                mse.append((v.float().cpu()-tb).square().mean((1,2,3)))
            mse = torch.cat(mse)
            assert torch.isfinite(mse).all()
            errors.append(mse)
            row[name]=mse.mean().item()
            row["zero_output_mse"]=target.square().mean().item()
            del model
        d = errors[1]-errors[0]
        se = d.std().item()/len(d)**0.5
        row["paired_difference"]=d.mean().item()
        row["paired_95pct"]=[d.mean().item()-1.96*se,d.mean().item()+1.96*se]
        results[group]=row
    print(results)
    (work/"results/training_validation.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
