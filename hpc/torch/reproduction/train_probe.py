"""Exercise a real optimizer update using the upstream training losses on CPU."""
import argparse
import json
import os
from pathlib import Path

import torch
from torchvision.datasets import ImageFolder

from latents import crop
from models.autoencoder import VAE_F8D4
from models.sit import SiT_models
from loss import SILoss
from utils import SpatialNormalization
import vision_encoder


def irepa_components(work, name):
    vae = VAE_F8D4().eval()
    vae.load_state_dict(torch.load(work / "assets/sdvae-ft-mse-f8d4.pt", map_location="cpu"))
    stats = torch.load(work / "assets/sdvae-ft-mse-f8d4-latents-stats.pt", map_location="cpu")
    scale, bias = (stats[k].view(1,-1,1,1) for k in ["latents_scale", "latents_bias"])
    vision_encoder.PRETRAINED_DIR = work / "assets"
    encoder = vision_encoder.create_encoder(name, torch.device("cpu"))
    model = SiT_models["SiT-B/2"](input_size=32, z_dims=[encoder.embed_dim], use_cfg=True,
                                   encoder_depth=4, projection_layer_type="conv", proj_kwargs_kernel_size=3,
                                   qk_norm=False, fused_attn=True)
    objective = SILoss(proj_coeff="1.0")
    norm = SpatialNormalization("zscore")

    def loss(raw, label):
        with torch.no_grad():
            latent = (vae.encode(raw.float()/127.5-1).sample().float()-bias) * scale
            feats = encoder.forward_features(encoder.preprocess(raw))
            target = norm(feats["x_norm_patchtokens"], zscore_alpha=0.6)
        denoising, proj, _ = objective(model, latent, {"y": label}, zs=[target])
        return denoising.mean() + proj.mean(), [denoising.mean().item(), proj.mean().item()]
    return model, loss


def pf_components(work):
    from patch_flow.trainer import LatentPatchForcingTrainer
    from patch_flow.first_stage import FrozenDiffusersVAE
    from patch_flow.models.pf_transformer import PatchForcingDiT
    from omegaconf import OmegaConf
    repo = Path(__file__).resolve().parents[3]
    config = OmegaConf.load(repo / "patch-forcing/configs/model/pft-b.yaml")
    config.params.compile = False
    model = PatchForcingDiT(**config.params)
    flow = OmegaConf.load(repo / "patch-forcing/configs/trainer/patch_flow.yaml").params.flow
    # Supply the production LTG flow as config, as in train.py.
    trainer = LatentPatchForcingTrainer(model=model, first_stage=FrozenDiffusersVAE(str(work/"assets/sd-vae-ft-ema")),
                                        flow=flow, ema_rate=0)
    def loss(raw, label):
        total, parts = trainer({"image":raw.float()/127.5-1, "label":label})
        return total, [parts["flow_loss"].item(), parts["sigma_loss"].item()]
    return model, loss


def run(name):
    torch.manual_seed(1234)
    work = Path(os.environ["REPRO_WORK"])
    dataset = ImageFolder(work/"data/imagenet/train", transform=crop)
    model, objective = pf_components(work) if name=="pft" else irepa_components(work, name)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0, foreach=False)
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(45))[:8].tolist()
    results = []
    probe_param = model.final_layer.linear.weight
    start = probe_param.detach().clone()
    for step in range(4):
        batch = [dataset[i] for i in indices[2*step:2*step+2]]
        raw = torch.stack([x for x,y in batch])
        labels = torch.tensor([y for x,y in batch])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            total, parts = objective(raw, labels)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        entry = dict(step=step+1, labels=labels.tolist(), loss=total.item(), components=parts, grad_norm=norm.item())
        results.append(entry)
        print(name, entry, flush=True)
    delta = (probe_param.detach()-start).abs().max().item()
    assert delta>0 and all(torch.isfinite(torch.tensor(r["loss"])) for r in results)
    out = work/"cpu-probe"/name
    out.mkdir(parents=True,exist_ok=True)
    (out/"training.json").write_text(json.dumps(dict(history=results,max_output_weight_change=delta),indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name",choices=["pft","dinov2-vit-b","mocov3-vit-b"])
    run(p.parse_args().name)
