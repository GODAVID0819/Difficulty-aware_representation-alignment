"""Continue the 100K vanilla SiT-XL/2 under four matched LDS objectives."""
import argparse
from copy import deepcopy
import json
import os
import sys
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from latents import crop
from models.autoencoder import VAE_F8D4
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from diffusion_alignment.models import SiT_models

from fork_checkpoint import load_fork
from generate_eval import sample_fid
from summarize import summarize

PILOT = Path(__file__).resolve().parents[1] / "20261207_sit_block8_lds"
sys.path.insert(0, str(PILOT))
from train import MICRO_BATCH, GLOBAL_BATCH, evaluate, near_far, pair_weights, save_metrics

FORK_STEP = 100_000
UPDATES = 1000
SOURCE = PILOT.parent / "20261207_spatial_lds_without_repa/assets/sit-xl-2-without-repa.pt"


def train(weight: float, directory: Path) -> None:
    """Input: Nonnegative LDS weight and its run directory.
    Output: Atomic restart checkpoint, metrics, plot and completion record.
    Function: Continue the audited 100K online/EMA/optimizer states with 256 images per update and deterministic replay on resume.
    """
    directory.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ["REPRO_WORK"])
    torch.manual_seed(0)
    device = torch.device("cuda")
    model = SiT_models["SiT-XL/2"](input_size=32, z_dims=[], use_cfg=True, encoder_depth=8,
                                     qk_norm=False, fused_attn=True).to(device)
    ema = deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0, fused=True)
    vae = VAE_F8D4().eval().requires_grad_(False)
    vae.load_state_dict(torch.load(work / "assets/sdvae-ft-mse-f8d4.pt", map_location="cpu"))
    vae.to(device)
    stats = torch.load(work / "assets/sdvae-ft-mse-f8d4-latents-stats.pt", map_location="cpu")
    scale, bias = [stats[k].to(device).view(1, 4, 1, 1) for k in ("latents_scale", "latents_bias")]
    moments = torch.load(work / "data/val-moments.pt", map_location="cpu")
    if moments.shape != (1000, 8, 32, 32):
        raise ValueError(f"Expected 1000 class-ordered validation posteriors, got {moments.shape}")
    weights = pair_weights(device)
    activation = []

    def capture(module: torch.nn.Module, args: tuple, tokens: Tensor) -> None:
        """Input: Block 8, its inputs, and output [B,256,D].
        Output: None. Append the live hidden tensor to the caller-owned buffer.
        Function: Expose unprojected tokens from the same forward pass as the velocity.
        """
        activation.append(tokens)

    hook = model.blocks[7].register_forward_hook(capture)
    dataset = ImageFolder("/imagenet/train", transform=crop)
    if (len(dataset), len(dataset.classes)) != (1281167, 1000):
        raise ValueError(f"Expected ImageNet train, got {len(dataset)} images and {len(dataset.classes)} classes")
    history = []
    step = 0
    checkpoint = directory / "latest.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        if state["weight"] != weight:
            raise ValueError(f"Checkpoint LDS weight {state['weight']} differs from requested {weight}")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        step, history = state["step"], state["history"]
        del state
    else:
        adam_step = load_fork(SOURCE, model, ema, optimizer, scale, bias)
        print(f"Restored vanilla step {FORK_STEP} with AdamW counter {adam_step}", flush=True)
    if not history:
        history.append({"step": 0, "validation": evaluate(model, moments, scale, bias, weights, activation)})
    if weight == 0 and not (directory / "fid_100k/metrics.json").exists():
        hook.remove()
        sample_fid(model, vae, scale, bias, work, directory / "fid_100k")
        hook = model.blocks[7].register_forward_hook(capture)
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(100000))
    indices = order[step * GLOBAL_BATCH:UPDATES * GLOBAL_BATCH].tolist()
    loader = iter(DataLoader(dataset, batch_size=MICRO_BATCH, sampler=indices, num_workers=4,
                             pin_memory=True, generator=torch.Generator().manual_seed(0)))
    accum = GLOBAL_BATCH // MICRO_BATCH
    for step in range(step + 1, UPDATES + 1):
        # Per-update streams pair posterior draws, noise times, Gaussian noise and CFG dropout across arms.
        torch.manual_seed(1000000 + FORK_STEP + step)
        totals = torch.zeros(3, device=device)
        optimizer.zero_grad(set_to_none=True)
        gradient_stats = {}
        for micro in range(accum):
            images, labels = next(loader)
            with torch.no_grad():
                posterior = vae.encode(images.cuda().float().div(127.5).sub(1))
                clean = (posterior.sample() - bias) * scale
                t = torch.rand((MICRO_BATCH, 1, 1, 1), device=device)
                noise = torch.randn_like(clean)
                latent = (1 - t) * clean + t * noise
            with torch.autocast("cuda", dtype=torch.bfloat16):
                velocity = model(latent, t.flatten(), labels.cuda())[0]
            tokens = activation.pop()
            spatial = near_far(tokens, weights).mean(0)
            mse = F.mse_loss(velocity.float(), noise - clean)
            lds_loss = spatial[1] - spatial[0]
            if micro == 0 and (step in (1, 10) or step % 100 == 0):
                # Measure the two loss gradients at the same raw block-8 hidden tensor.
                gm = torch.autograd.grad(mse, tokens, retain_graph=True)[0].float().flatten()
                gs = torch.autograd.grad(lds_loss, tokens, retain_graph=True)[0].float().flatten()
                nm, ns = gm.norm(), gs.norm()
                gradient_stats = dict(mse_grad_norm=nm.item(), lds_grad_norm=ns.item(),
                                      weighted_grad_ratio=(weight * ns / nm).item(),
                                      grad_cosine=(torch.dot(gm, gs) / (nm * ns)).item())
            ((mse + weight * lds_loss) / accum).backward()
            totals += torch.stack((mse.detach(), *spatial.detach())) / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 0.0001)
        mse_value, near, far = totals.tolist()
        row = dict(step=step, train_mse=mse_value, near=near, far=far, lds=near-far, weighted_lds=-weight*(near-far), **gradient_stats)
        print(row, flush=True)
        history.append(row)
        if step in (1, 10) or step % 100 == 0:
            row["validation"] = evaluate(model, moments, scale, bias, weights, activation)
            torch.save(dict(step=step, weight=weight, model=model.state_dict(), ema=ema.state_dict(),
                            optimizer=optimizer.state_dict(), history=history), directory / "pending.pt")
            (directory / "pending.pt").replace(checkpoint)
            save_metrics(directory, history)
    save_metrics(directory, history)
    hook.remove()
    sample_fid(model, vae, scale, bias, work, directory / "fid_101k")
    (directory / "done.json").write_text(json.dumps(dict(step=step, weight=weight)))
    summarize(directory.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weight", type=float, choices=(0.0, 0.01, 0.05, 0.2))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    train(args.weight, args.directory)
