"""Paired teacher-free SiT-XL/2 pilots on the full ImageNet training split."""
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

MICRO_BATCH = 8
GLOBAL_BATCH = 256
PILOT_STEPS = 128
VAL_TIMES = (0.1, 0.5, 0.9)


def pair_weights(device: torch.device) -> Tensor:
    """Input: Tensor device for the fixed 16x16 patch grid.
    Output: Float32 [2,256,256] normalized near and far pair weights.
    Function: Count all ordered Manhattan-distance 1 and >=6 pairs separately.
    """
    axis = torch.arange(16, device=device)
    coords = torch.cartesian_prod(axis, axis)
    distance = (coords[:, None] - coords[None, :]).abs().sum(-1)
    masks = torch.stack([distance == 1, distance >= 6]).float()
    return masks / masks.sum(dim=(1, 2), keepdim=True)


def near_far(tokens: Tensor, weights: Tensor) -> Tensor:
    """Input: Floating patch tokens [B,256,D] and pair weights [2,256,256].
    Output: Differentiable float32 [B,2] per-image near and far cosine means.
    Function: Normalize each patch across channels and average its pairwise cosines.
    Example: scores[i,0] - scores[i,1] gives image i's LDS.
    """
    if tokens.ndim != 3 or tokens.size(1) != 256:
        raise ValueError(f"Expected [B,256,D] patch tokens, got {tokens.shape}")
    with torch.autocast(tokens.device.type, enabled=False):
        unit = F.normalize(tokens.float(), dim=-1, eps=1e-8)
        gram = unit @ unit.transpose(1, 2)
        return gram.flatten(1) @ weights.flatten(1).T


@torch.no_grad()
def evaluate(model: torch.nn.Module, moments: Tensor, scale: Tensor, bias: Tensor,
             weights: Tensor, activation: list[Tensor]) -> dict:
    """Input: Student, class-ordered validation moments [1000,8,32,32], VAE stats, masks and hook buffer.
    Output: Fixed-input MSE, near, far, LDS, and shuffled LDS by noise time.
    Function: Evaluate the same 128 classes, noises and position-wise permutations at each checkpoint.
    """
    model.eval()
    rng = torch.Generator().manual_seed(720000)
    ids = torch.randperm(1000, generator=rng)[:128]
    noise = torch.randn((128, 4, 32, 32), generator=rng).cuda()
    clean = (moments[ids, :4].cuda() - bias) * scale
    labels = ids.cuda()
    output = {}
    for time in VAL_TIMES:
        scores = []
        for start in range(0, len(ids), MICRO_BATCH):
            batch = slice(start, start + MICRO_BATCH)
            latent = (1 - time) * clean[batch] + time * noise[batch]
            t = torch.full((MICRO_BATCH,), time, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                velocity = model(latent, t, labels[batch])[0]
            tokens = activation.pop()
            spatial = near_far(tokens, weights)
            permutations = torch.rand(MICRO_BATCH, 256, generator=rng).argsort(0).cuda()
            shuffled = tokens[permutations, torch.arange(256, device="cuda")]
            shuffle_scores = near_far(shuffled, weights)
            mse = (velocity.float() - (noise[batch] - clean[batch])).square().flatten(1).mean(1)
            scores.append(torch.column_stack((mse, spatial, spatial[:, 0] - spatial[:, 1],
                                              shuffle_scores[:, 0] - shuffle_scores[:, 1])))
        means = torch.cat(scores).mean(0).tolist()
        output[str(time)] = dict(zip(("mse", "near", "far", "lds", "shuffled_lds"), means))
    model.train()
    return output


def save_metrics(directory: Path, history: list[dict]) -> None:
    """Input: Run directory and training/validation metrics at completed updates.
    Output: Metrics JSON and a loss-curve PNG in the run directory.
    Function: Plot train and fixed-time validation velocity MSE on the same axes.
    """
    import matplotlib.pyplot as plt
    (directory / "metrics.json").write_text(json.dumps(history, indent=2, allow_nan=False))
    fig, ax = plt.subplots()
    train = [r for r in history if "train_mse" in r]
    ax.plot([r["step"] for r in train], [r["train_mse"] for r in train], label="train")
    val = [r for r in history if "validation" in r]
    for time in VAL_TIMES:
        ax.plot([r["step"] for r in val], [r["validation"][str(time)]["mse"] for r in val],
                marker=".", label=f"val t={time}")
    ax.set(xlabel="Optimizer updates", ylabel="Velocity MSE")
    ax.legend()
    fig.savefig(directory / "loss.png", bbox_inches="tight")
    plt.close(fig)


def train(weight: float, directory: Path) -> None:
    """Input: Nonnegative pilot LDS weight and its run directory.
    Output: Atomic restart checkpoint, metrics, plot and pilot completion record.
    Function: Train matched seed-0 arms with 256 images per update and deterministic replay on resume.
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

    model.blocks[7].register_forward_hook(capture)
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
    if not history:
        history.append({"step": 0, "validation": evaluate(model, moments, scale, bias, weights, activation)})
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))
    indices = order[step * GLOBAL_BATCH:PILOT_STEPS * GLOBAL_BATCH].tolist()
    loader = iter(DataLoader(dataset, batch_size=MICRO_BATCH, sampler=indices, num_workers=4,
                             pin_memory=True, generator=torch.Generator().manual_seed(0)))
    accum = GLOBAL_BATCH // MICRO_BATCH
    for step in range(step + 1, PILOT_STEPS + 1):
        # Per-update streams pair posterior draws, noise times, Gaussian noise and CFG dropout across arms.
        torch.manual_seed(1000000 + step)
        totals = torch.zeros(3, device=device)
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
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
            spatial = near_far(tokens if weight else tokens.detach(), weights).mean(0)
            mse = F.mse_loss(velocity.float(), noise - clean)
            ((mse - weight * (spatial[0] - spatial[1])) / accum).backward()
            totals += torch.stack((mse.detach(), *spatial.detach())) / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 0.0001)
        mse_value, near, far = totals.tolist()
        row = dict(step=step, train_mse=mse_value, near=near, far=far, lds=near-far)
        print(row, flush=True)
        history.append(row)
        if step == 1 or step % 32 == 0:
            row["validation"] = evaluate(model, moments, scale, bias, weights, activation)
            torch.save(dict(step=step, weight=weight, model=model.state_dict(), ema=ema.state_dict(),
                            optimizer=optimizer.state_dict(), history=history), directory / "pending.pt")
            (directory / "pending.pt").replace(checkpoint)
            save_metrics(directory, history)
    save_metrics(directory, history)
    (directory / "done.json").write_text(json.dumps(dict(step=step, weight=weight)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weight", type=float, choices=(0.0, 0.05, 0.2))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    train(args.weight, args.directory)
