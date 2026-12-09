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

from batch_probe import double_center, load_fork

PILOT = Path(__file__).resolve().parents[1] / "20261207_sit_block8_lds"
sys.path.insert(0, str(PILOT))
from train import MICRO_BATCH, GLOBAL_BATCH, evaluate, near_far, pair_weights, save_metrics

FORK_STEP = 100_000
UPDATES = 10_000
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
    # Each epoch has its own reproducible permutation, including the second pass over ImageNet.
    indices = []
    position = step * GLOBAL_BATCH
    while position < UPDATES * GLOBAL_BATCH:
        epoch, offset = divmod(position, len(dataset))
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(100000 + epoch))
        count = min(len(dataset) - offset, UPDATES * GLOBAL_BATCH - position)
        indices.extend(order[offset:offset + count].tolist())
        position += count
    loader = iter(DataLoader(dataset, batch_size=GLOBAL_BATCH, sampler=indices, num_workers=4,
                             pin_memory=True, generator=torch.Generator().manual_seed(0)))
    for step in range(step + 1, UPDATES + 1):
        torch.manual_seed(1000000 + FORK_STEP + step)
        optimizer.zero_grad(set_to_none=True)
        images, labels = next(loader)
        with torch.no_grad():
            # Preserve the reference frozen VAE preprocessing batch. The trainable SiT sees all 256.
            posterior_means, posterior_stds = [], []
            for pixels in images.split(MICRO_BATCH):
                posterior = vae.encode(pixels.cuda().float().div(127.5).sub(1))
                posterior_means.append(posterior.mean)
                posterior_stds.append(posterior.std)
            mean = torch.cat(posterior_means)
            clean = (mean + torch.cat(posterior_stds) * torch.randn_like(mean) - bias) * scale
            t = torch.rand((GLOBAL_BATCH, 1, 1, 1), device=device)
            noise = torch.randn_like(clean)
            latent = (1 - t) * clean + t * noise
        with torch.autocast("cuda", dtype=torch.bfloat16):
            velocity = model(latent, t.flatten(), labels.cuda())[0]
        tokens = activation.pop()
        mse = F.mse_loss(velocity.float(), noise - clean)
        with torch.set_grad_enabled(weight > 0):
            spatial = near_far(double_center(tokens), weights).mean(0)
            lds = spatial[0] - spatial[1]
        loss = mse - weight * lds if weight else mse
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 0.0001)
        mse_value, near, far = torch.stack((mse.detach(), *spatial.detach())).tolist()
        row = dict(step=step, train_mse=mse_value, near=near, far=far, centered_lds=near-far,
                   weighted_lds=-weight*(near-far))
        del loss, mse, lds, velocity, spatial, tokens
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
    torch.save(dict(step=FORK_STEP + step, weight=weight, ema=ema.state_dict()), directory / "ema.tmp")
    (directory / "ema.tmp").replace(directory / "ema_110k.pt")
    (directory / "done.json").write_text(json.dumps(dict(step=step, weight=weight)))



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weight", type=float, choices=(0.0, 0.01, 0.05, 0.2))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    train(args.weight, args.directory)
