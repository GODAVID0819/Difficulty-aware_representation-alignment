"""Frozen patchwise targets for normalized clean ImageNet VAE latents."""
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def patchify(clean: Tensor) -> Tensor:
    """Input: Floating clean latents [B,4,32,32].
    Output: [B,256,16] tokens in raster order.
    Function: Flatten disjoint 2x2 patches in channel, row, column order.
    Example: Token 1 contains clean[:, :, :2, 2:4] flattened per image.
    """
    if clean.ndim != 4 or clean.shape[1:] != (4, 32, 32) or not clean.is_floating_point():
        raise ValueError(f"Expected floating [B,4,32,32] clean latents, got {clean.dtype} {clean.shape}")
    return F.unfold(clean, kernel_size=2, stride=2).transpose(1, 2)


def make_target(arm: str) -> nn.Module:
    """Input: Arm name orthogonal or mlp.
    Output: Frozen FP32 module mapping 16-dimensional patches to 768 features.
    Function: Draw a column-orthonormal matrix or initialize two bias-free linear layers with GELU.
    """
    if arm == "orthogonal":
        target = nn.Linear(16, 768, bias=False)
        nn.init.orthogonal_(target.weight)
    elif arm == "mlp":
        target = nn.Sequential(nn.Linear(16, 1024, bias=False), nn.GELU(), nn.Linear(1024, 768, bias=False))
    else:
        raise ValueError(f"Unknown latent target {arm!r}")
    return target.eval().requires_grad_(False)


@torch.inference_mode()
def measure_target(target: nn.Module, work: Path, scale: Tensor, bias: Tensor) -> dict:
    """Input: Frozen patch encoder, cached validation posteriors, channelwise latent scale and bias.
    Output: Centered effective rank and mean within-image off-diagonal token cosine.
    Function: Measure target geometry on the same 64 validation posterior draws as the velocity probe.
    """
    moments = torch.load(work / "data/val-moments.pt", weights_only=True, map_location="cpu")
    rng = torch.Generator().manual_seed(777)
    ids = torch.randperm(1000, generator=rng)[:64]
    mean, std = moments[ids].chunk(2, 1)
    clean = ((mean + std * torch.randn(mean.shape, generator=rng)).to(scale.device) - bias) * scale
    tokens = target(patchify(clean)).double()
    unit = F.normalize(tokens, dim=-1)
    count = tokens.shape[1]
    cosine = (unit.sum(1).square().sum(-1) - unit.square().sum((1, 2))) / (count * (count - 1))
    flat = tokens.flatten(0, 1)
    flat -= flat.mean(0)
    singular = torch.linalg.eigvalsh(flat.T @ flat).clamp_min(0).sqrt()
    probabilities = singular / singular.sum()
    rank = (-torch.special.xlogy(probabilities, probabilities).sum()).exp()
    return dict(images=len(ids), centered_effective_rank=rank.item(), mean_intra_image_cosine=cosine.mean().item())
