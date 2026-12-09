"""Patch Forcing uses t=0 for noise and t=1 for clean VAE latents."""
import math

import torch
from torch import Tensor
from torch.nn import functional as F


def sample_patch_times(batch_size, num_patches, device, loc=0.7, scale=1.0, std=0.6):
    """Logit-normal maximum time and lower-half truncated Gaussian per token."""
    maximum = (loc + scale * torch.randn(batch_size, device=device)).sigmoid()[:, None]
    width = (maximum / 2).clamp(max=std)
    times = maximum - width * torch.randn(batch_size, num_patches, device=device).abs()
    return torch.where(times < 0, torch.rand_like(times) * maximum, times)


def interpolate(clean: Tensor, noise: Tensor, times: Tensor, patch_size: int):
    """Return the noisy latent and velocity target for row-major patch times."""
    if clean.ndim != 4 or noise.shape != clean.shape:
        raise ValueError("clean and noise must have matching BCHW shapes")
    b, _, h, w = clean.shape
    if patch_size < 1 or h % patch_size or w % patch_size:
        raise ValueError("patch_size must divide the latent height and width")
    rows, cols = h // patch_size, w // patch_size
    if times.shape != (b, rows * cols):
        raise ValueError(f"Expected patch times of shape {(b, rows * cols)}")
    grid = times.reshape(b, 1, rows, cols)
    grid = grid.repeat_interleave(patch_size, 2).repeat_interleave(patch_size, 3)
    return grid * clean + (1 - grid) * noise, clean - noise


def denoising_losses(velocity: Tensor, target: Tensor, log_variance: Tensor):
    """Flow-matching MSE and Gaussian NLL for the uncertainty head."""
    mse = F.mse_loss(velocity.float(), target.float())
    error = target.float() - velocity.detach().float()
    logvar = log_variance.float().clamp(-30, 20)
    nll = 0.5 * (math.log(2 * math.pi) + logvar + error.square() * (-logvar).exp())
    return mse, nll.mean()
