"""Patch-level validation of predicted denoising difficulty."""

import torch
import torch.nn.functional as F


def difficulty_error_correlation(
    velocity: torch.Tensor,
    target: torch.Tensor,
    log_variance: torch.Tensor,
    patch_size: int,
) -> torch.Tensor:
    """Mean within-image Pearson correlation of uncertainty and patch MSE.

    Averaging the uncertainty map and velocity error over the same spatial
    patches avoids confounding a correlation with the timestep across images.
    Constant maps have zero correlation by convention.
    """
    if velocity.shape != target.shape or velocity.ndim != 4:
        raise ValueError("velocity and target must have matching BCHW shapes")
    if log_variance.shape != (velocity.shape[0], 1, *velocity.shape[2:]):
        raise ValueError("log_variance must have shape (batch, 1, height, width)")
    if patch_size < 1 or any(side % patch_size for side in velocity.shape[2:]):
        raise ValueError("patch_size must divide both spatial dimensions")

    error = F.avg_pool2d((velocity.float() - target.float()).square().mean(1, keepdim=True), patch_size)
    predicted = F.avg_pool2d(log_variance.float(), patch_size)
    error = error.flatten(1)
    predicted = predicted.flatten(1)
    error = error - error.mean(dim=1, keepdim=True)
    predicted = predicted - predicted.mean(dim=1, keepdim=True)
    covariance = (error * predicted).sum(dim=1)
    denominator = error.square().sum(dim=1).sqrt() * predicted.square().sum(dim=1).sqrt()
    correlation = torch.where(denominator > 1e-12, covariance / denominator.clamp_min(1e-12), 0.0)
    return correlation.mean()
