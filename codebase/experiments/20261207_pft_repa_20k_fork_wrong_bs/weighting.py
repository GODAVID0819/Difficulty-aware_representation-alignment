"""Matched selective REPA supervision for the archived batch-16 experiment."""
import torch
import torch.nn.functional as F

from patch_flow.trainer_repa import REPAPatchForcingTrainer


@torch.no_grad()
def patch_weights(log_variance, times, patch_size, policy):
    """Allocate equal mass within each image and local timestep group."""
    if policy == "uniform":
        return None
    if policy not in ("hard", "easy", "random"):
        raise ValueError(f"Unknown patch weighting policy: {policy}")
    score = F.avg_pool2d(log_variance.float(), patch_size).flatten(1)
    if score.shape != times.shape or score.shape[1] % 16:
        raise ValueError("Expected aligned patch grids and groups of 16 timesteps")
    if policy == "random":
        score = torch.rand_like(score)
    order = times.argsort(dim=1, stable=True)
    grouped = score.gather(1, order).reshape(score.shape[0], -1, 16)
    # Complementary hard/easy sets, including when scores tie.
    ranks = grouped.argsort(dim=-1, stable=True).argsort(dim=-1)
    selected = ranks < 8 if policy == "easy" else ranks >= 8
    return torch.empty_like(score).scatter_(1, order, 2.0 * selected.flatten(1).float())


class WeightedTrainer(REPAPatchForcingTrainer):
    weighting = staticmethod(patch_weights)
