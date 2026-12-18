"""Frozen DINOv2 patch targets and the uniform REPA objective."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def select_patch_mask(log_variance, patch_size, mode="uniform", fraction=0.25, seed=2025):
    """Rank detached, patch-averaged log variance; larger values mean harder.

    Random selection uses its own generator so it cannot change training noise,
    class dropout or VAE RNG streams in the matched experiments.
    """
    if mode not in {"uniform", "hard", "easy", "random"}:
        raise ValueError(f"Unknown selection mode: {mode}")
    if not 0 < fraction <= 1:
        raise ValueError("selection fraction must be in (0, 1]")
    if log_variance.ndim != 4 or log_variance.shape[1] != 1 or patch_size < 1:
        raise ValueError("Expected B1HW log variance and positive patch size")
    if any(side % patch_size for side in log_variance.shape[-2:]):
        raise ValueError("patch_size must divide the uncertainty grid")
    scores = F.avg_pool2d(log_variance.detach().float(), patch_size).flatten(1)
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite patch selection scores")
    count = scores.shape[1]
    if mode == "uniform":
        return torch.ones_like(scores, dtype=torch.bool), scores
    k = max(1, math.ceil(count * fraction))
    if mode == "random":
        generator = torch.Generator(device=scores.device).manual_seed(seed)
        ranks = torch.rand(scores.shape, device=scores.device, generator=generator)
    else:
        ranks = scores if mode == "hard" else -scores
    indices = ranks.argsort(dim=1, descending=True, stable=True)[:, :k]
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, indices, True)
    return mask, scores


def repa_loss(student: torch.Tensor, teacher: torch.Tensor, mask=None,
              normalization="selected", uniform_share=0.0) -> torch.Tensor:
    """Negative cosine loss; `all` keeps each selected token's full-grid weight.

    `selected` preserves the historical selected-token mean. `all` divides by
    every token, so a 25% mask contributes one quarter of the selected mean.
    Neither option changes the token mask or the outer REPA coefficient.
    """
    if normalization not in {"selected", "all"}:
        raise ValueError("normalization must be 'selected' or 'all'")
    if not 0 <= uniform_share <= 1 or (uniform_share and normalization != "selected"):
        raise ValueError("A uniform mixture requires selected-token normalization and a share in [0, 1]")
    if student.ndim != 3 or student.shape != teacher.shape:
        raise ValueError(
            f"REPA requires matching (batch, patches, channels) tensors; "
            f"got {tuple(student.shape)} and {tuple(teacher.shape)}"
        )
    losses = -F.cosine_similarity(student.float(), teacher.float(), dim=-1)
    if mask is None:
        return losses.mean()
    if mask.shape != losses.shape or mask.dtype != torch.bool:
        raise ValueError("REPA mask must be boolean with shape (batch, patches)")
    counts = mask.sum(dim=1)
    if (counts == 0).any():
        raise ValueError("Each image must select at least one alignment patch")
    denominator = counts if normalization == "selected" else losses.shape[1]
    selected = ((losses * mask).sum(dim=1) / denominator).mean()
    return torch.lerp(selected, losses.mean(), uniform_share) if uniform_share else selected


class DinoV2Teacher(nn.Module):
    """Extract clean-image DINOv2 patch tokens aligned to a 16x16 latent grid.

    The 256x256 training crop is resized as a whole to 224x224. DINOv2-B/14
    then emits 16x16 patch tokens, matching a 32x32 latent with patch size 2.
    """

    def __init__(self, model_name: str = "facebook/dinov2-base"):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(model_name)
        self.output_dim = self.encoder.config.hidden_size
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("DINOv2 expects RGB images with shape (batch, 3, height, width)")
        # The data loader emits images in [-1, 1]. Keep the full crop so patch
        # coordinates remain aligned with the latent diffusion transformer.
        pixels = F.interpolate(images.float(), size=(224, 224), mode="bicubic", align_corners=False)
        pixels = ((pixels + 1.0) * 0.5).clamp(0, 1)
        pixels = (pixels - self.mean) / self.std
        tokens = self.encoder(pixel_values=pixels).last_hidden_state[:, 1:]
        if tokens.shape[1] != 256:
            raise ValueError(f"Expected 256 DINOv2 patch tokens, got {tokens.shape[1]}")
        return tokens
