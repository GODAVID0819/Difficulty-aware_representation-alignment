"""Frozen DINOv2 patch targets and the uniform REPA objective."""

import torch
import torch.nn as nn
import torch.nn.functional as F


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


def repa_loss(student: torch.Tensor, teacher: torch.Tensor, weights=None) -> torch.Tensor:
    """Negative patchwise cosine similarity, averaged over images and patches."""
    if student.ndim != 3 or student.shape != teacher.shape:
        raise ValueError(
            f"REPA requires matching (batch, patches, channels) tensors; "
            f"got {tuple(student.shape)} and {tuple(teacher.shape)}"
        )
    cosine = F.cosine_similarity(student.float(), teacher.float(), dim=-1)
    if weights is not None:
        if weights.shape != cosine.shape:
            raise ValueError("REPA weights must match the patch grid")
        cosine = cosine * weights.detach()
    return -cosine.mean()


class DinoV2Teacher(nn.Module):
    """Extract clean-image DINOv2 patch tokens aligned to a 16x16 latent grid.

    The 256x256 training crop is resized as a whole to 224x224. DINOv2-B/14
    then emits 16x16 patch tokens, matching a 32x32 latent with patch size 2.
    """

    def __init__(self, model_name: str = "facebook/dinov2-base", hub_repo=None, checkpoint=None):
        super().__init__()
        self.local_hub = hub_repo is not None
        if self.local_hub:
            self.encoder = torch.hub.load(hub_repo, "dinov2_vitb14", source="local", pretrained=False)
            self.encoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            self.output_dim = self.encoder.embed_dim
        else:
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
        if self.local_hub:
            tokens = self.encoder.forward_features(pixels)["x_norm_patchtokens"]
        else:
            tokens = self.encoder(pixel_values=pixels).last_hidden_state[:, 1:]
        if tokens.shape[1] != 256:
            raise ValueError(f"Expected 256 DINOv2 patch tokens, got {tokens.shape[1]}")
        return tokens
