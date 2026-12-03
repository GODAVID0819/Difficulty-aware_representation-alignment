"""Frozen DINOv2 patch targets and the uniform REPA objective."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def repa_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Negative patchwise cosine similarity, averaged over images and patches."""
    if student.ndim != 3 or student.shape != teacher.shape:
        raise ValueError(
            f"REPA requires matching (batch, patches, channels) tensors; "
            f"got {tuple(student.shape)} and {tuple(teacher.shape)}"
        )
    return -F.cosine_similarity(student.float(), teacher.float(), dim=-1).mean()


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
