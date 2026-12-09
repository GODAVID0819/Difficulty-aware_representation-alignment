"""Patch-aligned RGB targets and fixed-validation representation measurements."""
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from latents import crop
from metrics.spatial_metrics import metric_lds
from utils import spatial_zscore


class CleanTarget(nn.Module):
    """Map each non-overlapping 16×16 RGB patch to one 768-vector."""

    def __init__(self) -> None:
        """Input: None.
        Output: Randomly initialized CNN/MLP and fixed ImageNet RGB statistics.
        Function: Construct the common target encoder for both arms.
        """
        super().__init__()
        self.convs = nn.Sequential(nn.Conv2d(3, 32, 4, 4), nn.GELU(),
                                   nn.Conv2d(32, 64, 4, 4), nn.GELU())
        self.mlp = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 768))
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, images: Tensor) -> Tensor:
        """Input: Clean uint8 RGB crops [B,3,256,256].
        Output: Floating row-major patch tokens [B,256,768].
        Function: Standardize RGB and apply the patch CNN and channel MLP.
        """
        if images.dtype != torch.uint8 or images.shape[1:] != (3, 256, 256):
            raise ValueError(f"Expected uint8 [B,3,256,256], got {images.dtype} {images.shape}")
        features = self.convs((images.float().div(255) - self.mean) / self.std)
        return self.mlp(features.flatten(2).transpose(1, 2))


class SpatialZScoreTarget(CleanTarget):
    """Apply iREPA's partial spatial centering to the frozen clean RGB target."""

    def forward(self, images: Tensor) -> Tensor:
        """Input: Same uint8 RGB crops [B,3,256,256] as CleanTarget.
        Output: FP32 normalized patch features [B,256,768].
        Function: Subtract 0.6 of each image/channel's spatial mean and scale by its spatial std.
        """
        tokens = super().forward(images)
        return spatial_zscore(tokens.float(), alpha=0.6)


def effective_rank(gram: Tensor) -> float:
    """Input: Uncentered float64 feature Gram matrix X.T @ X, [D,D].
    Output: Entropy effective rank of singular values, zero for a zero matrix.
    Function: Recover singular values without storing every image token.
    """
    values = torch.linalg.eigvalsh(gram).clamp_min(0).sqrt()
    if values.sum() == 0:
        return 0.
    p = values / values.sum()
    return float((-torch.special.xlogy(p, p).sum()).exp())


@torch.inference_mode()
def target_metrics(teacher: CleanTarget, val_dir: Path) -> dict:
    """Input: CNN and fixed validation folder with one RGB image per class.
    Output: Raw and token-L2-normalized effective ranks and mean image LDS.
    Function: Aggregate all 256 tokens from each of the same 1000 clean crops.
    """
    dataset = ImageFolder(val_dir, transform=crop)
    if dataset.targets != list(range(1000)):
        raise ValueError(f"Expected one validation image per class in {val_dir}")
    device = teacher.mean.device
    grams = torch.zeros(2, 768, 768, device=device, dtype=torch.float64)
    lds_sum = torch.zeros((), device=device)
    for images, _ in DataLoader(dataset, batch_size=8, num_workers=2):
        tokens = teacher(images.to(device))
        lds_sum += metric_lds(tokens, 16, 16).sum()
        flat = tokens.flatten(0, 1).double()
        for gram, features in zip(grams, (flat, F.normalize(flat, dim=1))):
            gram.addmm_(features.T, features)
    return dict(images=len(dataset), rank_raw=effective_rank(grams[0].cpu()),
                rank_l2=effective_rank(grams[1].cpu()), lds=float(lds_sum / len(dataset)))
