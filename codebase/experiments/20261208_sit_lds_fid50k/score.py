"""Float64 FID using the 2048-dimensional Inception feature moments."""
import torch
from torch import Tensor


def fid(real_mean: Tensor, real_cov: Tensor, fake_mean: Tensor, fake_cov: Tensor) -> float:
    """Input: Two float64 mean vectors and their unbiased covariance matrices.
    Output: Scalar Frechet Inception distance.
    Function: Compute the covariance cross term using a symmetric eigendecomposition.
    """
    eigenvalues, vectors = torch.linalg.eigh(real_cov)
    root = (vectors * eigenvalues.clamp_min(0).sqrt()) @ vectors.T
    product = root @ fake_cov @ root
    cross = torch.linalg.eigvalsh((product + product.T) / 2).clamp_min(0).sqrt().sum()
    return ((real_mean - fake_mean).square().sum() + real_cov.trace() + fake_cov.trace() - 2 * cross).item()
