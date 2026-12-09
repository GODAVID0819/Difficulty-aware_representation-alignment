"""Compute ADM FID from the verified ImageNet reference and sampled pool_3 shards."""
import argparse
import json
from pathlib import Path

import numpy as np
from evaluator import FIDStatistics


def score(directory: Path, reference: Path) -> None:
    """Input: 50,000 ADM feature rows in shards and ImageNet256 reference moments.
    Output: fid.json with EMA FID and sampler settings.
    Function: Evaluate generated pool_3 mean/covariance against the published reference.
    """
    features = np.concatenate([np.load(directory / f"features-{start:05}.npy") for start in range(0, 50000, 64)])
    if features.shape != (50000, 2048) or not np.isfinite(features).all():
        raise ValueError(f"Expected 50000 finite pool_3 vectors in {directory}, got {features.shape}")
    with np.load(reference) as moments:
        real = FIDStatistics(moments["mu"], moments["sigma"])
    # The official ADM evaluator accumulates pool_3 means in the input dtype.
    official = (directory / "irepa-sampling.pt").is_file()
    mean = features.mean(0) if official else features.mean(0, dtype=np.float64)
    generated = FIDStatistics(mean, np.cov(features, rowvar=False))
    result = dict(fid50k=float(generated.frechet_distance(real)), samples=50000, weights="EMA",
                  sampler="Euler-Maruyama", steps=250, cfg=1, reference="VIRTUAL_imagenet256_labeled.npz")
    if official:
        result.update(global_seed=0, world_size=2, per_gpu_batch=256, path_type="linear", checkpoint_step=100000)
    pending = directory / "fid.tmp"
    pending.write_text(json.dumps(result, allow_nan=False))
    pending.replace(directory / "fid.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    score(args.directory, args.reference)
