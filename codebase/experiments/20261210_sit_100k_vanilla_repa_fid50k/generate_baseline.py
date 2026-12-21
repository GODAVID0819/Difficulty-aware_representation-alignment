"""Use the audited released-checkpoint loader with the paired ADM FID-50K sampler."""
import argparse
import os
from pathlib import Path

from diffusion_alignment.models import SiT_models
from evaluate import load_sit
from generate_irepa_100k import generate_with_loader


def load_baseline(arm, device):
    assets = Path(os.environ["REPRO_WORK"]) / "assets"
    if arm == "repa":
        return load_sit(assets, "sit-xl-2-dinov2-vit-b-repa", device, model_registry=SiT_models)
    if arm == "vanilla":
        checkpoint = (Path(__file__).resolve().parents[1] / "20261207_spatial_lds_without_repa"
                      / "assets" / "sit-xl-2-without-repa.pt")
        return load_sit(assets, "sit-xl-2-without-repa", device,
                        baseline_checkpoint=checkpoint, model_registry=SiT_models)
    raise ValueError(f"Unknown baseline {arm}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("vanilla", "repa"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate_with_loader(args.output, lambda device: load_baseline(args.arm, device))
