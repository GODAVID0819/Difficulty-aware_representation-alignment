"""Read-only preflight for the Torch baseline/REPA training environment."""

import argparse
import importlib
import os
import sys
from pathlib import Path


REQUIRED_MODULES = (
    "torch",
    "torchvision",
    "lightning",
    "accelerate",
    "timm",
    "hydra",
    "omegaconf",
    "webdataset",
    "transformers",
    "jutils",
    "diffusers",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-only", action="store_true", help="Check installed packages on a login node")
    mode.add_argument("--require-gpu", action="store_true", help="Check the compute-node run inputs")
    parser.add_argument("--data-source", choices=("synthetic", "imagenet"), default="imagenet")
    args = parser.parse_args()

    problems = []
    print(f"Python: {sys.version.split()[0]}")
    if sys.version_info[:2] != (3, 12):
        problems.append("Python 3.12 is required by the upstream repository")
    for module in REQUIRED_MODULES:
        try:
            importlib.import_module(module)
            print(f"import {module}: OK")
        except Exception as exc:
            problems.append(f"import {module}: {type(exc).__name__}: {exc}")

    if args.require_gpu:
        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_available():
                print(f"CUDA: {torch.version.cuda}; GPU: {torch.cuda.get_device_name(0)}")
            else:
                problems.append("PyTorch cannot see a CUDA GPU")
        if args.data_source == "imagenet":
            roots = {
                "train": Path(os.environ.get("IMAGENET_TRAIN_DIR", "/imagenet/train")),
                "val": Path(os.environ.get("IMAGENET_VAL_DIR", "/imagenet/val")),
            }
            classes = {}
            for split, root in roots.items():
                if not root.is_dir():
                    problems.append(f"ImageNet {split} split is not mounted: {root}")
                    continue
                classes[split] = sorted(path.name for path in root.iterdir() if path.is_dir())
                print(f"ImageNet {split}: {len(classes[split])} classes at {root}")
                if len(classes[split]) != 1000:
                    problems.append(f"Expected 1000 ImageNet {split} class folders")
            if len(classes) == 2 and classes["train"] != classes["val"]:
                problems.append("ImageNet train and val synset folders do not match")
        if os.environ.get("VAE_SOURCE", "hf") == "ckpt":
            checkpoint = os.environ.get("SD_AE_CKPT")
            if not checkpoint or not Path(checkpoint).is_file():
                problems.append("SD_AE_CKPT must point to an existing file for VAE_SOURCE=ckpt")

    if problems:
        for problem in problems:
            print(f"ERROR: {problem}", file=sys.stderr)
        return 1
    print("Preflight passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
