"""ImageNet input adapter shared with the independent SiT/REPA runner.

The transform and class-balanced manifest match the existing PFT experiment.
No Patch Forcing model, flow, trainer or uncertainty objective is imported.
"""
import hashlib
import importlib.util
import json
from pathlib import Path


def make_datasets(train_root, val_root, samples_per_class=1, seed=2025):
    from torchvision.datasets import ImageFolder
    from torchvision.transforms import (CenterCrop, Compose, InterpolationMode,
                                        Normalize, RandomHorizontalFlip, Resize, ToTensor)
    from torch.utils.data import Subset
    def transform(train):
        ops = [ToTensor(), Normalize((.5,) * 3, (.5,) * 3)]
        if train:
            ops.append(RandomHorizontalFlip(.5))
        return Compose(ops + [Resize(256, interpolation=InterpolationMode.BILINEAR,
                                     antialias=True), CenterCrop(256)])
    train = ImageFolder(train_root, transform=transform(True))
    val = ImageFolder(val_root, transform=transform(False))
    if len(train.classes) != 1000 or train.classes != val.classes:
        raise ValueError("Expected matching 1000-class ImageNet folders")
    # Reuse only the pure manifest selector, without importing patch_flow.
    helper = Path(__file__).resolve().parents[2] / "patch-forcing/patch_flow/validation_subset.py"
    spec = importlib.util.spec_from_file_location("balanced_validation", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    train.benchmark_training_manifest = module.training_dataset_manifest(train.samples, train.classes, train.root)
    indices = module.balanced_validation_indices(val.targets, samples_per_class, seed)
    manifest = dict(seed=seed, samples_per_class=samples_per_class, classes=val.classes,
                    samples=[dict(path=str(Path(val.samples[i][0]).relative_to(val_root)),
                                  label=int(val.samples[i][1])) for i in indices])
    manifest["sha256"] = hashlib.sha256(json.dumps(
        manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return train, Subset(val, indices), manifest
