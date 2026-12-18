"""ImageNet class folders exposed by NYU Torch's read-only SquashFS overlays."""

from pathlib import Path
import hashlib
import json
import torch

from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import ImageFolder
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, RandomHorizontalFlip, Resize, ToTensor

from patch_flow.dataloader import DataModuleFromConfig
from patch_flow.validation_subset import balanced_validation_indices, training_dataset_manifest


class ImageNetFolderDataset(Dataset):
    def __init__(self, root: str, train: bool, image_size: int = 256, expected_classes: int = 1000):
        if not Path(root).is_dir():
            raise FileNotFoundError(f"ImageNet split is not mounted: {root}")
        transforms = [ToTensor(), Normalize((0.5,) * 3, (0.5,) * 3)]
        if train:
            transforms.append(RandomHorizontalFlip(p=0.5))
        transforms.extend((
            Resize(image_size, interpolation=InterpolationMode.BILINEAR, antialias=True),
            CenterCrop(image_size),
        ))
        self.images = ImageFolder(root=root, transform=Compose(transforms))
        if len(self.images.classes) != expected_classes:
            raise ValueError(
                f"Expected {expected_classes} ImageNet class folders under {root}, "
                f"found {len(self.images.classes)}"
            )

    @property
    def classes(self):
        return self.images.classes

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image, label = self.images[index]
        return {"image": image, "label": label}


class ImageNetOverlayDataModule(DataModuleFromConfig):
    def __init__(self, *args, validation_samples_per_class=None, validation_seed=2025, train_seed=2025,
                 expected_training_samples=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.expected_training_samples = expected_training_samples
        self.validation_samples_per_class = validation_samples_per_class
        self.validation_seed = validation_seed
        self.train_seed = train_seed
        self.validation_manifest = None

    def prepare_data(self):
        # ImageFolder indexes 1.28M files; do it once in setup, not twice.
        pass

    def setup(self, stage=None):
        super().setup(stage)
        train_classes = self.datasets["train"].classes
        val_classes = self.datasets["validation"].classes
        if train_classes != val_classes:
            raise ValueError("ImageNet train and validation synset folders do not match")
        training = self.datasets["train"].images
        if self.expected_training_samples is not None and len(training.samples) != self.expected_training_samples:
            raise ValueError(f"Expected {self.expected_training_samples} training images, found {len(training.samples)}")
        self.training_manifest = training_dataset_manifest(training.samples, train_classes, training.root)
        if self.validation_samples_per_class is not None:
            validation = self.datasets["validation"]
            indices = balanced_validation_indices(
                validation.images.targets, self.validation_samples_per_class, self.validation_seed
            )
            root = Path(validation.images.root)
            manifest = {
                "seed": self.validation_seed,
                "samples_per_class": self.validation_samples_per_class,
                "classes": val_classes,
                "samples": [
                    {"path": str(Path(validation.images.samples[i][0]).relative_to(root)),
                     "label": int(validation.images.samples[i][1])}
                    for i in indices
                ],
            }
            manifest["sha256"] = hashlib.sha256(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            self.validation_manifest = manifest
            self.datasets["validation"] = Subset(validation, indices)

    def _train_dataloader(self):
        return DataLoader(
            self.datasets["train"], batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, pin_memory=True,
            persistent_workers=self.num_workers > 0,
            generator=torch.Generator().manual_seed(self.train_seed),
        )

    def _val_dataloader(self):
        return DataLoader(
            self.datasets["validation"], batch_size=self.val_batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=True,
            persistent_workers=self.num_workers > 0,
            generator=torch.Generator().manual_seed(self.validation_seed),
        )
