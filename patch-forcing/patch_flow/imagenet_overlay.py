"""ImageNet class folders exposed by NYU Torch's read-only SquashFS overlays."""

from pathlib import Path

from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, RandomHorizontalFlip, Resize, ToTensor

from patch_flow.dataloader import DataModuleFromConfig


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
    def prepare_data(self):
        # ImageFolder indexes 1.28M files; do it once in setup, not twice.
        pass

    def setup(self, stage=None):
        super().setup(stage)
        train_classes = self.datasets["train"].classes
        val_classes = self.datasets["validation"].classes
        if train_classes != val_classes:
            raise ValueError("ImageNet train and validation synset folders do not match")

    def _train_dataloader(self):
        return DataLoader(
            self.datasets["train"], batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def _val_dataloader(self):
        return DataLoader(
            self.datasets["validation"], batch_size=self.val_batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )
