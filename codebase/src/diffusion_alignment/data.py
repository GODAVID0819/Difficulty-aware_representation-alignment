"""ImageNet splits in the torchvision class-folder layout."""

from pathlib import Path

from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, RandomHorizontalFlip, Resize, ToTensor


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
