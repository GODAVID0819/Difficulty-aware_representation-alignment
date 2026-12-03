"""Small deterministic RGB dataset for pipeline smoke tests only."""

import torch
from torch.utils.data import Dataset


class SyntheticImageDataset(Dataset):
    def __init__(self, num_samples: int = 32, image_size: int = 256, num_classes: int = 1000, seed: int = 0):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        self.seed = seed

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(self.seed + index)
        image = torch.rand((3, self.image_size, self.image_size), generator=generator) * 2 - 1
        return {"image": image, "label": index % self.num_classes}
