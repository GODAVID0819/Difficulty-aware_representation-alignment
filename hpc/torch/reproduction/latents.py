"""Build iREPA posterior moments in the same ImageFolder order as its trainer."""
import os
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from models.autoencoder import VAE_F8D4
from utils import center_crop_arr


def crop(image):
    return torch.from_numpy(center_crop_arr(np.asarray(image.convert("RGB")), 256).copy()).permute(2, 0, 1)


if __name__ == "__main__":
    work = Path(os.environ["REPRO_WORK"])
    data = work / "data"
    model = VAE_F8D4().cuda().eval()
    model.load_state_dict(torch.load(work / "assets/sdvae-ft-mse-f8d4.pt", map_location="cpu"))
    with torch.inference_mode():
        for split in ["train", "val"]:
            dataset = ImageFolder(data / "imagenet" / split, transform=crop)
            assert len(dataset.classes) == 1000
            moments = []
            for images, _ in DataLoader(dataset, batch_size=12, num_workers=4):
                posterior = model.encode(images.cuda().float() / 127.5 - 1)
                moments.append(torch.cat((posterior.mean, posterior.std), 1).cpu())
            stacked = torch.cat(moments)
            torch.save(stacked, data / f"{split}-moments.pt")
            if split == "train":
                Dataset.from_dict({"data": list(stacked.numpy())}).save_to_disk(
                    str(data / "imagenet-latents-sdvae-ft-mse-f8d4"))
