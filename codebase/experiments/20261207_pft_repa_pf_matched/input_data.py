"""Read original ImageNet images from the verified, mounted shard collection."""
import hashlib
import itertools
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor
from webdataset import shuffle

OUT = Path(__file__).resolve().parent


def build_index():
    import os
    src = Path("/scratch") / os.environ["USER"] / "datasets/imagenet1k/squashfs"
    classes = {}
    shards = []
    labels = []
    rows = []
    other_paths = {}
    files = {}
    for path in sorted(src.glob("train-*.images.jsonl")):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                record = json.loads(line)
                label = record["label"]
                synset = record["path"].split("/")[2]
                if classes.setdefault(label, synset) != synset:
                    raise ValueError(record)
                shard, row = record["source_shard"], record["source_row"]
                if record["path"] != f"imagenet/train/{synset}/train_{shard:05}_{row:06}.JPEG":
                    other_paths[f"{shard}/{row}"] = "/" + record["path"]
                shards.append(record["source_shard"])
                rows.append(record["source_row"])
                labels.append(label)
        files[path.name] = digest.hexdigest()
    if len(labels) != 1281167 or len(classes) != 1000:
        raise RuntimeError("Incomplete ImageNet manifest")
    order = np.lexsort((rows, shards))
    group = np.asarray(shards, dtype=np.int16)[order]
    row = np.asarray(rows, dtype=np.int32)[order]
    counts = np.bincount(group)
    if not all(np.array_equal(x, np.arange(len(x))) for x in np.split(row, counts.cumsum()[:-1])):
        raise RuntimeError("Invalid within-shard ordering")
    np.savez(OUT/"train-index.partial.npz", labels=np.asarray(labels, dtype=np.int16)[order],
             counts=counts, classes=np.array([classes[i] for i in range(1000)]),
             other_paths=json.dumps(other_paths))
    (OUT/"data-manifest.json").write_text(json.dumps(files, indent=2))
    (OUT/"train-index.partial.npz").replace(OUT/"train-index.npz")
    print("Indexed", len(labels), "images in", len(counts), "source shards", flush=True)


class TrainingImages(Dataset):
    def __init__(self):
        with np.load(OUT/"train-index.npz") as index:
            self.labels = index["labels"]
            self.classes = index["classes"].tolist()
            self.ends = index["counts"].cumsum()
            self.other_paths = json.loads(index["other_paths"].item()) if "other_paths" in index else {}
        self.transform = Compose([ToTensor(), Normalize([.5]*3, [.5]*3),
                                  Resize(256, InterpolationMode.BILINEAR, antialias=True), CenterCrop(256)])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, item):
        index, flip = item
        shard = int(self.ends.searchsorted(index, side="right"))
        row = index - (int(self.ends[shard-1]) if shard else 0)
        label = int(self.labels[index])
        path = self.other_paths.get(f"{shard}/{row}")
        if path is None:
            path = Path("/imagenet/train") / self.classes[label] / f"train_{shard:05}_{row:06}.JPEG"
        with Image.open(path) as src:
            image = src.convert("RGB")
        if flip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return self.transform(image), label

    def sampler(self, step, rank, world, seed):
        # Resume at the global image offset; rebuilding the small index stream needs no JPEG reads.
        epoch, skip = divmod(step*256, len(self))
        starts = [0, *self.ends[:-1]]
        while True:
            rng = random.Random(seed + epoch)
            shards = list(range(len(starts)))
            rng.shuffle(shards)
            source = itertools.chain.from_iterable(range(starts[s], self.ends[s]) for s in shards)
            stream = shuffle(100, rng=rng)(source)
            flips = random.Random(seed + 91000 + epoch)
            for pos, index in enumerate(stream):
                flip = flips.random() < .5
                if pos >= skip and (epoch * len(self) + pos) % world == rank:
                    yield index, flip
            epoch += 1
            skip = 0


if __name__ == "__main__":
    build_index()
