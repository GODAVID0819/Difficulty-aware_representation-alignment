"""Create a class-balanced ImageNet pilot, retaining the original 1K label indices."""
import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


def stage(source, dest, split, per_class):
    counts = Counter()
    output = dest / "imagenet" / split
    files = sorted(source.glob(("validation" if split == "val" else split) + "-*.parquet"))
    if not files:
        raise FileNotFoundError(source)
    for shard in files:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                label = row["label"]
                if not 0 <= label < 1000:
                    raise ValueError(label)
                if counts[label] >= per_class:
                    continue
                directory = output / f"{label:04d}"
                directory.mkdir(parents=True, exist_ok=True)
                # Keep bytes intact so each method can apply its own crop and VAE.
                raw = row["image"]["bytes"]
                with Image.open(BytesIO(raw)) as im:
                    im.verify()
                (directory / f"{counts[label]:03d}.JPEG").write_bytes(raw)
                counts[label] += 1
        if sum(counts.values()) == 1000 * per_class:
            print(split, sum(counts.values()), len(counts), flush=True)
            return
    raise RuntimeError(f"Incomplete {split}: {sum(counts.values())} images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    stage(args.source, args.dest, "train", 2)
    stage(args.source, args.dest, "val", 1)
