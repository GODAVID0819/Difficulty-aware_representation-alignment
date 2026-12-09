"""Plot late-denoising LDS for every SiT block in the five-model comparison."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np


def main(folder):
    summary = json.loads((folder / "summary.json").read_text())
    reference = Path(summary["comparison"]["reference_shards"])
    groups = [
        ("SiT without REPA", folder / "sit-xl-2-without-repa", "No REPA"),
        ("pe-vit-g repa", reference / "sit-xl-2-pe-vit-g-repa", "REPA\nPE-Core-G"),
        ("dinov2-vit-b repa", reference / "sit-xl-2-dinov2-vit-b-repa", "REPA\nDINOv2-B"),
        ("pe-vit-g irepa", reference / "sit-xl-2-pe-vit-g-irepa", "iREPA\nPE-Core-G"),
        ("dinov2-vit-b irepa", reference / "sit-xl-2-dinov2-vit-b-irepa", "iREPA\nDINOv2-B"),
    ]
    matrix = np.empty((28, len(groups)))
    pairs = None
    for column, (key, src, _) in enumerate(groups):
        scores, keys = [], []
        for path in sorted(src.glob("*.npz")):
            with np.load(path) as shard:
                labels = np.column_stack([shard[k] for k in ("ids", "class_id", "seed")])
                values = shard["lds"]
                assert values.shape == (len(labels), 50, 28)
                np.testing.assert_allclose(shard["t"], 1 - np.arange(50)/50)
                scores.append(values[:, -10:, :].mean(axis=1, dtype=np.float64))
                keys.append(labels)
        ids = np.concatenate(keys)
        np.testing.assert_array_equal(ids[:, 0], np.arange(summary["pairs"]))
        if pairs is None:
            pairs = ids
        np.testing.assert_array_equal(ids, pairs)
        matrix[:, column] = np.concatenate(scores).mean(axis=0)
        for layer in (8, 28):
            np.testing.assert_allclose(matrix[layer-1, column], summary["absolute_late_lds"][key][f"block_{layer}"], atol=1e-8)
    assert np.isfinite(matrix).all()
    base = folder / "layer-model-lds"
    header = "block," + ",".join(key for key, _, _ in groups)
    np.savetxt(base.with_suffix(".csv"), np.column_stack([np.arange(1, 29), matrix]),
               delimiter=",", fmt=["%d"] + ["%.8f"] * 5, header=header, comments="")

    fig, ax = plt.subplots(figsize=(17, 4.9))
    fig.subplots_adjust(left=0.077, right=0.926, top=0.80, bottom=0.15)
    fig.text(0.077, 0.969, "Spatial structure across SiT layers", fontsize=20, weight="bold", va="top")
    fig.text(0.077, 0.862, "2,000 paired samples  ·  Final 10 of 50 Euler steps  ·  t = 0.20 to 0.02", fontsize=11)
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=min(0, matrix.min()), vmax=np.ceil(matrix.max()*20)/20)
    im = ax.imshow(matrix.T, origin="upper", cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(28), labels=np.arange(1, 29))
    ax.set_yticks(np.arange(len(groups)), labels=[label for _, _, label in groups])
    ax.tick_params(axis="both", length=0, pad=6)
    ax.set_xlabel("Transformer block", labelpad=7)
    for label in ax.get_yticklabels():
        label.set_fontweight("bold")
    ax.get_xticklabels()[7].set_fontweight("bold")
    for block, group in np.ndindex(matrix.shape):
        value = matrix[block, group]
        r, g, b, _ = cmap(norm(value))
        linear = np.power((np.array([r, g, b]) + .055) / 1.055, 2.4)
        ink = "black" if linear @ [0.2126, 0.7152, 0.0722] > .18 else "white"
        ax.text(block, group, f"{value:.3f}", ha="center", va="center", color=ink, fontsize=9,
                fontweight="bold" if block == 7 else "normal")
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(im, cax=fig.add_axes([0.941, 0.15, 0.009, 0.65]))
    bar.set_label("Mean LDS")
    bar.outline.set_visible(False)
    fig.savefig(base.with_suffix(".png"), dpi=180)
    fig.savefig(base.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Five-model report directory containing summary.json")
    main(parser.parse_args().folder)
