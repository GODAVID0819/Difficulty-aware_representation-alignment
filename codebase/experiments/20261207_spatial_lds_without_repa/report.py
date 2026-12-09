"""Validate pairs, plot layer-by-time differences, and bootstrap paired endpoints."""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("phase", choices=["main", "pilot"])
parser.add_argument("--aligned-results", type=Path, help="Include the local no-REPA shards and read the four aligned arms from this directory")
args = parser.parse_args()
phase = args.phase
out = Path(os.environ["SPATIAL_OUT"])
folder = out / phase
count = {"pilot": 128, "main": 2000}[phase]
data, fixed, summary = {}, {}, {}
pairs = None
reference = args.aligned_results or out
aligned = [(teacher, method) for teacher in ("dinov2-vit-b", "pe-vit-g") for method in ("repa", "irepa")]
groups = [(group, reference, "sit-xl-2-" + "-".join(group)) for group in aligned]
baseline = ("SiT", "without REPA")
if args.aligned_results:
    groups.append((baseline, out, "sit-xl-2-without-repa"))
for group, source, name in groups:
    rows, controls, keys = [], [], []
    for path in sorted((source / phase / name).glob("*.npz")):
        with np.load(path) as shard:
            np.testing.assert_allclose(shard["t"], 1 - np.arange(50)/50)
            np.testing.assert_allclose(shard["fixed_t"], [0.9, 0.5, 0.1])
            rows.append(shard["lds"])
            controls.append(shard["fixed_lds"])
            keys.append(np.stack([shard["ids"], shard["class_id"], shard["seed"]], axis=1))
    sample_keys = np.concatenate(keys)
    assert sample_keys.shape == (count, 3)
    assert np.array_equal(sample_keys[:, 0], np.arange(count))
    if pairs is None:
        pairs = sample_keys
    assert np.array_equal(sample_keys, pairs)
    data[group] = np.concatenate(rows)
    fixed[group] = np.concatenate(controls)
    assert data[group].shape == (count, 50, 28)
    assert fixed[group].shape == (count, 3, 2)
if phase == "main":
    assert np.all(np.bincount(pairs[:, 1], minlength=1000) == 2)
labels = pairs[:, 1]
classes = np.unique(labels)
rng = np.random.default_rng(1956)
resamples = rng.integers(len(classes), size=(2000, len(classes)))


def estimate(x):
    per_class = np.array([x[labels == k].mean() for k in classes])
    boot = per_class[resamples].mean(1)
    return {"mean": float(x.mean()), "paired_sd": float(x.std(ddof=1)),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist()}


def gaps(model_data):
    repa, irepa = [model_data["dinov2-vit-b", m] - model_data["pe-vit-g", m] for m in ("repa", "irepa")]
    return repa, irepa, repa - irepa


titles = ["DINO minus PE | REPA", "DINO minus PE | iREPA", "REPA gap minus iREPA gap"]
fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True, sharey=True)
maps = []
for title, delta, ctrl in zip(titles, gaps(data), gaps(fixed)):
    late = delta[:, -10:, -1].mean(1)
    early = delta[:, :10, -1].mean(1)
    summary[title] = {"last_block_late": estimate(late), "last_block_late_minus_early": estimate(late - early),
                      "fixed_input": {f"t={t},block={layer}": estimate(ctrl[:, i, j])
                                      for i, t in enumerate((0.9, 0.5, 0.1)) for j, layer in enumerate((8, 28))}}
    maps.append(delta.mean(0).T)
limit = max(np.max(np.abs(maps)), 1e-8)
for ax, title, values in zip(axes, titles, maps):
    im = ax.imshow(values, origin="lower", aspect="auto", extent=(-0.01, 0.99, 0.5, 28.5),
                   cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set(title=title, xlabel="Denoising progress (1 − t)")
    ax.axhline(8, color="black", lw=0.6, ls=":")
axes[0].set_ylabel("Transformer block")
fig.colorbar(im, ax=axes, label="Paired LDS difference")
fig.savefig(folder / "heatmaps.png", dpi=180)
if baseline in data:
    summary["absolute_late_lds"] = {
        " ".join(group): {f"block_{layer}": float(values[:, -10:, layer - 1].mean(dtype=np.float64))
                          for layer in (8, 28)}
        for group, values in data.items()
    }
    summary["comparison"] = {"baseline": "SiT-XL/2, 100K EMA, alignment coefficient 0.0",
                             "reference_shards": str(reference / phase), "checkpoint_audit": "../checkpoint-audit.json",
                             "delta": "aligned minus without REPA", "late_steps": "last 10 of 50 Euler calls",
                             "ci": "percentile bootstrap, 2000 resamples of class means",
                             "training_precision": {"without_repa": "fp16", "aligned": "bf16"}}
    summary["aligned_minus_without_repa"] = {}
    for group in aligned:
        delta = data[group] - data[baseline]
        ctrl = fixed[group] - fixed[baseline]
        endpoints = {}
        for layer in (8, 28):
            late = delta[:, -10:, layer-1].mean(1)
            endpoints[f"block_{layer}_late"] = estimate(late)
            endpoints[f"block_{layer}_late_minus_early"] = estimate(late - delta[:, :10, layer-1].mean(1))
        endpoints["fixed_input"] = {f"t={t},block={layer}": estimate(ctrl[:, i, j])
                                    for i, t in enumerate((0.9, 0.5, 0.1)) for j, layer in enumerate((8, 28))}
        summary["aligned_minus_without_repa"][" ".join(group)] = endpoints
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True, sharey=True)
for ax, layer in zip(axes, (8, 28)):
    for (teacher, method), values in data.items():
        style = {"color": "0.3", "ls": "--", "lw": 2} if (teacher, method) == baseline else {}
        ax.plot(np.arange(50)/50, values[:, :, layer-1].mean(0), label=f"{teacher} {method}", **style)
    ax.set(title=f"Block {layer}", xlabel="Denoising progress (1 − t)", ylabel="Mean LDS")
low = min(ax.dataLim.ymin for ax in axes)
high = max(ax.dataLim.ymax for ax in axes)
axes[0].set_ylim(min(0, np.floor(low * 10) / 10), np.ceil(high * 10) / 10)
axes[1].tick_params(labelleft=True)
axes[1].legend(fontsize=8)
fig.savefig(folder / "absolute-lds.png", dpi=180)
summary["pairs"] = count
summary["teacher_raw_and_normalized"] = {}
for teacher in ("dinov2-vit-b", "pe-vit-g"):
    with np.load(reference / f"teacher-{teacher}.npz") as scores:
        summary["teacher_raw_and_normalized"][teacher] = scores["raw_and_normalized"].mean(0).tolist()
tmp = folder / "summary.tmp"
tmp.write_text(json.dumps(summary, indent=2) + "\n")
tmp.replace(folder / "summary.json")
print(phase, summary[titles[-1]]["last_block_late"], flush=True)
