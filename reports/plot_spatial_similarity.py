"""Plot mean LDS across SiT blocks for paired sampling trajectories."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


REPORTS = Path(__file__).resolve().parent
EXPERIMENTS = REPORTS.parent / "codebase" / "experiments"
ARCHIVE = EXPERIMENTS / "20261207_spatial_lds_without_repa/main/layer-model-lds.csv"
RUNS = EXPERIMENTS / "20261222_sit_lds_layers/runs"
EMA_LAYERS = RUNS / "trajectory/layer-model-lds.csv"
LAYERS = RUNS / "trajectory_online/layer-model-lds.csv"
OUTPUT = REPORTS / "overleaf/figures/spatial_similarity.pdf"

# Use the DINOv2-B checkpoints for REPA and iREPA.
MODELS = [
    ("Vanilla", "SiT without REPA", "#202124"),
    ("REPA", "dinov2-vit-b repa", "#0069D9"),
    ("iREPA", "dinov2-vit-b irepa", "#DC7900"),
    ("Direct LDS", "Direct LDS", "#B5126C"),
]


def main(layer_file, output, *, compact=False):
    layer_file = layer_file.resolve()
    online = layer_file == LAYERS.resolve()
    if online:
        meta = json.loads(layer_file.with_name("done.json").read_text())
        expected = {"Vanilla": "ema", "REPA": "ema", "iREPA": "ema", "Direct LDS": "online"}
        if (meta["weights_by_model"] != expected or meta["direct_state"] != "model"
                or meta["samples"] != 2000 or meta["steps"] != 50 or meta["last"] != 10):
            raise ValueError("Unexpected model weights or sampling protocol")
    with layer_file.open(newline="") as f:
        layers = list(csv.DictReader(f))
    blocks = np.array([int(row["block"]) for row in layers])
    np.testing.assert_array_equal(blocks, np.arange(1, 29))
    # The archived trajectory CSV has only the first three models.
    models = MODELS[:3] if layer_file == ARCHIVE.resolve() else MODELS
    missing = [key for _, key, _ in models if key not in layers[0]]
    if missing:
        raise ValueError(f"Missing LDS columns in {layer_file}: {', '.join(missing)}")
    traces = np.array([[float(row[key]) for row in layers] for _, key, _ in models])
    if not np.isfinite(traces).all():
        raise ValueError("Missing or nonfinite block measurements")
    if online or layer_file == EMA_LAYERS.resolve():
        with ARCHIVE.open(newline="") as f:
            archived = list(csv.DictReader(f))
        np.testing.assert_array_equal(blocks, [int(row["block"]) for row in archived])
        for trace, (_, key, _) in zip(traces[:3], MODELS[:3]):
            np.testing.assert_array_equal(trace, [float(row[key]) for row in archived])
    if online:
        np.testing.assert_allclose(traces[-1, 7], meta["block_8"]["Direct LDS"], atol=5.1e-9, rtol=0)
    plot_curves(blocks, models, traces, output, online=online,
                zoom_ema=layer_file == EMA_LAYERS.resolve(), compact=compact)


def plot_curves(blocks, models, traces, output, *, online, zoom_ema, compact=False):
    mpl.rcParams.update({
        "font.size": 10, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#84919B", "axes.linewidth": 0.7,
        "axes.axisbelow": True, "axes.labelpad": 5,
        "grid.color": "#DCE2E7", "grid.linewidth": 0.6,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 4, "ytick.major.pad": 4,
    })
    # Size the text for the printed width, including the layout beside Table 1.
    if compact:
        mpl.rcParams.update({"font.size": 8, "axes.labelpad": 2.5, "axes.linewidth": 0.55,
                             "xtick.major.pad": 2.5, "ytick.major.pad": 2.5})
        # The table occupies 107 PDF points. LaTeX trims the 9 points of
        # vertical padding around the tick labels and the x-axis title.
        fig = plt.figure(figsize=(5.5 * 0.49, 116 / 72))
        ax = fig.add_axes([0.145, 0.21, 0.82, 0.74])
    else:
        fig = plt.figure(figsize=(5.5, 2.7))
        ax = fig.add_axes([0.10, 0.18, 0.88, 0.78])
    ax.grid(axis="y")
    ax.axvline(8, color="#81909D", linestyle=":", linewidth=0.8 if compact else 1.1)
    scale = 0.72 if compact else 1
    for (label, _, color), trace, marker in zip(models, traces, ["s", "o", "^", "D"]):
        control = label == "Vanilla"
        ax.plot(blocks, trace, "--" if control else "-", color=color,
                label=label, lw=scale * (1.7 if control else 2.0),
                marker=marker, ms=scale * (4.7 if control else 5.3), markevery=[7],
                clip_on=False, zorder=3 if control else 2)

    upper = max(0.5, np.ceil(traces.max() * 10) / 10)
    lower = min(0.0, np.floor(traces.min() * 10) / 10)
    ax.set(xlim=(1, 28), ylim=(lower, upper + 0.01), xlabel="SiT block", ylabel="LDS",
           xticks=[1, 4, 8, 12, 16, 20, 24, 28])
    tick = 0.1 if upper <= 0.6 else (0.3 if compact else 0.2)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(tick))
    if online:
        block8 = traces[-1, 7]
        ax.annotate(f"{block8:.3f}", (8, block8), xytext=(8 * scale, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8 if compact else 10.5,
                    weight="bold", color=MODELS[-1][-1])

    # Show the small separation between Vanilla and Direct LDS in the EMA version.
    if zoom_ema:
        zoom = ax.inset_axes([0.386, 0.647, 0.227, 0.322])
        zoom.set(xticks=[6, 8, 10], yticks=[0.10, 0.12, 0.14], xlim=(5.8, 10.2))
        zoom.tick_params(labelsize=7.6, pad=2)
        for tick in zoom.get_xticklabels() + zoom.get_yticklabels():
            tick.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.5))
        for spine in zoom.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.5)
        zoom.grid(axis="y", linewidth=0.4)
        zoom.axvline(8, linestyle=":", color="#81909D", linewidth=0.8)
        for k, style, marker in [(0, "--", "s"), (3, "-", "D")]:
            zoom.plot(blocks[5:10], traces[k, 5:10], style, color=models[k][-1],
                      marker=marker, markevery=[2], ms=3.4, lw=1.3)
        region = traces[[0, 3], 5:10]
        zoom.set_ylim(min(0.095, region.min() - 0.005), max(0.15, region.max() + 0.005))

    legend = (dict(fontsize=7.7, handlelength=1.45, handletextpad=0.45,
                   labelspacing=0.26, borderpad=0.38) if compact else
              dict(fontsize=9.5, handlelength=2.0, handletextpad=0.65,
                   labelspacing=0.6, borderpad=0.8))
    ax.legend(loc="upper right", borderaxespad=0, framealpha=1,
              edgecolor="none", facecolor="white", **legend)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"CreationDate": None, "Title": "LDS across SiT-XL/2 blocks"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=Path, default=LAYERS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compact", action="store_true", help="Size the plot for the adjacent FID table")
    args = parser.parse_args()
    default = OUTPUT.with_name("spatial_similarity_compact.pdf") if args.compact else OUTPUT
    main(args.layers, args.output or default, compact=args.compact)
