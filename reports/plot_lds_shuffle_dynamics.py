"""Plot the logged block-8 LDS at s=0.5 for online SiT during double-centered training."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


REPORTS = Path(__file__).resolve().parent
RUN = (REPORTS.parent / "codebase/experiments/20261208_double_centered_lds"
       / "runs/20261208_native256")
ARMS = ("0", "0.01", "0.05", "0.2")


def read_validation(arm):
    records = json.loads((RUN / arm / "metrics.json").read_text())
    points = []
    for record in records:
        if "validation" not in record:
            continue
        val = record["validation"]["0.5"]
        raw, shuffled = val["lds"], val["shuffled_lds"]
        points.append((record["step"], raw, shuffled, 100 * (raw - shuffled) / raw))
    if [row[0] for row in points] != [0, 1, 10, *range(100, 10001, 100)]:
        raise ValueError(f"Incomplete validation history for weight {arm}")
    return points


def main():
    runs = {arm: read_validation(arm) for arm in ARMS}
    if len({data[0] for data in runs.values()}) != 1:
        raise ValueError("Initial validation differs across runs")
    output = REPORTS / "lds_shuffle_dynamics"
    with output.with_suffix(".csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["lambda", "fine_tuning_step", "lds", "shuffled_lds", "drop_percent"])
        for arm, points in runs.items():
            writer.writerows((arm, *pt) for pt in points)

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.edgecolor": "#93a2ac",
                         "axes.linewidth": 0.75, "axes.axisbelow": True,
                         "xtick.major.size": 0, "ytick.major.size": 0,
                         "legend.frameon": False, "legend.fontsize": 8.5})
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.3, 2.95))
    fig.subplots_adjust(left=0.075, right=0.977, bottom=0.19, top=0.94, wspace=0.245)
    for ax in (left, right):
        ax.grid(axis="y", color="#dce2e7", lw=0.65)
        ax.set(xlim=(0, 10000), xlabel="Fine-tuning steps")
        ax.set_xticks(range(0, 10001, 2000), ["0", "2k", "4k", "6k", "8k", "10k"])
    steps, raw, shuffled, _ = zip(*runs["0.01"])
    left.set(ylim=(0, 1.2), ylabel=r"Block-8 LDS ($\lambda=0.01$)", yticks=[0, .3, .6, .9, 1.2])
    left.plot(steps, raw, lw=2.1, color="#B5126C", label="Original")
    left.plot(steps, shuffled, color="#0069D9", lw=1.5, ls=(0, (4, 2)), label="After shuffle")
    left.legend(loc="center right", bbox_to_anchor=(.99, .46))
    right.set(ylim=(0, 87), ylabel="LDS drop after shuffle (%)", yticks=[0, 20, 40, 60, 80])
    for arm, color, style in zip(ARMS, ["#23272b", "#B5126C", "#0069D9", "#DC7900"],
                                 ["--", "-", "-.", (0, (1.5, 1))]):
        steps, _, _, drop = zip(*runs[arm])
        label = "0.20" if arm == "0.2" else arm
        right.plot(steps, drop, color=color, lw=1.7 if arm == "0.01" else 1.4,
                   label=rf"$\lambda={label}$", ls=style)
    right.legend(loc="upper right", bbox_to_anchor=(1, .91), ncol=2, columnspacing=1.4)
    for ext in (".pdf", ".png"):
        fig.savefig(output.with_suffix(ext), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
