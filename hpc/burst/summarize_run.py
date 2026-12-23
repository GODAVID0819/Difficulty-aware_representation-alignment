"""Export completed TensorBoard runs into portable metrics, curves and samples."""

import argparse
import base64
import csv
import html
import json
import math
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def summarize(log_dir: Path, output_dir: Path, expected_steps: int):
    events = EventAccumulator(str(log_dir), size_guidance={"scalars": 0, "images": 0})
    events.Reload()
    required = {"train/step_time", "train/flow_loss", "train/sigma_loss",
                "train/peak_cuda_allocated_gb", "train/peak_cuda_reserved_gb",
                "val/elapsed_seconds", "val/difficulty_pearson_t25",
                "val/difficulty_pearson_t50", "val/difficulty_pearson_t75"}
    missing = required - set(events.Tags()["scalars"])
    if missing:
        raise RuntimeError(f"Missing final metrics: {sorted(missing)}")
    steps = sorted(events.Scalars("train/step_time"), key=lambda item: item.step)
    if not steps or steps[-1].step != expected_steps:
        raise RuntimeError(f"Run has not reached {expected_steps} updates: {log_dir}")
    for tag in required - {"train/step_time", "train/flow_loss", "train/sigma_loss"}:
        if events.Scalars(tag)[-1].step != expected_steps:
            raise RuntimeError(f"Final metric {tag} is not at update {expected_steps}")
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {"log_dir": str(log_dir), "optimizer_updates": steps[-1].step, "scalars": {}, "images": {}}
    # step_time measures the final microbatch under gradient accumulation.
    # Event timestamps include every microbatch in an optimizer update.
    steady = [item for item in steps if item.step >= max(2, expected_steps // 5)]
    if len(steady) >= 2:
        result["wall_seconds_per_update"] = (steady[-1].wall_time - steady[0].wall_time) / (
            steady[-1].step - steady[0].step
        )
    rows = {}
    for tag in events.Tags()["scalars"]:
        values = sorted(events.Scalars(tag), key=lambda item: item.step)
        if any(not math.isfinite(item.value) for item in values):
            raise RuntimeError(f"Non-finite metric: {tag}")
        result["scalars"][tag] = {
            "first": values[0].value, "last": values[-1].value,
            "first10_mean": sum(item.value for item in values[:10]) / len(values[:10]),
            "last10_mean": sum(item.value for item in values[-10:]) / len(values[-10:]),
            "points": [[item.step, item.value] for item in values],
        }
        for item in values:
            rows.setdefault(item.step, {"step": item.step})[tag] = item.value
    with (output_dir / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["step"] + sorted(result["scalars"]))
        writer.writeheader()
        writer.writerows(rows[step] for step in sorted(rows))
    image_tags = ["val/real/samples", "val/fake/samples"]
    image_tags.extend(tag for tag in ("current/val/real/samples", "current/val/fake/samples")
                      if tag in events.Tags()["images"])
    for tag in image_tags:
        if tag not in events.Tags()["images"]:
            raise RuntimeError(f"Missing sample grid: {tag}")
        latest = events.Images(tag)[-1]
        if latest.step != expected_steps:
            raise RuntimeError(f"Sample grid {tag} is not from the final validation")
        name = tag.replace("/", "_") + ".png"
        (output_dir / name).write_bytes(latest.encoded_image_string)
        result["images"][tag] = name
    for tag in ("train/selection_mask", "train/selection_difficulty", "train/selection_patch_error"):
        if tag in events.Tags()["images"]:
            latest = events.Images(tag)[-1]
            name = tag.replace("/", "_") + ".png"
            (output_dir / name).write_bytes(latest.encoded_image_string)
            result["images"][tag] = name
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, tag in zip(axes, ("train/flow_loss", "train/sigma_loss", "train/repa_loss")):
        values = result["scalars"].get(tag, {}).get("points", [])
        if values:
            ax.plot(*zip(*values), linewidth=1)
        else:
            ax.text(.5, .5, "Not applicable", ha="center", transform=ax.transAxes)
        ax.set(title=tag, xlabel="Optimizer update")
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output_dir / "loss_curves.png", dpi=150)
    plt.close(fig)
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def write_report(output_dir: Path, suite):
    def embed(path):
        return "<img src=\"data:image/png;base64," + base64.b64encode(path.read_bytes()).decode() + "\">"
    settings = suite["settings"]
    title = "Paired ImageNet baseline and uniform REPA"
    description = "This short run checks the pipeline and measures cost. Warmup, EMA and the small sample count limit interpretation. Use small-sample FID for debugging only. Compare flow losses since total losses contain different terms."
    if settings.get("cluster") == "torch":
        title = "ImageNet representation alignment on Torch"
        description = (f"The plan uses {settings['steps']} updates and {settings['validation_images']} fixed validation images "
                       f"with {settings['sample_steps']} sampling steps per image. The following methods ran in this job.")
    sections = [f"<!doctype html><meta charset=\"utf-8\"><title>{title}</title>",
                "<style>body{font:16px system-ui;max-width:1200px;margin:40px auto;padding:0 20px}img{max-width:100%}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ccc}pre{white-space:pre-wrap}</style>",
                f"<h1>{title}</h1>", f"<p>{description}</p>",
                "<p>Loss is recorded on the last microbatch of each update. Wall time comes from event timestamps and includes validation and checkpoint writes.</p>",
                "<p>val/ uses EMA when enabled. current/val/ uses current weights at the final step. Both use the same validation images and sampling noise.</p>",
                "<p>Run status is " + html.escape(suite["status"]) + "</p>",
                "<pre>" + html.escape(json.dumps(suite["settings"], indent=2)) + "</pre>"]
    if suite.get("error"):
        sections.append("<pre>" + html.escape(suite["error"]) + "</pre>")
    for name, run in suite["runs"].items():
        sections.append("<h2>" + html.escape(name) + "</h2>")
        if run["status"] != "passed":
            sections.append("<pre>" + html.escape(run.get("error", "Training failed; inspect run.log")) + "</pre>")
            continue
        summary = json.loads((output_dir / name / "summary.json").read_text())
        sections.append("<table><tr><th>Metric</th><th>First 10 mean</th><th>Last 10 mean</th><th>Last</th></tr>")
        for tag, value in summary["scalars"].items():
            if tag in {"train/flow_loss", "train/sigma_loss", "train/repa_loss", "train/peak_cuda_reserved_gb", "train/peak_cuda_allocated_gb", "val/elapsed_seconds", "val/loss", "checkpoint/elapsed_seconds"} or tag.startswith(("train/selection_", "train/selected_", "train/unselected_", "val/difficulty_", "val/fid-", "current/val/")):
                sections.append("<tr><td>" + html.escape(tag) + "</td>" + "".join(f"<td>{value[key]:.5g}</td>" for key in ("first10_mean", "last10_mean", "last")) + "</tr>")
        sections.append("</table><p>Wall seconds per optimizer update (including intervening evaluation/checkpoints): " + str(summary.get("wall_seconds_per_update", "n/a")) + "</p>")
        sections.append(embed(output_dir / name / "loss_curves.png"))
        for tag, file_name in summary["images"].items():
            sections.extend(["<h3>" + html.escape(tag) + "</h3>", embed(output_dir / name / file_name)])
    sections.append("<p>The results directory contains the configuration, validation manifest, CSVs, TensorBoard logs and source snapshot. Checkpoints are archived separately. This report works offline.</p>")
    (output_dir / "report.html").write_text("\n".join(sections), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--expected-steps", type=int, required=True)
    args = parser.parse_args()
    summarize(args.log_dir, args.output_dir, args.expected_steps)
