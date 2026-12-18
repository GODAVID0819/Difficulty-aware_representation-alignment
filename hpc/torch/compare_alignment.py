"""Print matched Torch FID results for a completed 100k alignment array."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys


def collect(root, array_id, stage="train", uniform_array=None, reference_root=None):
    cohorts = set()
    rows = []
    for mode, experiment in (("hard", "imnet-pft-b-repa-hard"), ("random", "imnet-pft-b-repa-random"),
                             ("uniform", "imnet-pft-b-repa")):
        source_root, source_array = root, array_id
        if uniform_array is not None:
            if stage != "train":
                raise ValueError("The historical Uniform control requires a fresh, continuous training run")
            if mode == "uniform":
                source_root, source_array = reference_root or root, uniform_array
            else:
                experiment += "-weighted"
                mode += "-weighted"
        directory = source_root / f"alignment-{source_array}-{stage}-{experiment}"
        suite = json.loads((directory / "suite.json").read_text())
        settings = suite["settings"]
        run = suite["runs"].get(experiment, {})
        if suite["status"] != "passed" or run.get("status") != "passed" or run.get("exit_code") != 0:
            raise ValueError(f"{experiment} has no successful final export")
        expected = {"cluster": "torch", "steps": 100000, "validation_images": 10000,
                    "train_seed": 2025, "validation_seed": 2025, "selection_warmup": 1000,
                    "batch_size": 16, "grad_accum": 4, "val_batch_size": 32, "sample_steps": 50,
                    "validation_every": 10000, "checkpoint_every": 10000, "compare_current_ema": True}
        if any(settings.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{experiment} used different training or evaluation settings")
        if bool(run.get("resume")) != (stage == "second-half"):
            raise ValueError(f"{experiment} followed a different continuation schedule")
        inventory = json.loads((directory / experiment / "training_manifest.json").read_text())
        if inventory["samples"] != 1281167 or len(inventory["classes"]) != 1000:
            raise ValueError(f"{experiment} did not use the full ImageNet-1K training set")
        cohorts.add((inventory["inventory_sha256"], run["validation_sha256"]))
        summary = json.loads((directory / run["summary"]).read_text())
        scalars = summary["scalars"]
        def final(tag):
            step, value = scalars[tag]["points"][-1]
            if step != 100000 or not math.isfinite(value):
                raise ValueError(f"{experiment}: invalid final {tag}")
            return value
        if final("train/selection_count") != (256 if mode == "uniform" else 64):
            raise ValueError(f"{experiment} selected an unexpected number of patches")
        if final("train/alignment_effective_weight") != 0.5:
            raise ValueError(f"{experiment} used a different alignment weight")
        if mode.endswith("-weighted") and final("train/alignment_uniform_share") != 0.75:
            raise ValueError(f"{experiment} used the wrong uniform mixture")
        row = {"method": mode}
        for weights, prefix in (("ema", "val/"), ("current", "current/val/")):
            if final(prefix + "n_metric_samples") != 10000 or final(prefix + "fid_fp32") != 1:
                raise ValueError(f"{experiment}: incomplete {weights} FP32 evaluation")
            row[f"{weights}_fid_10000"] = final(prefix + "fid-10000")
        rows.append(row)
    if len(cohorts) != 1:
        raise ValueError("Training inventory or validation cohort differs between methods")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("array_id", type=int)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "results/torch")
    parser.add_argument("--stage", choices=("train", "second-half"), default="train")
    parser.add_argument("--uniform-array", type=int, help="Compare weighted runs against this existing Uniform array")
    parser.add_argument("--reference-root", type=Path, help="Results/torch directory containing the existing control")
    args = parser.parse_args()
    rows = collect(args.root, args.array_id, args.stage, args.uniform_array, args.reference_root)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
