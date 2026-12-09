"""Image-paired effects, interaction and spatial controls for the context experiment."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def report(out, pilot=False):
    values, scores, image_ids = [], [], []
    pattern = "check-*.npz" if pilot else "shard-*.npz"
    for path in sorted(out.glob(pattern)):
        with np.load(path) as shard:
            values.append(shard["difficulty"])
            scores.append(shard["score"])
            image_ids.extend(shard["image_id"])
    expected = np.random.default_rng(99231).choice(1000, 32, replace=False) if pilot else np.arange(1000)
    assert np.array_equal(image_ids, expected)
    values = np.concatenate(values).astype(np.float64).mean(2)
    scores = np.concatenate(scores)
    assert np.isfinite(values).all() and np.all(scores[:, 1] >= scores[:, 0])
    draws = np.random.default_rng(61001).integers(len(values), size=(5000, len(values)))

    def estimate(v):
        return dict(mean=v.mean().item(), ci95=np.quantile(v[draws].mean(1), [.025, .975]).tolist())

    summary = dict(n_images=len(values), noise_draws=2, groups=["low", "high"],
                   mean_similarity=scores.mean(axis=0).tolist(), target_t=0.5, ring_t=0.75)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), constrained_layout=True)
    for j, (metric, label) in enumerate([("velocity_mse", "Velocity MSE reduction"),
                                         ("log_variance", "Predicted log-variance reduction")]):
        baseline, near, far = values[..., j].transpose(2, 0, 1)
        reductions = {"near": baseline - near, "far": baseline - far, "near_minus_far": far - near}
        result = {"baseline": [estimate(v) for v in baseline.T]}
        for k, (name, delta) in enumerate(reductions.items()):
            endpoints = [estimate(v) for v in delta.T]
            result[name] = dict(low=endpoints[0], high=endpoints[1],
                                high_minus_low=estimate(delta[:, 1] - delta[:, 0]))
            if k < 2:
                means = np.array([v["mean"] for v in endpoints])
                intervals = np.array([v["ci95"] for v in endpoints])
                axes[j].errorbar(np.arange(2) + (k - .5) * .08, means,
                                 yerr=np.abs(intervals.T - means), fmt="o", capsize=3, label=name)
        if metric == "velocity_mse":
            # Exploratory sensitivity to the different group baseline errors.
            def relative(ids, group):
                return (baseline[:, group] - near[:, group])[ids].mean(-1) / baseline[:, group][ids].mean(-1)

            fractions = [relative(np.arange(len(values)), group) for group in range(2)]
            gap = relative(draws, 1) - relative(draws, 0)
            result["near_fraction_of_baseline"] = dict(low=fractions[0], high=fractions[1],
                high_minus_low=dict(mean=fractions[1] - fractions[0], ci95=np.quantile(gap, [.025, .975]).tolist()))
        axes[j].set(xticks=[0, 1], xticklabels=["Low similarity", "High similarity"],
                    ylabel=label, xlim=(-.35, 1.35))
        axes[j].axhline(0, color="gray", linewidth=.6)
        axes[j].legend()
        summary[metric] = result
    fig.savefig(out / "context-effects.png", dpi=180)
    tmp = out / "summary.tmp"
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(out / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu-pilot", action="store_true")
    args = parser.parse_args()
    report(args.out, args.cpu_pilot)
