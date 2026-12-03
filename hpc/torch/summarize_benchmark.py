"""Summarize a paired full-settings Torch smoke job from TensorBoard events."""

import argparse
import statistics
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


EXPERIMENTS = ("imnet-pft-b", "imnet-pft-b-repa")
FULL_STEPS = 400_000
FULL_CHECKPOINT_INTERVAL = 10_000
FULL_VALIDATION_INTERVAL = 10_000


def read_run(logs_root: Path, experiment: str, job_id: str, expected_steps: int):
    pattern = f"nyu-torch/{experiment}/train/*/{job_id}"
    candidates = sorted(logs_root.glob(pattern))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one TensorBoard directory for {experiment}: {candidates}")

    events = EventAccumulator(str(candidates[0]), size_guidance={"scalars": 0})
    events.Reload()
    tags = set(events.Tags()["scalars"])
    required = {
        "train/step_time",
        "train/loss",
        "val/elapsed_seconds",
        "checkpoint/elapsed_seconds",
        "train/peak_cuda_reserved_gb",
    }
    missing = sorted(required - tags)
    if missing:
        raise RuntimeError(f"Missing metrics for {experiment}: {missing}")

    steps = sorted(events.Scalars("train/step_time"), key=lambda event: event.step)
    if not steps or steps[-1].step != expected_steps:
        raise RuntimeError(f"{experiment} reached step {steps[-1].step if steps else 0}, expected {expected_steps}")
    # Use the final 80% of updates to discount first-step and compilation effects.
    warmup = max(10, expected_steps // 5)
    steady = [event for event in steps if event.step >= warmup]
    if len(steady) < 2 or steady[-1].step == steady[0].step:
        raise RuntimeError(f"Not enough steady updates for {experiment}")
    wall_seconds_per_step = (steady[-1].wall_time - steady[0].wall_time) / (
        steady[-1].step - steady[0].step
    )
    if wall_seconds_per_step <= 0:
        raise RuntimeError(f"Invalid step timestamps for {experiment}")

    losses = sorted(events.Scalars("train/loss"), key=lambda event: event.step)
    result = {
        "wall_seconds_per_step": wall_seconds_per_step,
        "median_gpu_step_seconds": statistics.median(event.value for event in steady),
        "initial_loss": statistics.mean(event.value for event in losses[: min(10, len(losses))]),
        "final_loss": statistics.mean(event.value for event in losses[-min(10, len(losses)) :]),
        "validation_seconds": events.Scalars("val/elapsed_seconds")[-1].value,
        "checkpoint_seconds": events.Scalars("checkpoint/elapsed_seconds")[-1].value,
        "peak_cuda_reserved_gb": events.Scalars("train/peak_cuda_reserved_gb")[-1].value,
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-root", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()

    results = {}
    for experiment in EXPERIMENTS:
        result = read_run(args.logs_root, experiment, args.job_id, args.steps)
        results[experiment] = result
        print(
            f"BENCHMARK_RESULT {experiment} "
            f"wall_seconds_per_step={result['wall_seconds_per_step']:.3f} "
            f"median_gpu_step_seconds={result['median_gpu_step_seconds']:.3f} "
            f"validation_seconds={result['validation_seconds']:.1f} "
            f"checkpoint_seconds={result['checkpoint_seconds']:.1f} "
            f"peak_cuda_reserved_gb={result['peak_cuda_reserved_gb']:.2f} "
            f"loss_first10={result['initial_loss']:.4f} "
            f"loss_last10={result['final_loss']:.4f}"
        )

    train_hours = FULL_STEPS * sum(run["wall_seconds_per_step"] for run in results.values()) / 3600
    validation_hours = (FULL_STEPS // FULL_VALIDATION_INTERVAL) * sum(
        run["validation_seconds"] for run in results.values()
    ) / 3600
    checkpoint_hours = (FULL_STEPS // FULL_CHECKPOINT_INTERVAL) * sum(
        run["checkpoint_seconds"] for run in results.values()
    ) / 3600
    print(
        "BENCHMARK_ESTIMATE_PAIR_GPU_HOURS "
        f"train={train_hours:.1f} validation={validation_hours:.1f} "
        f"checkpoint={checkpoint_hours:.1f} "
        f"total={train_hours + validation_hours + checkpoint_hours:.1f}"
    )
    print("Estimate excludes queue waits, repeated setup, and changes in GPU or filesystem load.")


if __name__ == "__main__":
    main()
