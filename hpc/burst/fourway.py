"""Plan/run four fresh matched-budget experiments, never submit jobs implicitly."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

METHODS = (
    ("patch-forcing", "imnet-pft-b"),
    ("original-repa", None),
    ("hard", "imnet-pft-b-repa-hard"),
    ("hard-unscaled", "imnet-pft-b-repa-hard-unscaled"),
)


def plan(project, run_id, steps=100000, interval=10000, samples_per_class=10, stage="main",
         control_steps=50000, control_samples_per_class=1):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid run id")
    if min(steps, interval, samples_per_class, control_steps, control_samples_per_class) < 1 or steps % interval or control_steps % interval:
        raise ValueError("Positive budgets and an interval dividing total updates required")
    if stage not in {"main", "smoke"}:
        raise ValueError("Unknown stage")
    if stage == "main" and steps <= 1000:
        raise ValueError("Main training must exceed selector warmup")
    runs = []
    for index, (method, experiment) in enumerate(METHODS):
        budget = (2 if experiment is None else 1002) if stage == "smoke" else (control_steps if index == 3 else steps)
        samples = 1 if stage == "smoke" else (control_samples_per_class if index == 3 else samples_per_class)
        every = budget if stage == "smoke" else interval
        identifier = f"{run_id}-{stage}-{index}"
        output = project / "results/burst" / identifier
        if experiment:
            command = ["bash", str(project / "hpc/burst/run_comparison.sh"),
                       "--project-root", str(project), "--experiments", experiment,
                       "--steps", str(budget), "--validation-every", str(every),
                       "--checkpoint-every", str(every), "--samples-per-class", str(samples),
                       "--sample-steps", "50", "--visualization-samples", "64",
                       "--compare-current-ema", "--run-id", identifier]
        else:
            command = ["bash", str(project / "hpc/burst/run_repa_original.sh"),
                       "--output", str(output), "--steps", str(budget),
                       "--validation-every", str(every), "--checkpoint-every", str(every),
                       "--samples-per-class", str(samples)]
        runs.append(dict(index=index, method=method, experiment=experiment,
                         optimizer_updates=budget, validation_images=1000*samples,
                         output=str(output), command=command))
    return dict(protocol="fourway-v2", stage=stage, fresh_initialization=True,
                effective_batch_size=64, seed=2025, validation_images=1000 * samples_per_class,
                generator_precision="bf16-mixed", fid_precision="float32", cfg_scale=1.,
                sampling_steps=50, upstream_model="SiT-B/2", upstream_encoder_depth=8,
                pft_repa_alignment_block=4, warmup_updates=1000,
                normalization={"hard": "selected", "hard-unscaled": "all"}, runs=runs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--interval", type=int, default=10000)
    parser.add_argument("--samples-per-class", type=int, default=10)
    parser.add_argument("--control-steps", type=int, default=50000)
    parser.add_argument("--control-samples-per-class", type=int, default=1)
    parser.add_argument("--stage", choices=["main", "smoke"], default="main")
    parser.add_argument("--index", type=int, choices=range(4))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "main" and args.steps <= 1000:
        parser.error("Main training must exceed selector warmup")
    prepared = plan(args.project_root.resolve(), args.run_id, args.steps,
                    args.interval, args.samples_per_class, args.stage,
                    args.control_steps, args.control_samples_per_class)
    print(json.dumps(prepared, indent=2), flush=True)
    if not args.execute:
        return 0
    if args.index is None:
        parser.error("Execution requires exactly one --index")
    run = prepared["runs"][args.index]
    # All output directories use exclusive creation in their actual runner.
    print("FOURWAY_COMMAND " + shlex.join(run["command"]), flush=True)
    return subprocess.run(run["command"], cwd=args.project_root).returncode


if __name__ == "__main__":
    raise SystemExit(main())
