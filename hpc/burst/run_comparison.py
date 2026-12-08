"""Run matched ImageNet experiments inside a single-GPU Slurm allocation."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time

from summarize_run import summarize, write_report


DEFAULT_EXPERIMENTS = ("imnet-pft-b", "imnet-pft-b-repa")
EXPERIMENTS = DEFAULT_EXPERIMENTS + tuple(f"imnet-pft-b-repa-{mode}" for mode in ("hard", "easy", "random"))
EXPERIMENTS += ("imnet-pft-b-repa-hard-unscaled",)
EXPERIMENTS += ("imnet-pft-b-repa-hard-weighted", "imnet-pft-b-repa-random-weighted")


def uses_selector(experiment):
    return experiment in EXPERIMENTS[2:]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def snapshot_source(project, output, include_original_repa=True):
    ignored = {".git", "logs", "results", "__pycache__", "assets", "docs"}
    if not include_original_repa:
        ignored.add("repa-original")
    git = shutil.which("git")
    result = subprocess.run([git, "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                            cwd=project, capture_output=True) if git else None
    if result and result.returncode == 0:
        paths = [Path(name) for name in os.fsdecode(result.stdout).split("\0") if name]
    else:
        paths = []
        for folder, directories, files in os.walk(project):
            directories[:] = [name for name in directories if name not in ignored]
            paths.extend(Path(folder, name).relative_to(project) for name in files)
    # A nested, ignored upstream clone is not returned by the parent's ls-files.
    upstream_manifest = project / "hpc/burst/repa_upstream.json"
    if include_original_repa and upstream_manifest.is_file():
        upstream = json.loads(upstream_manifest.read_text())
        for name, digest in upstream["files"].items():
            relative = Path("repa-original") / name
            path = project / relative
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Pinned upstream source missing or changed: {relative}")
            paths.append(relative)
    with tarfile.open(output / "source.tar.gz", "w:gz") as archive:
        for relative in sorted(set(paths)):
            if ignored.intersection(relative.parts):
                continue
            path = project / relative
            if path.is_file() and not path.is_symlink() and (
                path.suffix in {".py", ".sh", ".sbatch", ".yaml", ".yml", ".txt", ".md", ".toml", ".json"}
                or path.name in {".gitignore", ".gitattributes", "LICENSE"}
            ):
                archive.add(path, arcname=str(relative))
    metadata = {"git_revision": None, "git_status": None,
                "source_sha256": hashlib.sha256((output / "source.tar.gz").read_bytes()).hexdigest()}
    if result and result.returncode == 0:
        metadata["git_revision"] = subprocess.run([git, "rev-parse", "HEAD"], cwd=project, capture_output=True,
                                                  text=True).stdout.strip() or None
        metadata["git_status"] = subprocess.run([git, "status", "--short"], cwd=project, capture_output=True,
                                                text=True).stdout
    return metadata


def collect_run(log_dir, destination, steps, experiment, compare_current_ema=False):
    for file_name in ("config.yaml", "validation_subset.json"):
        shutil.copy2(log_dir / file_name, destination / file_name)
    if (log_dir / "training_manifest.json").is_file():
        shutil.copy2(log_dir / "training_manifest.json", destination / "training_manifest.json")
    manifest = json.loads((destination / "validation_subset.json").read_text())
    payload = {key: value for key, value in manifest.items() if key != "sha256"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    counts = Counter(item["label"] for item in manifest["samples"])
    if digest != manifest["sha256"] or len(manifest["classes"]) != 1000 or set(counts) != set(range(1000)):
        raise RuntimeError("Validation manifest is invalid or does not cover all 1000 classes")
    if any(count != manifest["samples_per_class"] for count in counts.values()):
        raise RuntimeError("Validation subset size does not match the per-class budget")
    summary = summarize(log_dir, destination, steps)
    if "-repa" in experiment and "train/repa_loss" not in summary["scalars"]:
        raise RuntimeError("REPA alignment loss was not logged")
    if summary["scalars"].get("val/n_metric_samples", {}).get("last") != len(manifest["samples"]):
        raise RuntimeError("Validation did not evaluate the complete fixed subset")
    if compare_current_ema:
        required_current = {"current/val/n_metric_samples", "current/val/loss",
                            "current/val/difficulty_pearson_t25", "current/val/difficulty_pearson_t50",
                            "current/val/difficulty_pearson_t75", f"current/val/fid-{len(manifest['samples'])}"}
        for tag in required_current:
            points = summary["scalars"].get(tag, {}).get("points", [])
            if not points or points[-1][0] != steps:
                raise RuntimeError(f"Missing final current-weight metric: {tag}")
        if summary["scalars"]["current/val/n_metric_samples"]["last"] != len(manifest["samples"]):
            raise RuntimeError("Current-weight validation subset is incomplete")
        if not all(tag in summary["images"] for tag in ("current/val/real/samples", "current/val/fake/samples")):
            raise RuntimeError("Current-weight sample grids are missing")
    for prefix in (["val/", "current/val/"] if compare_current_ema else ["val/"]):
        if summary["scalars"].get(prefix + "fid_fp32", {}).get("last") != 1:
            raise RuntimeError("FP32 FID verification missing")
    if uses_selector(experiment):
        if experiment.endswith("-weighted") and summary["scalars"].get("train/alignment_uniform_share", {}).get("last") != 0.75:
            raise RuntimeError("Weighted run did not use a 75% uniform loss share")
        if summary["scalars"].get("train/selection_count", {}).get("last") != 64:
            raise RuntimeError("Selector did not use exactly 64 of 256 patches")
        if summary["scalars"].get("train/selection_active", {}).get("last") != 1:
            raise RuntimeError("Selector never became active")
        if "train/selection_mask" not in summary["images"]:
            raise RuntimeError("Selection mask visualization missing")
        expected = float(experiment.endswith("-unscaled"))
        if expected and summary["scalars"].get("train/alignment_full_grid_normalization", {}).get("last") != expected:
            raise RuntimeError("Unscaled control did not use full-grid normalization")
        if expected and summary["scalars"].get("train/alignment_effective_weight", {}).get("last") != 0.125:
            raise RuntimeError("Unscaled control has an unexpected REPA weight")
    checkpoint = log_dir / "checkpoints" / f"step{steps:06d}.ckpt"
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise RuntimeError("Final checkpoint is missing or empty")
    inventory = [{"source_path": str(p), "bytes": p.stat().st_size}
                 for p in sorted((log_dir / "checkpoints").glob("step*.ckpt"))]
    write_json(destination / "checkpoint_inventory.json", inventory)
    weights_dir = destination / "checkpoints"
    weights_dir.mkdir()
    exported_checkpoint = weights_dir / checkpoint.name
    try:
        os.link(checkpoint, exported_checkpoint)
    except OSError:
        shutil.copy2(checkpoint, exported_checkpoint)
    shutil.copytree(log_dir, destination / "tensorboard", ignore=shutil.ignore_patterns("checkpoints"), dirs_exist_ok=True)
    return {"validation_sha256": digest, "checkpoint": str(exported_checkpoint.relative_to(destination.parent)),
            "summary": str((destination / "summary.json").relative_to(destination.parent))}


def package_results(output):
    # Keep large weights separate; report/metrics can be downloaded immediately.
    files = sorted(p for p in output.rglob("*") if p.is_file())
    with tarfile.open(output / "results.tar.gz", "w:gz") as archive:
        for path in files:
            if "checkpoints" not in path.relative_to(output).parts:
                archive.add(path, arcname=str(path.relative_to(output)))
    with tarfile.open(output / "checkpoints.tar", "w") as archive:
        for path in files:
            if "checkpoints" in path.relative_to(output).parts:
                archive.add(path, arcname=str(path.relative_to(output)))


def prepare_resume(source, destination, experiment, args, suite_id, job_id):
    from omegaconf import OmegaConf
    source = source.resolve()
    if source.name != experiment:
        raise ValueError("Source directory does not match the requested experiment")
    suite = json.loads((source.parent / "suite.json").read_text())
    previous = suite["runs"][experiment]
    step = int(suite["settings"]["steps"])
    if suite["status"] != "passed" or previous["status"] != "passed" or previous["exit_code"] != 0:
        raise ValueError("Resume requires a successfully exported source run")
    if step >= args.steps:
        raise ValueError("Resume target must exceed the original optimizer step")
    for key in ("batch_size", "grad_accum", "val_batch_size", "workers", "samples_per_class", "sample_steps", "selection_warmup"):
        if suite["settings"][key] != getattr(args, key):
            raise ValueError(f"Resume changes controlled setting: {key}")
    checkpoint = source.parent / previous["checkpoint"]
    if not checkpoint.is_file():
        raise ValueError("Source checkpoint missing")
    import torch
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["global_step"] != step or len(saved["optimizer_states"]) != 1 or len(saved["lr_schedulers"]) != 1:
        raise ValueError("Incomplete checkpoint continuation state")
    if not any(name.startswith("ema_model.") for name in saved["state_dict"]):
        raise ValueError("EMA checkpoint state missing")
    selection_calls = None
    if "-repa" in experiment:
        selection_calls = int(saved["state_dict"]["selection_calls"])
        # Accelerate may flush a partial accumulation at the end of an epoch.
        # Audit the restored microbatch counter against the actual saved value.
        if not step <= selection_calls <= args.grad_accum * step:
            raise ValueError("Unexpected source selector counter")
    del saved
    cfg = OmegaConf.load(source / "config.yaml")
    if cfg.train_params.max_steps != step or cfg.load_weights is not None:
        raise ValueError("Exported config does not match the source checkpoint")
    cfg.name = f"nyu-{getattr(args, 'cluster', 'burst')}/{experiment}/{suite_id}"
    cfg.slurm_id = job_id
    cfg.resume_checkpoint = str(checkpoint)
    cfg.load_strict = True
    cfg.train_params.max_steps = args.steps
    cfg.train_params.val_check_interval = args.validation_every or args.steps
    cfg.checkpoint_params.every_n_train_steps = args.checkpoint_every or args.steps
    cfg.train_params.compare_current_ema = args.compare_current_ema
    cfg.resume_audit_path = str(destination / "resume_loaded.json")
    config_dir = destination / "resume_config"
    config_dir.mkdir()
    OmegaConf.save(cfg, config_dir / "resumed.yaml")
    metadata = {"source_run": str(source), "checkpoint": str(checkpoint), "source_step": step,
                "source_selection_calls": selection_calls,
                "target_step": args.steps, "additional_updates": args.steps - step,
                "validation_sha256": previous["validation_sha256"],
                "restart_policy": "model/EMA/Adam/scheduler/selection counter continue; restore saved main-process RNG if available; data order restarts"}
    write_json(destination / "resume.json", metadata)
    return config_dir, metadata


def run_comparison(args):
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise RuntimeError("Run inside a Slurm GPU allocation")
    if getattr(args, "resume_run", None) and len(args.experiments) != 1:
        raise ValueError("Resume requires exactly one experiment")
    if args.selection_warmup < 0 or len(set(args.experiments)) != len(args.experiments):
        raise ValueError("Warmup must be nonnegative and experiments unique")
    if any(uses_selector(exp) for exp in args.experiments) and args.selection_warmup >= args.steps:
        raise ValueError("Selector warmup must finish before the final update")
    if args.batch_size < 1 or args.grad_accum < 1 or args.batch_size * args.grad_accum != 64:
        raise ValueError("Use an effective batch size of 64, e.g. 16x4 or 8x8")
    if min(args.steps, args.val_batch_size, args.samples_per_class, args.sample_steps) < 1 or args.workers < 0:
        raise ValueError("Steps, batches and sample counts must be positive; workers must be nonnegative")
    validation_every = args.steps if args.validation_every is None else args.validation_every
    checkpoint_every = args.steps if args.checkpoint_every is None else args.checkpoint_every
    if min(validation_every, checkpoint_every) < 1 or args.steps % validation_every or args.steps % checkpoint_every:
        raise ValueError("Validation/checkpoint intervals must be positive divisors of the final step")
    suite_id = args.run_id or f"job{job_id}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", suite_id):
        raise ValueError("run_id may contain only letters, digits, underscores and hyphens")
    project = args.project_root.resolve()
    output = project / "results" / args.cluster / suite_id
    output.mkdir(parents=True, exist_ok=False)
    suite = {"status": "running", "job_id": job_id, "settings": vars(args).copy(), "runs": {}}
    suite["settings"]["project_root"] = str(project)
    if getattr(args, "resume_run", None):
        suite["settings"]["resume_run"] = str(args.resume_run)
    suite["settings"].update({"effective_batch_size": 64, "validation_images": 1000 * args.samples_per_class,
                              "precision": "bf16-mixed", "compile": False, "validation_seed": 2025,
                              "train_seed": 2025, "run_id": suite_id})
    suite["settings"].update(validation_every=validation_every, checkpoint_every=checkpoint_every,
                              fid_precision="float32", generator_precision="bf16-mixed")
    write_json(output / "suite.json", suite)
    try:
        suite["source"] = snapshot_source(project, output, include_original_repa=args.cluster == "burst")
        with (output / "environment.txt").open("w") as stream:
            stream.write(sys.version + "\n")
            stream.flush()
            subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, stderr=subprocess.STDOUT, check=True)
        with (output / "preflight.log").open("w") as stream:
            subprocess.run([sys.executable, str(project / "hpc/torch/check_setup.py"), "--require-gpu",
                            "--data-source", "imagenet"], stdout=stream, stderr=subprocess.STDOUT, check=True)
        for experiment in args.experiments:
            destination = output / experiment
            destination.mkdir()
            run = {"status": "running"}
            suite["runs"][experiment] = run
            write_json(output / "suite.json", suite)
            command = [sys.executable, "-u", "train.py", f"experiment={experiment}",
                       "data=imagenet256_overlay", "autoencoder=sd_ae_hf",
                       f"name=nyu-{args.cluster}/{experiment}/{suite_id}", f"slurm_id={job_id}",
                       "model.params.compile=false", "train_params.precision=bf16-mixed",
                       f"data.params.batch_size={args.batch_size}", f"data.params.val_batch_size={args.val_batch_size}",
                       f"data.params.num_workers={args.workers}", "+data.params.train_seed=2025",
                       "+data.params.validation_seed=2025",
                       f"+data.params.validation_samples_per_class={args.samples_per_class}",
                       f"train_params.accumulate_grad_batches={args.grad_accum}", f"train_params.max_steps={args.steps}",
                       f"train_params.val_check_interval={validation_every}",
                       f"train_params.limit_val_batches={math.ceil(1000 * args.samples_per_class / args.val_batch_size)}",
                       f"trainer.params.sample_kwargs.num_steps={args.sample_steps}",
                       f"checkpoint_params.every_n_train_steps={checkpoint_every}"]
            if args.cluster == "torch":
                command.append("+data.params.expected_training_samples=1281167")
            if "-repa" in experiment:
                command.append(f"trainer.params.selection_warmup_steps={args.selection_warmup}")
            if getattr(args, "visualization_samples", None):
                command.append(f"+trainer.params.validation_visualization_samples={args.visualization_samples}")
            if args.compare_current_ema:
                command.append("+train_params.compare_current_ema=true")
            resume = None
            if getattr(args, "resume_run", None):
                config_dir, resume = prepare_resume(args.resume_run, destination, experiment, args, suite_id, job_id)
                command = [sys.executable, "-u", "train.py", "--config-path", str(config_dir),
                           "--config-name", "resumed", "hydra.run.dir=.", "hydra.output_subdir=null"]
            write_json(destination / "command.json", command)
            print(f"{args.cluster.upper()}_RUN_BEGIN {experiment} output={destination}", flush=True)
            start = time.monotonic()
            try:
                with (destination / "run.log").open("w") as stream:
                    completed = subprocess.run(command, cwd=project / "patch-forcing", stdout=stream, stderr=subprocess.STDOUT)
                run["exit_code"] = completed.returncode
                candidates = list((project / f"patch-forcing/logs/nyu-{args.cluster}/{experiment}/{suite_id}").glob(f"*/{job_id}"))
                # Retain diagnostic events even when training or export fails.
                if len(candidates) == 1:
                    shutil.copytree(candidates[0], destination / "tensorboard", ignore=shutil.ignore_patterns("checkpoints"))
                    for name in ("config.yaml", "validation_subset.json"):
                        if (candidates[0] / name).is_file():
                            shutil.copy2(candidates[0] / name, destination / name)
                if completed.returncode:
                    raise RuntimeError(f"Training exited with code {completed.returncode}; inspect run.log")
                if len(candidates) != 1:
                    raise RuntimeError(f"Expected one TensorBoard run, found {candidates}")
                run.update(collect_run(candidates[0], destination, args.steps, experiment, args.compare_current_ema))
                if resume:
                    loaded = json.loads((destination / "resume_loaded.json").read_text())
                    if loaded["global_step"] != resume["source_step"] or loaded["ema_tensors_verified"] < 1:
                        raise RuntimeError("Actual loaded checkpoint audit failed")
                    if run["validation_sha256"] != resume["validation_sha256"]:
                        raise RuntimeError("Resumed validation cohort changed")
                    if "-repa" in experiment and loaded["selection_calls"] != resume["source_selection_calls"]:
                        raise RuntimeError("Selector counter was not restored from source training")
                    run["resume"] = loaded
                run["status"] = "passed"
            except Exception as error:
                run.update(status="failed", error=str(error))
            run["elapsed_seconds"] = time.monotonic() - start
            print(f"{args.cluster.upper()}_RUN_{run['status'].upper()} {experiment}", flush=True)
            write_json(output / "suite.json", suite)
        hashes = {run.get("validation_sha256") for run in suite["runs"].values()}
        all_passed = len(suite["runs"]) == len(args.experiments) and all(
            run["status"] == "passed" for run in suite["runs"].values()
        )
        suite["status"] = "passed" if all_passed and len(hashes) == 1 else "failed"
        if all_passed and len(hashes) != 1:
            suite["error"] = "The paired validation subsets do not match"
    except Exception as error:
        suite.update(status="failed", error=str(error))
    write_json(output / "suite.json", suite)
    write_report(output, suite)
    package_results(output)
    print(f"{args.cluster.upper()}_COMPARISON_{suite['status'].upper()} {output}", flush=True)
    return 0 if suite["status"] == "passed" else 1


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster", choices=("burst", "torch"), default="burst")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(DEFAULT_EXPERIMENTS))
    parser.add_argument("--selection-warmup", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--val-batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--samples-per-class", type=int, default=1)
    parser.add_argument("--sample-steps", type=int, default=50)
    parser.add_argument("--run-id")
    parser.add_argument("--resume-run", type=Path, help="Completed source experiment directory; restores model, EMA, optimizer and scheduler")
    parser.add_argument("--validation-every", type=int)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--compare-current-ema", action="store_true", help="Also evaluate current weights at the final update")
    parser.add_argument("--visualization-samples", type=int, help="Accumulate this many fixed validation images for each sample grid")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_comparison(parse_args()))
