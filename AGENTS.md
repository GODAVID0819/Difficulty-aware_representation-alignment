# Code organization

Keep shared model and training implementations in `codebase/src/diffusion_alignment/`.
Put experimental losses, weighting policies, settings and launchers in the corresponding
dated experiment directory. Experiments may import the backbone. Keep the backbone
independent of experiments and legacy checkouts. Promote a method and its tests
when it is selected for the shared backbone.

# Experiment storage

Save every new experiment under `codebase/experiments/YYYYMMDD_short_name/`
relative to the project root. Use the experiment start date in New York time
and a descriptive name, for example `20261001_spatial_lds`. Point the worker
and monitor at the same directory for logs, job IDs, checkpoints, and results.
When resuming an experiment, reuse its original dated directory.

# Slurm experiment submissions

Whenever submitting an experiment, submit its monitor job at the same time and
record both Slurm job IDs. The monitor must detect interruptions and resume the
experiment from its most recent valid checkpoint or completed sampling shard.
Check the experiment's Slurm state before resubmitting so only one attempt runs
at a time. Stop monitoring once the experiment completes.

When requesting GPUs, check the Slurm account associations with `sshare` and
use an eligible priority account when it can shorten the wait. Candidate
accounts include `torch_pr_41_cilvr`, `torch_pr_41_courant`, and
`torch_pr_41_tandon_priority`.

L40S, A100, H200, and B200 GPUs are all acceptable for experiments.
Consider eligible partitions across these GPU types when choosing where to
submit or resume a run.

# Experiment parameter choices

Before setting or changing experiment parameters, show the reference value, the available options, and their effects on comparability, memory or runtime. Wait for the user to select an option before applying a new choice or submitting it. This includes global and per-GPU batch size, gradient accumulation, GPU count, loader workers and prefetch, memory-saving settings, optimizer and schedule, and evaluation settings. Identify which settings come from the reference run and which are proposed for the experiment. Reuse values the user already confirmed for the same run. If the confirmed setup fails, present alternatives before changing those values.

## iREPA batch size

For future SiT jobs following the iREPA recipe, use the user-confirmed iREPA batch settings.
For generation and FID sampling, use 256 images per GPU per forward pass
(`--per-proc-batch-size 256`). For training, use a global batch of 256 images per
optimizer update across all GPUs and gradient accumulation steps (`--batch-size 256`).
Apply these settings to new jobs unless the user specifies a different batch size.

## Generation and FID sampling

For future diffusion generation and FID evaluations, use the checkpoint's
exponential moving average (EMA) model weights and the SDE Euler–Maruyama
sampler with 250 steps (`--mode=sde --num-steps=250`).

# Independent FID jobs

For future training, submit heavy FID evaluation as an independent Slurm job. Training writes an atomic milestone checkpoint, schedules evaluation against that immutable checkpoint, and continues training without waiting for GPU sampling, feature extraction or FID scoring. Give evaluation its own restart monitor and reuse completed sampling shards. Use the GPU counts confirmed for the particular experiment.
