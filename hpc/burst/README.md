# NYU Burst course training

Set `export SBATCH_ACCOUNT=your_slurm_account` in your login shell before submission if your cluster requires an allocation. Slurm also accepts `sbatch --account=your_slurm_account` for individual jobs.

Current reproduction protocol: [FOURWAY.md](FOURWAY.md). Completed results are
summarized in the [project README](../../README.md). Dated job states below are
historical observations, not a live queue report. Full local status records under
`results/` are excluded from Git.

For future jobs, use Burst only: verify H200 partition access and a real GPU smoke
before preferring H200; otherwise use the verified A100 configuration below.
Existing A100 jobs keep their current configuration. No Torch platform or jump host.

## Required access route (user confirmed)

Use [the Burst portal](https://ood.burst.hpc.nyu.edu/) with NYU VPN when off
campus, then **Interactive Apps → Jupyter Notebook**. Do not use Torch,
including as an SSH jump host, for this project workflow.

| Portal parameter | Value |
| --- | --- |
| Slurm Account | `$SBATCH_ACCOUNT` |
| Slurm Partition | `c12m85-a100-1` |
| Number of GPUs | `1` |
| Number of hours | Set for the experiment; see its Slurm script |

Jupyter is the portal's resource-allocation entry point. Run the experiment's
shell scripts in the allocated terminal, without executing notebook cells.
If the portal terminal is unavailable, report that access problem; do not
silently switch to Torch or treat allocation success as a completed training run.

## Five-method 20,000-update screen

Submitted on 2026-12-05 at 15:09 America/New_York as **array 58714**, tasks
`58714_0` through `58714_4`, from
`/scratch/$USER/cv-repa-ablation-58704`. Portal submission session 58704
completed and released its GPU. Five training tasks were verified **Queued**;
GPU smoke, FP32 re-evaluation and training results are pending at submission.
Uploaded source SHA-256:
`c85c38a74742f66a76ea8ff8711b405f2f9a556a1a66253d03331718f25489eb`.
Local submission record: `results/burst-ablation-submission.json`.
All 28 local tests passed before upload. No notebook cells were executed.

`ablation.sbatch` submits five independent one-A100 array tasks through Burst:
baseline, full uniform REPA, hard 25%, easy 25%, and random 25%. Every method
starts fresh with seed 2025, effective batch 64, 20,000 optimizer updates and
the same class-balanced 1000-image validation cohort. Checkpoints and EMA
validation run every 5000 updates; final validation includes current and EMA.
Inception/FID inference is explicitly FP32 while generator inference stays BF16.
The exporter requires a successful FP32 metric flag for both weight sets.

The three selectors use full uniform alignment for the first 1000 updates,
then select exactly 64 of the 256 tokens per image. Hard/easy rank detached,
patch-averaged predicted log variance; random uses an independent, checkpointed
random sequence. The loss is averaged over selected tokens per image, preserving
the REPA weight of 0.5 rather than scaling it down by the selection fraction.
Flow and uncertainty losses still use all pixels. No teacher-compute savings
are claimed: the frozen DINOv2 teacher still processes the full image.

Each task first runs a two-update real-GPU smoke with selection warmup disabled
to exercise the active selector. A failure prevents its 20k run. Baseline and
uniform tasks also re-evaluate the existing job-57800 5000-update checkpoints
with FP32 FID before starting their new training runs; outputs are separate
under `results/fp32/<array-id>-<experiment>/` and preserve the original results.

Submit from an uploaded scratch checkout using the course Burst shell:

```bash
bash hpc/burst/submit_ablation.sh
```

The array requests up to five concurrent tasks, each one A100, 12 CPUs and a
six-hour ceiling. Actual concurrency depends on account quota and available
nodes. Slurm logs are `hpc/logs/ablation_<array-id>_<index>.out/.err`. Results
use `results/burst/screen-<array-id>-<index>-20000/`. No notebook cells are used.

Each exiting task refreshes `results/burst/screen-<array-id>/comparison.json`
and `report.html` under a file lock. The comparison stays pending until all
five finish, records failed tasks, and only passes if all methods passed and
their validation hashes match. Selected-token counts, difficulty and error
statistics, plus mask/difficulty/error PNGs, are exported for selector auditing.
This is a single-seed screening experiment, not a convergence claim.

## Next four-way experiment

Original REPA now has its own pinned `repa-original/` checkout and independent
SiT training adapter. The new hard-unscaled configuration divides selected loss
by all256 tokens. Three fresh100k/FID-10000 runs and one50k/FID-1000 control, with GPU acceptance/reporting, are prepared;
Array60097 was submitted (2026-12-06 11:36 EST). Dated submission records do not describe live GPU acceptance status. See [FOURWAY.md](FOURWAY.md) for the exact
method boundaries, budget, tests and submission commands.

## Completed 50k check (2026-12-06 01:30 EST)

All five methods passed the original 20000-update screen. The bounded continuation
of baseline, uniform, hard and random to **50000 total updates** has now also
passed, including complete current/EMA FP32 FID-1000 evaluation and checkpoint
exports. Array **59186** finished; no jobs from that experiment remained at that check.

| Method | 20k current FID | 50k current FID | 50k EMA FID |
| --- | ---: | ---: | ---: |
| Baseline | 190.0985 | 157.3638 | 165.9186 |
| Uniform REPA | 184.6712 | 156.2313 | 157.3286 |
| Hard 25% | 182.6015 | 152.0721 | 156.3160 |
| Random 25% | 185.2839 | 156.0777 | 156.8878 |

Hard leads current FID by 2.66% versus uniform and 2.57% versus random; EMA
advantages are only 0.64% and 0.36%. These are single-seed, 1000-image screening
results, not evidence of statistical significance or convergence. Samples still
show distorted shapes. Easy remains evaluated at 20k only.

All four continuations first passed a real GPU 20000-to-20002 acceptance.
Model/EMA/Adam/scheduler/selector counters were restored; global RNG and data
order restarted from seed 2025, so trajectories are not bitwise uninterrupted.
Source files and the validation manifest match across all four methods.
One A100 took approximately 7.09-8.19 hours per method across both training and
evaluation stages, excluding queue and resume acceptance. Selective alignment
still computes the full-image teacher and has no demonstrated runtime saving.

Full local reports, sample grids, CSV, provenance and curves are in
`results/burst-extension-50000/final/`; original per-method exports are in
`results/burst-extension-50000/completed/`. Large checkpoints remain on Burst.
Recommended next validation is a fixed 10000-image evaluation, followed by at
least three training seeds if the advantage persists. The bounded 50k experiment
is complete; the later four-way experiment is recorded separately above.

## Real-ImageNet paired comparison (new entry point)

For the prepared `results/burst-source/source.tar.gz` source package, extract it
into a separate scratch checkout so earlier runs remain intact:

```bash
mkdir -p /scratch/$USER/cv-repa-comparison
tar -xzf /scratch/$USER/source.tar.gz -C /scratch/$USER/cv-repa-comparison
cd /scratch/$USER/cv-repa-comparison
```

The package contains source files at its root (no extra directory level).
Upload it to scratch through the Burst file manager first. Its companion
`source-manifest.json` records the base Git revision, working-tree state and
archive checksum. No model weights or research results are included in this
source package.

The comparison runner is tested with real ImageFolder fixtures and TensorBoard
events, and the complete 100-update GPU comparison passed in job 57217 below.
When preparing another run, transfer the updated source, including the modified
`patch_flow/imagenet_overlay.py`, `patch_flow/validation_subset.py` and `train.py`,
as well as `hpc/burst/`; copying only the runner is insufficient.

Use your existing environment at `/scratch/$USER/envs/cv-repa`. From the
updated checkout in a working Burst JupyterLab terminal:

```bash
cd /scratch/$USER/cv-repa-burst-55101/project
bash hpc/burst/run_comparison.sh
```

This runs `imnet-pft-b` and `imnet-pft-b-repa` sequentially with 100 optimizer
updates each, per-GPU batch 16, gradient accumulation 4 (effective batch 64),
BF16, no model compilation, validation batch 8 and 50 sampling steps.
The fixed validation subset selects one image from **each of the 1000 classes**
with seed 2025. All 1000 images are evaluated (125 validation batches). The
relative file list and SHA-256 are exported and must match between both runs.
Training data order also uses a separate seed, independent of model initialization.

If batch 16 does not fit, start a fresh paired run with both experiments at 8x8:

```bash
bash hpc/burst/run_comparison.sh --batch-size 8 --grad-accum 8
```

For a normal Slurm batch submission from a Burst shell, rather than consuming
an interactive allocation, use:

```bash
mkdir -p hpc/logs
sbatch hpc/burst/comparison.sbatch
```

Set `SBATCH_ACCOUNT` before submission. The batch file requests `c12m85-a100-1`, one GPU and
up to two hours. Do not submit it on Torch. The two-hour limit is a ceiling;
validation over all classes and checkpoint I/O are included in the job.

Results are saved under `results/burst/job<id>-<UTC timestamp>/`:

| Output | Contents |
| --- | --- |
| `report.html` | Offline report with embedded loss curves, real/generated grids and metrics |
| `suite.json` | Overall/per-run status, settings, source provenance and elapsed time |
| `environment.txt`, `preflight.log` | Package versions and GPU/data checks |
| `source.tar.gz` | Exact code/config snapshot, including uncommitted source changes |
| `<experiment>/run.log`, `command.json`, `config.yaml` | Actual command, resolved config and complete training output |
| `<experiment>/validation_subset.json` | Fixed validation file list, seed and checksum |
| `<experiment>/metrics.csv`, `summary.json`, `loss_curves.png` | Raw scalar series and summaries; flow, uncertainty and REPA losses remain separate |
| `<experiment>/val_real_samples.png`, `val_fake_samples.png` | Last logged sample grids |
| `<experiment>/tensorboard/` | Original events and configuration |
| `<experiment>/checkpoints/step000100.ckpt` | Final training checkpoint |
| `results.tar.gz` | Report, logs, events, source, configs and images, excluding large checkpoints |
| `checkpoints.tar` | Final checkpoint for each completed run, packaged separately |

Download `results.tar.gz` and `checkpoints.tar` through Burst's file manager
to inspect locally. Extract the lightweight package and open `report.html`;
TensorBoard and a network connection are not needed to read that report.
Weights use hard links on the same filesystem where possible, avoiding a
second stored copy before archiving. Failed runs retain their logs and export
a failed status; incomplete validation, missing checkpoints, non-finite metrics,
or different validation lists cannot produce a passed suite.

The exported wall time per optimizer update is calculated from event timestamps,
not the final microbatch timer, which would undercount gradient accumulation.
The first 20% of updates are omitted from that sustained timing estimate.
Training loss series retain the upstream logger's last-microbatch values per
update; they are not averages over all four accumulation microbatches.
This is a short functional comparison: learning-rate warmup is still 1000 steps
and EMA changes slowly. Small-sample FID and early sample grids do not establish
generation quality or validate difficulty-guided alignment.

After this comparison succeeds and its cost is reviewed, the same runner accepts
`--steps 10000` for a longer matched pilot. Each invocation gets a separate result
directory; existing results are never overwritten.

## Longer matched pilot and current/EMA evaluation

From a fresh checkout in the Burst allocation, run:

```bash
bash hpc/burst/run_comparison.sh --steps 5000 --validation-every 1000 --checkpoint-every 1000 --compare-current-ema
```

Request three hours for the paired pilot on one A100. Both experiments start
from seed 2025; this starts a fresh matched pair and preserves job 57217.
EMA validation and checkpoints run every 1000 updates. At the final update,
current weights receive a second complete 1000-image validation with the same
random inputs. `val/` tags refer to EMA; `current/val/` tags refer to current
weights. The result exporter requires both final evaluations and sample grids
when the comparison flag is enabled. Validation restores the training RNG and
the EMA reference even when a pass raises an exception. Intermediate checkpoints
remain in the training log directory; the result archive exports final weights.
The longer pilot passed as job 57800 below; job 57217 is the earlier 100-update run.

## Observed 5000-update pilot: job 57800

Both matched experiments completed on **b-19-25, A100-SXM4-40GB**, using the
course Burst account/partition above. The paired suite passed, both processes
exited 0, and the portal showed **Completed**. The final results were archived
on 2026-12-05 at approximately 00:31 America/New_York. The run used effective
batch 64, BF16, 50 sampling steps and the same class-balanced 1000-image subset
as job 57217. Each method started fresh and trained for 5000 optimizer updates.

| Final metric | Baseline current | Uniform REPA current | Baseline EMA | Uniform REPA EMA |
| --- | ---: | ---: | ---: | ---: |
| Validation flow loss | 0.876641 | 0.874784 | 1.571737 | 1.576417 |
| FID-1000, lower is better | 215 | 218 | 400 | 398 |
| Difficulty/error Pearson, t=.25 | 0.27619 | 0.28099 | 0.07051 | 0.07883 |
| Difficulty/error Pearson, t=.50 | 0.47677 | 0.47225 | 0.07244 | 0.08443 |
| Difficulty/error Pearson, t=.75 | 0.42941 | 0.41749 | 0.09572 | 0.10092 |

Last-10 training flow losses were 0.790291 and 0.791114; REPA's last-10 negative
cosine alignment loss was -0.413401. Total per-method elapsed times, including
validation/checkpoint/export, were 3200.5 s and 3582.2 s. These timings are not
isolated training throughput measurements. Current-weight images have coarse
color/spatial structure but remain blurry and lack clear object identity.

Difficulty scores are mean within-image, patchwise Pearson correlations.
The validation loop cycles t=.25/.50/.75 across batches, so each timestep uses
approximately 328–336 images from the fixed 1000-image cohort, rather than all
1000 images at every timestep. Both methods and weight sets use the same split.

The pilot demonstrates learning and a useful difficulty/error association, but
does **not** establish a generation-quality gain from uniform REPA. It is one
seed with only 1000 validation images. The installed FID implementation casts
its result to the Inception feature dtype; mixed-precision inference can make
these scores coarse. Confirm small differences with FP32 metric inference and
additional seeds before drawing research conclusions.

EMA decay is 0.9999 per optimizer update, leaving approximately 61% initialization
weight after 5000 updates. Current and EMA must therefore remain separate in
short pilots; the poor EMA score alone is not evidence that training failed.

Downloaded, inspectable artifacts:

- Local: `results/burst/pilot-57800-5000/report.html`, original TensorBoard events,
  complete `run.log`, configs, validation manifests, metrics and current/EMA PNGs.
- Remote: `/scratch/$USER/cv-repa-pilot-57800/results/burst/pilot-57800-5000/`.
  The 5.50 GB `checkpoints.tar` remains on Burst; the 42.94 MB lightweight archive
  was downloaded. Intermediate checkpoints remain in the training log directory.
- Submission provenance: `results/burst-submission-57800.json`.
- Uploaded source SHA-256: `a54cc7ef3f679fc34ff8d5d16d0130dc0fc4030a4f622d19182cf106c7338948`.
- Downloaded results SHA-256: `b055f9e4e4276dd10133d3f831dceccf26bfae889b4011a9a1b5a6fe7abf66b8`.

The first dual-weight smoke in job 57778 exposed image-logger dispatch rejecting
`PrefixedWriter`; job 57800 includes that fix and passed both smoke runs before
the longer pilot. All 21 local tests passed. Job 57328 ended before experiment
launch and is not counted as a training result.

Next experiment order:

1. Keep current-weight evaluation and make FID inference explicitly FP32; evaluate
   existing checkpoints before spending another full training budget. If EMA is
   used for short runs, test an explicit warm-start/decay schedule separately.
2. Add hard/easy/random patch selection with an equal fixed token budget, e.g.
   25%, retaining full uniform REPA as a control. Rank detached uncertainty
   predictions within each image; use identical warmup and seeds. Log masks,
   selected-token counts and selected/unselected denoising errors to verify the
   selection mechanism. Selecting alignment tokens alone does not imply teacher
   inference savings.
3. First screen all three selectors at the same 5000-update budget, then repeat
   promising comparisons across seeds and a larger held-out sample. Difficulty
   correlation supports testing this hypothesis, not a claim that hard selection
   already improves generation.

## Observed ImageNet result: job 57217

On 2026-12-04, the user-authorized Burst portal allocation ran on **b-19-16**,
an **A100-SXM4-40GB**. Both experiments passed with 100 optimizer updates,
effective batch 64, BF16, 50 sampling steps and the same 1000-image class-balanced
validation subset. Both exported nonempty final checkpoints. The suite and
launcher returned success, and the portal subsequently showed **Completed**.

| Observed metric | Baseline | Uniform REPA |
| --- | ---: | ---: |
| Train flow loss, first 10 logged values | 1.730862 | 1.730861 |
| Train flow loss, last 10 logged values | 1.664604 | 1.665663 |
| Validation flow loss | 1.699839 | 1.699839 |
| FID-1000 (debug metric) | 382 | 382 |
| Peak allocated CUDA memory (GiB) | 5.716 | 6.315 |
| Difficulty/error Pearson at t=.25 | -0.10077 | -0.10076 |
| Difficulty/error Pearson at t=.50 | -0.07862 | -0.07597 |
| Difficulty/error Pearson at t=.75 | -0.12144 | -0.11855 |

REPA's negative cosine loss changed from first-10 mean **0.001596** to last-10
mean **-0.188544**. Alignment is learning, while the denoising losses are nearly
identical. Sample grids remain noise-like textures. The 100-update run remains
inside the 1000-step learning-rate warmup and uses slowly changing EMA weights
(decay .9999) for sampling and difficulty evaluation. The weak negative
correlations do not yet validate uncertainty as a hard-patch selector.

The next research step is a longer matched baseline/REPA pilot beyond warmup,
with evaluation of both current and EMA weights, followed by checking held-out
difficulty/error correlation before interpreting hard/easy/random patch selection.
The single short run's timing is also affected by cold imports and warm caches;
do not interpret its baseline/REPA speed difference as a performance result.

Remote project: `/scratch/$USER/cv-repa-comparison-57217`.
Results: `results/burst/burst-57217-100/` within that project. The 12.86 MB
`results.tar.gz` was downloaded and extracted locally under the same relative
results path; it contains the offline `report.html`, CSVs, PNGs, raw logs,
TensorBoard events, configurations, validation manifests and source snapshot.
The separate 5.50 GB `checkpoints.tar` remains on Burst.

Validation manifest SHA-256:
`56d9864e49516085067efe77fb4fa48a0f5a8e93a0c1b325417e24d7cd6dca61`.
Source package uploaded to scratch SHA-256:
`8c8353409d6cb12ba64a9d92a2a6cdffb49b78e6af50adc6f87f6cd384850481`.
The runner's repacked source snapshot SHA-256 is
`92177fe1aa6ab2b17f38d899332fa973847d41aa12d150edfa8c41c72b127efc`;
the extracted archive has no Git metadata, so `git_revision` is null.

Execution used this portal allocation only. Terminal WebSockets were unavailable,
so a new `clean.sh` in this session's own output directory synchronously invoked
the runner after normal HTTP shutdown of the Jupyter service. The hook checked
job ID 57217 and the uploaded source checksum and created a fresh scratch
checkout. No account-wide shell or Jupyter configuration was modified, and no
Torch host was used. The launch log is
`/scratch/$USER/comparison-57217-launch.log`, ending with
`BURST_COMPARISON_PASSED` and `BURST_COMPARISON_EXIT=0` at 21:21:15 UTC.

For portal downloads, select a file's row checkbox and use the top **Download**
button. The per-file dropdown's Download link failed in this session.

## Environment and earlier smoke checks

Use the Burst portal's **Interactive Apps → Jupyter Notebook** with account
`$SBATCH_ACCOUNT`, partition `c12m85-a100-1`, one GPU and two hours for the comparison.
Clear any leftover `--time=00:05:00` optional Slurm override. This is separate
from the Torch H200 workflow. Wait for a running session and open its JupyterLab
terminal. `CONFIGURING` does not establish that a GPU or Python environment works.

Keep the checkout under `/scratch/$USER`. The lightweight source archive
`cv-repa-burst-source.tar.gz` includes the current commit and new Burst scripts,
without upstream website media. The synthetic smoke checks and the later
real-ImageNet comparison were actually run on Burst as recorded here.

In the allocated JupyterLab terminal:

```bash
id
nvidia-smi
command -v python3.12
cd /scratch/$USER/Difficulty-aware_representation-alignment
bash hpc/burst/setup_env.sh
bash hpc/burst/run_pair.sh
```

Set `PYTHON312` to an existing Python 3.12 executable if it is not on PATH.
Setup creates an isolated venv under your scratch directory and installs the
repository requirements. Network access is needed for dependencies and public
VAE, DINOv2 and FID weights. CUDA-driver compatibility must be checked on the
actual node. No Torch CUDA keeper or another user's environment is used.
The first installation can spend several minutes writing CUDA libraries and
Python packages to shared storage; `--no-compile` avoids extra bytecode writes.

The paired run uses the original PFT-B and uniform REPA configurations with
batch size 2, BF16, no compilation, two optimizer updates and three validation
batches. Synthetic validation has six images so all three difficulty timesteps
are exercised. Logs go to `hpc/logs/burst_<job>_*.log` and TensorBoard events to
`patch-forcing/logs/nyu-burst/`. Synthetic FID and samples are functional checks,
not research results.

On job 55101, an A100-SXM4-40GB was visible on node b-19-33. The current commit
`04b51ce` was cloned to `/scratch/$USER/cv-repa-burst-55101/project`.
Read-only ImageNet overlays under `/share/apps/datasets/imagenet` mounted
successfully using `/share/apps/images/ubuntu-22.04.sif`, exposing 1000 class
folders in each split. This verifies data access, not model training.

Job 55384 subsequently passed the GPU dependency preflight with Python 3.12.16,
PyTorch CUDA 12.8 and an A100-SXM4-40GB. All 10 repository unit tests passed.
Both two-update synthetic runs completed training, three validation batches
and sampling, ending in `BURST_SMOKE_SUITE_OK`. Peak allocated/reserved memory
was 3.50/4.40 GiB for the baseline and 3.99/4.85 GiB for uniform REPA. The remote
log is `/scratch/$USER/cv-repa-burst-55101/synthetic-smoke-55384.log`.
These results establish functional GPU execution, not image quality.

The next session, 55553 on b-19-94, started Jupyter but its terminal WebSocket
repeatedly disconnected. No real-ImageNet training command was executed. Its
server log records cancellation with `SIGNAL Terminated`; the reason is not
otherwise specified. Recover a working interactive terminal before resubmitting.

The original unrestricted validation loader reads class folders in order and
does not shuffle. The comparison runner fixes that bias by selecting and
evaluating the complete class-balanced subset described above. Legacy smoke
commands below retain their original small validation settings.

Use those verified overlay paths with:

```bash
DATA_SOURCE=imagenet bash hpc/burst/run_pair.sh
```

Alternatively, use accessible class-folder directories directly:

```bash
export IMAGENET_TRAIN_DIR=/actual/accessible/train
export IMAGENET_VAL_DIR=/actual/accessible/val
DATA_SOURCE=imagenet bash hpc/burst/run_pair.sh
```

This reuses the class-folder loader with Burst's own storage paths. Only after real-data smoke succeeds should a longer
matched comparison be configured using measured A100 memory and throughput.
Cancel the interactive session when finished or when node provisioning is
stuck. Preserve the session output directory for diagnosis.
