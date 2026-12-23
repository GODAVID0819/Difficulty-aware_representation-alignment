# NYU Torch setup for the first comparison

Set `export SBATCH_ACCOUNT=your_slurm_account` in your login shell before submission if your cluster requires an allocation. Slurm also accepts `sbatch --account=your_slurm_account` for individual jobs.

For the full ImageNet Hard25%, Random25% and Uniform training array on Torch, see [the 100k alignment protocol](ALIGNMENT.md).

These files prepare one-GPU smoke and training runs for `imnet-pft-b` and
`imnet-pft-b-repa`. They do not submit a job. The resource requests in
`setup.sbatch` and `smoke.sbatch` are starting points based on an H200 job;
pass the project's actual Slurm account with `sbatch --account=...`.
All project files, caches, environments, checkpoints, and logs should be under
`/scratch/$USER`. The public ImageNet path may be read from its shared location.

## 1. Confirm cluster inputs

Check that your account belongs to `g-imagenet-users`. In a fresh Torch login,
the train and validation SquashFS overlays mount at `/imagenet/train` and
`/imagenet/val` inside Singularity. Each split has synset folders containing
JPEG files. The runner mounts both overlays read-only and uses a class-folder
loader; it does not copy or convert the dataset.

```bash
id -nG
ls -l /projects/work/public/ml-datasets/imagenet/imagenet-{train,val}.sqf
```

If access fails after a group change, open a new Torch login session before
submitting jobs.

The Torch runner defaults to the frozen
[`stabilityai/sd-vae-ft-ema`](https://huggingface.co/stabilityai/sd-vae-ft-ema)
VAE used by the upstream sampling scripts. It downloads this model to the
Hugging Face cache under `/scratch/$USER/.cache/huggingface` on first use.
The REPA run also downloads `facebook/dinov2-base` there. To use the original
upstream autoencoder checkpoint instead, set `VAE_SOURCE=ckpt` and place a
compatible `SD_AE_CKPT` under `/scratch/$USER`.

## 2. Install the environment

Upload this repository to a directory under `/scratch/$USER`, using Torch's
data transfer node for SCP. From the uploaded repository root, run the read-only
path audit first. It reports the Conda, keeper, environment, cache, and ImageNet
status without creating files or requiring a GPU. The two sbatch files use the
directory from which they are submitted as `PFT_PROJECT_ROOT`; the local
repository's spelling does not need to be hardcoded in them. If the keeper
paths from the example job differ, export `CUDA_KEEPER_PYTHON` and
`CUDA_KEEPER_SCRIPT` before submission. The keeper Python must import `torch`
and `pynvml`. The defaults are:

```bash
test -x /scratch/$USER/conda/envs/keeper/bin/python
test -f /scratch/$USER/shared/cuda_keeper.py
cd /scratch/$USER/Difficulty-aware_reprsentation-alignment
bash hpc/torch/inspect_paths.sh
mkdir -p hpc/logs
sbatch --account="$SBATCH_ACCOUNT" hpc/torch/setup.sbatch
```

The setup job starts the CUDA keeper, creates a Python 3.12 Conda environment
at `/scratch/$USER/conda/envs/cv-repa` by default, installs the upstream
requirements, keeps Conda packages, pip, Hugging Face, PyTorch, Triton,
extensions, CUDA compilation caches, and temporary files on scratch, records a
package freeze, runs an import check, and prefetches the
public DINOv2, VAE, and FID feature-extractor weights. Set
`PFT_PREFETCH_MODELS=0` only if those weights are already cached. Compute jobs
load models offline from that cache. The
keeper is stopped when the job exits. The setup job does not download ImageNet.
After setup completes, rerun `bash hpc/torch/inspect_paths.sh` and check imports
with `"/scratch/$USER/conda/envs/cv-repa/bin/python" hpc/torch/check_setup.py --cpu-only`.

## 3. Smoke-test without ImageNet

The smoke job uses a deterministic synthetic RGB dataset in `[-1, 1]`. It
tests the training, frozen VAE, REPA teacher, sampling, difficulty validation,
and logging paths, but its losses and FID have no scientific meaning. No
ImageNet environment variables are needed:

```bash
cd /scratch/$USER/Difficulty-aware_reprsentation-alignment
mkdir -p hpc/logs
sbatch --account="$SBATCH_ACCOUNT" hpc/torch/smoke.sbatch
```

One allocation runs the baseline and REPA sequentially. Each uses two training
steps, one validation batch, and short sampling. The job attempts both runs even
if one fails, prints `SMOKE_PASS` or `SMOKE_FAIL` for each, and ends with
`SMOKE_SUITE_OK` only if both pass. Smoke mode disables model compilation for a
faster functional check and avoids a large checkpoint. The combined job has
one Slurm output/error pair and separate CUDA keeper logs for each run.

## 4. Smoke-test with ImageNet

After the synthetic smoke job passes, run the same paired smoke job on the
ImageNet overlays in one allocation:

```bash
cd /scratch/$USER/Difficulty-aware_reprsentation-alignment
mkdir -p hpc/logs
sbatch --account="$SBATCH_ACCOUNT" --export=ALL,DATA_SOURCE=imagenet hpc/torch/smoke.sbatch
```

The runner checks access to both overlays, starts the CUDA keeper, launches
Singularity with GPU passthrough and the scratch bind, checks CUDA and the
1000 train/validation synset folders, and runs two steps each of the baseline
and REPA. `SMOKE_SUITE_OK` means both passed. The data stays on the shared
read-only filesystem; writes remain under `/scratch/$USER`.

## 5. Measure the full training settings

After the two-step ImageNet smoke passes, submit one paired full-settings smoke
job from a fresh SSH session whose `id -nG` includes `g-imagenet-users`:

```bash
cd /scratch/$USER/Difficulty-aware_reprsentation-alignment
mkdir -p hpc/logs
sbatch --account="$SBATCH_ACCOUNT" hpc/torch/full_settings_smoke.sbatch
```

This job runs both experiments sequentially on one H200 with the intended
batch size 64, validation batch size 32, BF16, model compilation, gradient
accumulation 1, 40 validation batches, and 50 sampling steps. It stops each
experiment after 100 optimizer updates, saving one checkpoint and running one
full validation. It keeps the same CUDA keeper and read-only ImageNet overlays.
It prints `BENCHMARK_RESULT` for each run with sustained wall time per update,
GPU step time, validation/checkpoint time, peak reserved CUDA memory, and early
and late loss averages. `BENCHMARK_ESTIMATE_PAIR_GPU_HOURS` extrapolates these
measurements to 400,000 updates per run; it excludes queue waits and repeated
startup. `BENCHMARK_SUITE_OK` means both runs and the metric summary passed.
The 12-hour sbatch limit is a safety ceiling, not a predicted runtime.

For full training, use `RUN_MODE=train`, `DATA_SOURCE=imagenet`, and set
`BATCH_SIZE` explicitly per GPU in a separate sbatch. Keep effective
batch size, data, and training steps the same between the two experiments.
`RESUME_CKPT` can point to a checkpoint under `/scratch/$USER` for a later
training allocation.

The run job starts the same CUDA keeper, performs a read-only dependency, GPU,
and dataset preflight, then invokes `train.py`. It requires one GPU. For multi-GPU jobs,
the launcher should be adapted to the provided sbatch's process layout.

NYU references: [Torch connection](https://services.rt.nyu.edu/docs/hpc/connecting_to_hpc/connecting_to_hpc/),
[Slurm jobs](https://services.rt.nyu.edu/docs/hpc/submitting_jobs/slurm_submitting_jobs/),
[SquashFS overlays](https://services.rt.nyu.edu/docs/hpc/containers/squash_file_system_and_singularity/),
[ImageNet access](https://services.rt.nyu.edu/docs/hpc/datasets/intro/), and
[data transfers](https://services.rt.nyu.edu/docs/hpc/storage/data_transfers/).
