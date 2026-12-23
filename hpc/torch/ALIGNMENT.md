# ImageNet patch alignment on Torch

## Weighted training and locked-region diagnostics

Use `bash hpc/torch/submit_weighted.sh` to submit the diagnostic and smoke test followed by training with an after-success dependency. For explicit control the commands below run those steps separately. Adjust the reference results and Conda locations to the deployment.

```bash
export PFT_PROJECT_ROOT="$PWD"
export PFT_REFERENCE_RESULTS=/scratch/$USER/torch-imagenet-alignment-669ccde/results/torch
export PFT_ENV_DIR=/scratch/$USER/conda/envs/cv-repa-alignment
mkdir -p hpc/logs
bash hpc/torch/alignment.sbatch --plan --weighted train
sbatch --array=0 --time=02:00:00 hpc/torch/alignment.sbatch diagnose
smoke=$(sbatch --parsable --array=0-1 --time=02:00:00 hpc/torch/alignment.sbatch --weighted smoke)
sbatch --array=0-1 --dependency="afterok:${smoke%%;*}" hpc/torch/alignment.sbatch --weighted train
```

Hard-W and Random-W start from scratch for 100k updates. After 1000 uniform updates they use 0.50 times a mixture of 75% full-grid mean loss and 25% selected-quarter mean loss. The selected 64 positions get weight 1.75, all others 0.75. The Uniform reference comes from the original array. The locked-region diagnostic shares teacher features, latents, velocity and noise. It uses Uniform EMA to define hard, middle and easy positions for every model.

```bash
python3 hpc/torch/compare_alignment.py 12345 --uniform-array 25881870 --reference-root "$PFT_REFERENCE_RESULTS"
```

Replace 12345 with the new weighted array ID.

## Original coverage experiment

The three arms share a frozen DINOv2-B teacher, block-4 projection, coefficient 0.5 and a 1k full-grid warmup. Hard and Random then average over 64 locations. Uniform retains all 256. Denoising always uses every patch. Training uses 1,281,167 ImageNet images, 256-pixel crops, BF16, a microbatch of 16 accumulated four times and 100k updates. Full checkpoints and EMA evaluations occur every 10k updates. The final step also evaluates online weights. Use 10 validation images per class and the same 50-step sampling settings throughout.

## Environment

For the archived Git bundle, use the following bootstrap. A regular checkout can start directly at the project root.

```bash
cd /scratch/$USER
git clone -b codex/torch-imagenet-alignment torch-imagenet-alignment.bundle torch-imagenet-alignment
cd torch-imagenet-alignment
```

Check that the training and validation overlays are available.

```bash
mkdir -p hpc/logs
bash hpc/torch/alignment.sbatch --plan
ls -lh /projects/work/public/ml-datasets/imagenet/imagenet-{train,val}.sqf
```

Prepare the alignment environment and check setup logs before requesting training.

```bash
export PFT_ENV_DIR=/scratch/$USER/conda/envs/cv-repa-alignment
sbatch hpc/torch/alignment_setup.sbatch
```

## Smoke test and production

```bash
smoke=$(sbatch --parsable --time=02:00:00 hpc/torch/alignment.sbatch smoke)
smoke=${smoke%%;*}
sbatch --dependency="afterok:$smoke" hpc/torch/alignment.sbatch train
```

```bash
first=$(sbatch --parsable --dependency="afterok:$smoke" hpc/torch/alignment.sbatch first-half)
first=${first%%;*}
sbatch --dependency="afterok:$first" hpc/torch/alignment.sbatch second-half "$first"
```

The production jobs depend on success of the reduced run. Preserve each job ID for comparison and recovery.

## Compare completed runs

```bash
python hpc/torch/compare_alignment.py 12345
```

Read the [coverage measurements](../../docs/experiments/torch-100k/README.md) and [paired probes](../../docs/experiments/torch-weighted-probes/README.md).
