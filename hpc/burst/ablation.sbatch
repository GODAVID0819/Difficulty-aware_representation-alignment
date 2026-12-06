#!/usr/bin/env bash
#SBATCH --job-name=cv_repa_20k
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --array=0-4%5

set -euo pipefail
cd "${PFT_PROJECT_ROOT:?Set the uploaded Burst checkout}"
source hpc/burst/paths.sh
experiments=(imnet-pft-b imnet-pft-b-repa imnet-pft-b-repa-hard imnet-pft-b-repa-easy imnet-pft-b-repa-random)
index=${SLURM_ARRAY_TASK_ID:?}
experiment=${experiments[$index]}
screen_id=${PFT_SCREEN_ID:-$SLURM_ARRAY_JOB_ID}
suite="screen-${screen_id}-${index}-20000"
trap 'result=$?; "$PFT_BURST_ENV/bin/python" hpc/burst/compare_ablation.py --root "$PFT_PROJECT_ROOT/results/burst" --array-id "$screen_id" --task-index "$index" --exit-code "$result" || true' EXIT

# Each independent task must pass a real-GPU selector/FP32 validation first.
bash hpc/burst/run_comparison.sh --experiments "$experiment" --steps 2 --sample-steps 2 \
  --selection-warmup 0 --compare-current-ema --run-id "smoke-${SLURM_ARRAY_JOB_ID}-${index}"

# Re-evaluate the existing 5000-update baseline/uniform checkpoints with FP32 FID.
if (( index < 2 )); then
  old="/scratch/$(id -un)/cv-repa-pilot-57800/results/burst/pilot-57800-5000/$experiment"
  mkdir -p results/fp32
  singularity exec --nv --bind "$PFT_BURST_SCRATCH:$PFT_BURST_SCRATCH" \
    --overlay /share/apps/datasets/imagenet/imagenet-train.sqf:ro \
    --overlay /share/apps/datasets/imagenet/imagenet-val.sqf:ro \
    /share/apps/images/ubuntu-22.04.sif \
    env IMAGENET_TRAIN_DIR=/imagenet/train IMAGENET_VAL_DIR=/imagenet/val \
    "$PFT_BURST_ENV/bin/python" -u hpc/burst/evaluate_checkpoint.py --run-dir "$old" \
    --output "results/fp32/${SLURM_ARRAY_JOB_ID}-$experiment"
fi

bash hpc/burst/run_comparison.sh --experiments "$experiment" --steps 20000 \
  --validation-every 5000 --checkpoint-every 5000 --selection-warmup 1000 \
  --compare-current-ema --run-id "$suite"
