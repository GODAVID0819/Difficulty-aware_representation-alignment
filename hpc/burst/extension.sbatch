#!/usr/bin/env bash
#SBATCH --job-name=cv_repa_50k
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --array=0-3%4

set -euo pipefail
cd "${PFT_PROJECT_ROOT:?Set the uploaded Burst checkout}"
source hpc/burst/paths.sh
experiments=(imnet-pft-b imnet-pft-b-repa imnet-pft-b-repa-hard imnet-pft-b-repa-random)
source_indices=(0 1 2 4)
index=${SLURM_ARRAY_TASK_ID:?}
experiment=${experiments[$index]}
old="$PFT_PROJECT_ROOT/results/burst/screen-58714-${source_indices[$index]}-20000/$experiment"
# Acceptance runs from the true 20k checkpoint, without altering the source.
bash hpc/burst/run_comparison.sh --experiments "$experiment" --resume-run "$old" \
  --steps 20002 --validation-every 20002 --checkpoint-every 20002 --sample-steps 50 \
  --compare-current-ema --run-id "resume-smoke-${SLURM_ARRAY_JOB_ID}-${index}"
# Each main continuation starts again from its original 20k checkpoint.
bash hpc/burst/run_comparison.sh --experiments "$experiment" --resume-run "$old" \
  --steps 50000 --validation-every 5000 --checkpoint-every 5000 \
  --compare-current-ema --run-id "extension-${SLURM_ARRAY_JOB_ID}-${index}-50000"
