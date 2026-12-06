#!/usr/bin/env bash
# Submit from the Burst checkout, not from Torch.
#SBATCH --job-name=cv_repa_comparison
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=hpc/logs/comparison_%j.out
#SBATCH --error=hpc/logs/comparison_%j.err

set -euo pipefail
cd "${PFT_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the Burst repository root}}"
bash hpc/burst/run_comparison.sh "$@"
