#!/usr/bin/env bash
#SBATCH --job-name=repa_alignment_setup
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err

set -euo pipefail
export PFT_PROJECT_ROOT="${PFT_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
cd "$PFT_PROJECT_ROOT"
export PFT_SETUP_KEEPER=0
bash hpc/torch/setup_env.sh
