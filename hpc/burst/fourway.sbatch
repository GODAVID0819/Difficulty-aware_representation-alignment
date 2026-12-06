#!/usr/bin/env bash
# All four start fresh: never relabel old boosted-hard weights as unscaled-hard.
#SBATCH --job-name=cv_fourway_100k
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --array=0-3%4
#SBATCH --output=hpc/logs/fourway_%A_%a.out
#SBATCH --error=hpc/logs/fourway_%A_%a.err

set -euo pipefail
cd "${PFT_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?Submit from Burst project root}}"
source hpc/burst/paths.sh
driver=("$PFT_BURST_ENV/bin/python" hpc/burst/fourway.py
        --run-id "fourway-${SLURM_ARRAY_JOB_ID}" --index "${SLURM_ARRAY_TASK_ID}" --execute)
# A failing acceptance terminates this array task before its long training.
"${driver[@]}" --stage smoke
# Main starts fresh even after a successful smoke; no smoke updates are reused.
"${driver[@]}" --stage main --steps "${FOURWAY_STEPS:-100000}" \
  --interval "${FOURWAY_INTERVAL:-10000}" --samples-per-class 10 \
  --control-steps 50000 --control-samples-per-class 1
