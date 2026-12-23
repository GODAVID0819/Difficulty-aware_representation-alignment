#!/usr/bin/env bash
#SBATCH --job-name=cv_repa_smokes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err

set -euo pipefail
export PFT_PROJECT_ROOT="${PFT_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
export RUN_MODE=smoke
export DATA_SOURCE="${DATA_SOURCE:-synthetic}"
cd "$PFT_PROJECT_ROOT"

failed=0
for experiment in imnet-pft-b imnet-pft-b-repa; do
  printf 'SMOKE_BEGIN %s\n' "$experiment"
  if EXPERIMENT="$experiment" bash hpc/torch/run_experiment.sh; then
    printf 'SMOKE_PASS %s\n' "$experiment"
  else
    code=$?
    printf 'SMOKE_FAIL %s exit=%s\n' "$experiment" "$code" >&2
    failed=1
  fi
done

if [[ "$failed" -ne 0 ]]; then
  printf 'SMOKE_SUITE_FAIL\n' >&2
  exit 1
fi
printf 'SMOKE_SUITE_OK\n'
