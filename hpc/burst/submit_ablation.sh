#!/usr/bin/env bash
# Submit only to Burst, from the uploaded scratch checkout.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
cd "$PFT_PROJECT_ROOT"
mkdir -p hpc/logs
submission=$(sbatch --parsable --export="ALL,PFT_PROJECT_ROOT=$PFT_PROJECT_ROOT" \
  --output="$PFT_PROJECT_ROOT/hpc/logs/ablation_%A_%a.out" \
  --error="$PFT_PROJECT_ROOT/hpc/logs/ablation_%A_%a.err" hpc/burst/ablation.sbatch)
printf 'BURST_ABLATION_SUBMITTED %s\n' "$submission"
printf '%s\n' "$submission" > hpc/logs/ablation-submission.txt
squeue -j "${submission%%;*}" -o '%.18i %.12P %.24j %.8T %.10M %.25R'
