#!/usr/bin/env bash
# Launch the reference diagnostic and matched full-ImageNet weighted comparison on NYU Torch.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PFT_PROJECT_ROOT="$PWD"
export PFT_REFERENCE_RESULTS="${PFT_REFERENCE_RESULTS:-/scratch/hm2991/torch-imagenet-alignment-669ccde/results/torch}"
export PFT_REFERENCE_ARRAY="${PFT_REFERENCE_ARRAY:-25881870}"
export PFT_ENV_DIR="${PFT_ENV_DIR:-/scratch/hm2991/conda/envs/cv-repa-alignment}"
mkdir -p hpc/logs
for experiment in imnet-pft-b-repa imnet-pft-b-repa-hard imnet-pft-b-repa-random; do
  report="$PFT_REFERENCE_RESULTS/alignment-$PFT_REFERENCE_ARRAY-train-$experiment/suite.json"
  [[ -r "$report" ]] || { echo "Cannot read reference run: $report" >&2; exit 2; }
done
[[ -x "$PFT_ENV_DIR/bin/python" ]] || { echo "Missing training environment: $PFT_ENV_DIR" >&2; exit 2; }
job=hpc/torch/alignment.sbatch
diag=$(sbatch --parsable --array=0 --time=02:00:00 "$job" diagnose)
echo "Patch diagnostic: $diag"
smoke=$(sbatch --parsable --array=0-1 --time=02:00:00 "$job" --weighted smoke)
echo "Weighted smoke: $smoke"
train=$(sbatch --parsable --array=0-1 --dependency="afterok:${smoke%%;*}" "$job" --weighted train)
echo "Weighted training: $train"
printf 'Results command: python3 hpc/torch/compare_alignment.py %s --uniform-array %s --reference-root %q\n' \
  "${train%%;*}" "$PFT_REFERENCE_ARRAY" "$PFT_REFERENCE_RESULTS"
