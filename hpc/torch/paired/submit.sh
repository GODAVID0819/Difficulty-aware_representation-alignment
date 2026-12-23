#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p hpc/logs results
mode=${1:-both}
if (( $# )); then shift; fi
case "$mode" in
  both) seeds=(2025 1002025) ;;
  2025|1002025) seeds=("$mode") ;;
  *) echo "Usage: bash hpc/torch/paired/submit.sh [both|2025|1002025] [--smoke] [--run-id ORIGINAL_ID]" >&2; exit 2 ;;
esac
for file in paths.sh cuda_keeper.sh depth/{reference.yaml,readout.py,intervention.py,study.py} paired/{paired.py,paired.sbatch,launch.sh}; do
  [[ -s "hpc/torch/$file" ]] || { echo "Missing hpc/torch/$file" >&2; exit 2; }
done
opts=()
tag=
id=
args=("$@")
while (( $# )); do
  case "$1" in
    --smoke) opts=(--time=01:00:00); tag=smoke- ;;
    --run-id) shift; id=${1:?Missing original run ID}
        [[ $mode != both && $id =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Resume one seed at a time' >&2; exit 2; } ;;
    *) echo "Unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
for seed in "${seeds[@]}"; do
  if [[ -n $id && ! -s results/repa-paired-$tag$seed-$id/plan.json ]]; then
    echo "No original plan for seed $seed and run $id" >&2; exit 2
  fi
  job=$(sbatch --parsable "${opts[@]}" hpc/torch/paired/paired.sbatch --seed "$seed" "${args[@]}")
  echo "seed $seed: $job -> results/repa-paired-$tag$seed-${id:-${job%%;*}}"
  printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$seed" "$job" "${args[*]}" >> hpc/logs/paired-jobs.tsv
done
