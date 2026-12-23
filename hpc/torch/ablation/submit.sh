#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p hpc/logs results
mode=${1:-both}
if (( $# )); then shift; fi
case "$mode" in
  both) seeds=(2025 1002025) ;;
  2025|1002025) seeds=("$mode") ;;
  *) echo "Usage: bash hpc/torch/ablation/submit.sh [both|2025|1002025] [--fixed-only] [--smoke] [--run-id ID]" >&2; exit 2 ;;
esac
opts=()
tag=
id=
args=("$@")
while (( $# )); do
  case "$1" in
    --smoke) opts=(--time=01:00:00); tag=smoke- ;;
    --fixed-only) ;;
    --run-id) shift; id=${1:?Missing original ID}
        [[ $mode != both && $id =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Resume one seed at a time' >&2; exit 2; } ;;
    *) echo "Unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
for file in paths.sh cuda_keeper.sh depth/{reference.yaml,readout.py,intervention.py,study.py} paired/paired.py ablation/{ablate.py,ablate.sbatch,launch.sh}; do
  [[ -s "hpc/torch/$file" ]] || { echo "Missing hpc/torch/$file" >&2; exit 2; }
done
for seed in "${seeds[@]}"; do
  case "$seed" in
    2025) src=results/repa-paired-2025-27264917 ;;
    1002025) src=results/repa-paired-1002025-27264918 ;;
  esac
  for f in training-20000.pt plan.json indices.json fid-50000.json fid-100000.json; do
    [[ -s "$src/$f" && -r "$src/$f" ]] || { echo "Missing $src/$f" >&2; exit 2; }
  done
  if [[ -n $id && ! -s results/repa-ablate-$tag$seed-$id/plan.json ]]; then
    echo "Missing original plan for $seed and run $id" >&2; exit 2
  fi
done
for seed in "${seeds[@]}"; do
  job=$(sbatch --parsable "${opts[@]}" hpc/torch/ablation/ablate.sbatch --seed "$seed" "${args[@]}")
  echo "seed $seed: $job -> results/repa-ablate-$tag$seed-${id:-${job%%;*}}"
  printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$seed" "$job" "${args[*]}" >> hpc/logs/ablation-jobs.tsv
done
