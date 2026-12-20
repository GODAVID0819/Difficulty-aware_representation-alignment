#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p hpc/logs results
mode=${1:-both}
if (( $# )); then shift; fi
case "$mode" in
  both) tasks=(targets long) ;;
  targets|long) tasks=("$mode") ;;
  *) echo 'Usage: bash hpc/torch/extend/submit.sh [both|targets|long] [--smoke] [--fresh] [--run-id ID]' >&2; exit 2 ;;
esac
export DEPTH_SOURCE=${DEPTH_SOURCE:-/scratch/hm2991/repa-depth/results/repa-depth-26997680}
options=()
need=1
id=
args=("$@")
while (( $# )); do
  case "$1" in
    --smoke) options=(--time=01:00:00); need=0 ;;
    --fresh) need=0 ;;
    --run-id) shift; id=${1:?Missing ID}; [[ $id =~ ^[A-Za-z0-9_-]+$ ]] || exit 2 ;;
    *) echo "Unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
if [[ $mode != targets && $need == 1 && ! -s results/repa-long-$id/training.pt ]]; then
  for file in training.pt plan.json indices.json; do
    [[ -s "$DEPTH_SOURCE/$file" ]] || { echo "Missing $DEPTH_SOURCE/$file. Set DEPTH_SOURCE or add --fresh to train from zero." >&2; exit 2; }
  done
fi
for task in "${tasks[@]}"; do
  job=$(sbatch --parsable "${options[@]}" "hpc/torch/extend/$task.sbatch" "${args[@]}")
  echo "$task $job"
  printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$task" "$job" "${args[*]}" >> hpc/logs/extend-jobs.tsv
done
