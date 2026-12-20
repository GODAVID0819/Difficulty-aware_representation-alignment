#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p hpc/logs results
mode=${1:-both}
case "$mode" in
  both) tasks=(strong depth) ;;
  depth|strong) tasks=("$mode") ;;
  *) echo 'Usage: bash hpc/torch/depth/submit.sh [both|strong|depth] [--smoke] [--run-id ID]' >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
if [[ $mode != depth ]]; then
  source_dir=${GRAD_SOURCE:-/scratch/hm2991/repa-next/results/followup-grad-26820305}
  for file in plan.json indices.json training.pt; do
    [[ -s "$source_dir/$file" && -r "$source_dir/$file" ]] || {
      echo "Missing $source_dir/$file. Set GRAD_SOURCE or submit depth alone." >&2
      exit 2
    }
  done
fi
options=()
for arg in "$@"; do
  if [[ $arg == --smoke ]]; then options=(--time=01:00:00); fi
done
for task in "${tasks[@]}"; do
  job=$(sbatch --parsable "${options[@]}" "hpc/torch/depth/$task.sbatch" "$@")
  echo "$task: $job"
  printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$task" "$job" "$*" >> hpc/logs/depth-jobs.tsv
done
