#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p hpc/logs results
mode=${1:-both}
case "$mode" in
  both) tasks=(info grad) ;;
  grad|info) tasks=("$mode") ;;
  *) echo 'Usage: bash hpc/torch/followup/submit.sh [both|info|grad] [--smoke] [--run-id ID]' >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
if [[ $mode != grad ]]; then
  source_dir=${FLIP_SOURCE:-/scratch/hm2991/repa-torch/results/mechanism-flip-26782987}
  for file in plan.json indices.json training.pt; do
    [[ -s "$source_dir/$file" && -r "$source_dir/$file" ]] || {
      echo "Missing $source_dir/$file. Set FLIP_SOURCE or submit grad alone." >&2
      exit 2
    }
  done
fi
options=()
for arg in "$@"; do
  if [[ $arg == --smoke ]]; then options=(--time=01:00:00); fi
done
for task in "${tasks[@]}"; do
  job=$(sbatch --parsable "${options[@]}" "hpc/torch/followup/$task.sbatch" "$@")
  echo "$task: $job"
  printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$task" "$job" "$*" >> hpc/logs/followup-jobs.tsv
done
