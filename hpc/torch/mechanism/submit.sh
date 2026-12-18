#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p hpc/logs results
mode=${1:-both}
case "$mode" in
  both) tasks=(probe flip) ;;
  flip|probe) tasks=("$mode") ;;
  *) echo 'Usage: bash hpc/torch/mechanism/submit.sh [both|probe|flip] [--smoke] [--run-id ID]' >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
for task in "${tasks[@]}"; do
  job=$(sbatch --parsable "hpc/torch/mechanism/$task.sbatch" "$@")
  echo "$task: $job"
  printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$task" "$job" "$*" >> hpc/logs/mechanism-jobs.tsv
done
