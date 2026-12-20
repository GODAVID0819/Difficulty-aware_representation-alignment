#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
mode=${1:-both}
if (( $# )); then shift; fi
case "$mode" in
  both) tasks=(noise early) ;;
  noise|early) tasks=("$mode") ;;
  *) echo 'Usage: bash hpc/torch/schedule/submit.sh [both|noise|early] [--smoke] [--run-id ID]' >&2; exit 2 ;;
esac
export DEPTH_SOURCE=${DEPTH_SOURCE:-/scratch/hm2991/repa-depth/results/repa-depth-26997680}
args=("$@")
options=()
tag=
id=
while (( $# )); do
  case "$1" in
    --smoke) options=(--time=01:00:00); tag=smoke- ;;
    --run-id) shift; id=${1:?Missing run ID}; [[ $id =~ ^[A-Za-z0-9_-]+$ ]] || exit 2 ;;
    *) echo "Unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
mkdir -p hpc/logs results
for f in cuda_keeper.sh paths.sh depth/{study.py,intervention.py,reference.yaml,readout.py} extend/run.py schedule/{experiment.py,launch.sh,reference-long.json,early.sbatch,noise.sbatch}; do
  [[ -s "hpc/torch/$f" ]] || { echo "Missing hpc/torch/$f" >&2; exit 2; }
done
if [[ $mode != noise && ! -s results/repa-early-$tag$id/training.pt ]]; then
  for f in training.pt plan.json indices.json; do
    if [[ ! -r "$DEPTH_SOURCE/$f" || ! -s "$DEPTH_SOURCE/$f" ]]; then
      echo "Missing $DEPTH_SOURCE/$f. Set DEPTH_SOURCE to the depth 20k directory or submit noise alone." >&2
      exit 2
    fi
  done
fi
for task in "${tasks[@]}"; do
  job=$(sbatch --parsable "${options[@]}" "hpc/torch/schedule/$task.sbatch" "${args[@]}")
  echo "$task $job"
  printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$task" "$job" "${args[*]}" >> hpc/logs/schedule-jobs.tsv
done
