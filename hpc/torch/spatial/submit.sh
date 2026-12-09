#!/usr/bin/env bash
# Register a worker and its afterany monitor under a shared submission lock.
set -euo pipefail
export SPATIAL_OUT=${SPATIAL_OUT:-"$PWD/codebase/experiments/$(TZ=America/New_York date +%Y%m%d)_spatial_lds"}
export SPATIAL_ACCOUNT=${SPATIAL_ACCOUNT:-torch_pr_41_courant}
attempt=${1:-1}
mkdir -p "$SPATIAL_OUT"
exec 8>"$SPATIAL_OUT/submit.lock"
flock -x 8
ledger="$SPATIAL_OUT/jobs.tsv"
if [[ -e "$ledger" && $(wc -l < "$ledger") -ge "$attempt" ]]; then
    echo "Attempt $attempt already registered"
    exit 0
fi
opts=(--parsable --account="$SPATIAL_ACCOUNT" --export=ALL --output="$SPATIAL_OUT/%x-%j.log")
worker_opts=()
if [[ -n ${SPATIAL_GPU_PARTITIONS:-} ]]; then worker_opts+=(--partition="$SPATIAL_GPU_PARTITIONS"); fi
worker=$(sbatch "${opts[@]}" "${worker_opts[@]}" "${SPATIAL_WORKER:-hpc/torch/spatial/run.sbatch}")
worker=${worker%%;*}
monitor=$(sbatch "${opts[@]}" --dependency="afterany:$worker" hpc/torch/spatial/monitor.sbatch "$worker" "$attempt") || {
    scancel "$worker"
    exit 1
}
monitor=${monitor%%;*}
printf '%s\t%s\t%s\n' "$attempt" "$worker" "$monitor" | tee -a "$ledger"
