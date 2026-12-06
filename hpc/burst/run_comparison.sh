#!/usr/bin/env bash
# Invoke from a Burst A100 allocation; both experiments run sequentially.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
: "${SLURM_JOB_ID:?Run inside the Burst GPU allocation}"
python_bin="$PFT_BURST_ENV/bin/python"
mkdir -p "$TMPDIR" "$PFT_PROJECT_ROOT/hpc/logs"
export MPLCONFIGDIR="$PFT_BURST_SCRATCH/.cache/matplotlib"
mkdir -p "$MPLCONFIGDIR"
if [[ -z "${IMAGENET_TRAIN_DIR:-}" && -z "${IMAGENET_VAL_DIR:-}" ]]; then
  export IMAGENET_TRAIN_DIR=/imagenet/train IMAGENET_VAL_DIR=/imagenet/val
  image=${PFT_BURST_IMAGE:-/share/apps/images/ubuntu-22.04.sif}
  imagenet=${PFT_BURST_IMAGENET:-/share/apps/datasets/imagenet}
  launcher=(singularity exec --nv --bind "$PFT_BURST_SCRATCH:$PFT_BURST_SCRATCH"
    --overlay "$imagenet/imagenet-train.sqf:ro" --overlay "$imagenet/imagenet-val.sqf:ro" "$image")
else
  : "${IMAGENET_TRAIN_DIR:?Set both ImageNet directories, or leave both unset}"
  : "${IMAGENET_VAL_DIR:?Set both ImageNet directories, or leave both unset}"
  launcher=()
fi
log_path="$PFT_PROJECT_ROOT/hpc/logs/comparison_${SLURM_JOB_ID}_$(date -u +%Y%m%dT%H%M%SZ).log"
"${launcher[@]}" "$python_bin" -u "$PFT_PROJECT_ROOT/hpc/burst/run_comparison.py" "$@" 2>&1 | tee "$log_path"
