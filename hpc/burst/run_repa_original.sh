#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
: "${SLURM_JOB_ID:?Run inside the Burst GPU allocation}"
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
  : "${IMAGENET_TRAIN_DIR:?Set both ImageNet directories}"
  : "${IMAGENET_VAL_DIR:?Set both ImageNet directories}"
  launcher=()
fi
"${launcher[@]}" "$PFT_BURST_ENV/bin/python" -u "$PFT_PROJECT_ROOT/hpc/burst/repa_original.py" "$@"
