#!/usr/bin/env bash
set -euo pipefail
task=$1
shift
export PFT_PROJECT_ROOT="$PWD"
export PFT_ENV_DIR="${PFT_ENV_DIR:-/scratch/$USER/conda/envs/cv-repa-alignment}"
export PFT_REFERENCE_RESULTS="${PFT_REFERENCE_RESULTS:-/scratch/$USER/torch-imagenet-alignment-669ccde/results/torch}"
source hpc/torch/paths.sh
pft_set_cache_env
pft_make_cache_dirs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" OMP_NUM_THREADS=4
export IMAGENET_TRAIN_DIR=/imagenet/train IMAGENET_VAL_DIR=/imagenet/val
mkdir -p "$MPLCONFIGDIR" hpc/logs results
overlay=/projects/work/public/ml-datasets/imagenet
image=${PFT_IMAGENET_IMAGE:-/share/apps/images/ubuntu-24.04.3.sif}
python="$PFT_ENV_DIR/bin/python"
[[ -x "$python" ]] || { echo "Missing $python" >&2; exit 2; }
mounts=()
for split in train val; do
  file="$overlay/imagenet-$split.sqf"
  [[ -r "$file" ]] || { echo "Missing $file" >&2; exit 2; }
  mounts+=(--overlay "$file:ro")
done
[[ -r "$image" ]] || { echo "Missing $image" >&2; exit 2; }
trap 'exit 143' TERM
trap 'exit 130' INT
singularity exec --nv --bind "$PFT_SCRATCH_ROOT:$PFT_SCRATCH_ROOT" "${mounts[@]}" \
  "$image" "$python" -u hpc/torch/mechanism/study.py "$task" "$@"
