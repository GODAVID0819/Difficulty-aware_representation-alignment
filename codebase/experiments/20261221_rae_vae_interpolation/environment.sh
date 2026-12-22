#!/usr/bin/env bash
# Source before running the experiment. Nothing is installed system-wide.
experiment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(realpath "$experiment_dir/../../..")"
export REPRO_WORK="${REPRO_WORK:-/scratch/$USER/imagenet-repro-dec05}"
export PYTHONPATH="$experiment_dir:$experiment_dir/assets/rae/src:$repo_dir/codebase/src:$repo_dir/irepa/ldm:$repo_dir/irepa:$REPRO_WORK/deps:$experiment_dir/assets/raev2/src"
export DINOV3_REPO_DIR="$experiment_dir/assets/dinov3"
export DINOV3_CKPT_DIR="$experiment_dir/assets/raev2/pretrained_models/encoders/dinov3"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export MPLCONFIGDIR="$experiment_dir/cache/mpl" HF_HOME="$experiment_dir/cache/hf"
export TORCH_HOME="$experiment_dir/cache/torch" XDG_CACHE_HOME="$experiment_dir/cache"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHON="${PYTHON:-/scratch/$USER/miniforge3/envs/patch-forcing/bin/python}"
