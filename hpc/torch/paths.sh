#!/usr/bin/env bash
# Shared Torch paths. Source this from setup and run scripts; it creates nothing.

PFT_SCRATCH_ROOT=/scratch/$(id -un)
PFT_PROJECT_ROOT=${PFT_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
PFT_ENV_DIR=${PFT_ENV_DIR:-$PFT_SCRATCH_ROOT/conda/envs/cv-repa}
PFT_CONDA_SH=${PFT_CONDA_SH:-/share/apps/anaconda3/2025.06/etc/profile.d/conda.sh}

pft_require_scratch_path() {
  local resolved
  resolved=$(realpath -m -- "$1") || return 2
  case "$resolved" in
    "$PFT_SCRATCH_ROOT"/*) ;;
    *) echo "Write path must resolve under $PFT_SCRATCH_ROOT: $1 -> $resolved" >&2; return 2 ;;
  esac
}

PFT_PROJECT_ROOT=$(realpath -e -- "$PFT_PROJECT_ROOT") || return 2
pft_require_scratch_path "$PFT_PROJECT_ROOT" || return 2
pft_require_scratch_path "$PFT_ENV_DIR" || return 2
[[ -f "$PFT_PROJECT_ROOT/patch-forcing/requirements.txt" ]] || {
  echo "Not a complete Patch Forcing checkout: $PFT_PROJECT_ROOT" >&2
  return 2
}
export PFT_PROJECT_ROOT PFT_ENV_DIR PFT_CONDA_SH

pft_set_cache_env() {
  export CONDA_PKGS_DIRS="$PFT_SCRATCH_ROOT/conda_pkgs"
  export CONDA_ENVS_PATH="$PFT_SCRATCH_ROOT/conda/envs"
  export CONDA_REGISTER_ENVS=false
  export PIP_CACHE_DIR="$PFT_SCRATCH_ROOT/.cache/pip"
  export XDG_CACHE_HOME="$PFT_SCRATCH_ROOT/.cache"
  export HF_HOME="$PFT_SCRATCH_ROOT/.cache/huggingface"
  export HF_HUB_CACHE="$HF_HOME/hub"
  export TORCH_HOME="$PFT_SCRATCH_ROOT/.cache/torch"
  export TORCHINDUCTOR_CACHE_DIR="$PFT_SCRATCH_ROOT/.cache/torchinductor"
  export TRITON_CACHE_DIR="$PFT_SCRATCH_ROOT/.cache/triton"
  export TORCH_EXTENSIONS_DIR="$PFT_SCRATCH_ROOT/.cache/torch_extensions"
  export CUDA_CACHE_PATH="$PFT_SCRATCH_ROOT/.cache/cuda"
  export APPTAINER_CACHEDIR="$PFT_SCRATCH_ROOT/.cache/apptainer"
  export SINGULARITY_CACHEDIR="$PFT_SCRATCH_ROOT/.cache/singularity"
  export APPTAINER_TMPDIR="$PFT_SCRATCH_ROOT/tmp"
  export SINGULARITY_TMPDIR="$PFT_SCRATCH_ROOT/tmp"
  export TMPDIR="$PFT_SCRATCH_ROOT/tmp"
  export PYTHONNOUSERSITE=1
  export MAX_JOBS=${MAX_JOBS:-4}
  export TORCH_CUDA_ARCH_LIST=9.0
}

pft_make_cache_dirs() {
  mkdir -p "$CONDA_PKGS_DIRS" "$CONDA_ENVS_PATH" "$PIP_CACHE_DIR" \
    "$XDG_CACHE_HOME" "$HF_HOME" "$HF_HUB_CACHE" "$TORCH_HOME" \
    "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" \
    "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" \
    "$APPTAINER_CACHEDIR" "$SINGULARITY_CACHEDIR" "$TMPDIR"
}
