#!/usr/bin/env bash
# Burst-only paths; source from a checkout under the user's scratch directory.
PFT_BURST_SCRATCH=${PFT_BURST_SCRATCH:-/scratch/$(id -un)}
PFT_PROJECT_ROOT=${PFT_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
PFT_BURST_ENV=${PFT_BURST_ENV:-$PFT_BURST_SCRATCH/envs/cv-repa}
for burst_path in "$PFT_PROJECT_ROOT" "$PFT_BURST_ENV"; do
  case "$(realpath -m "$burst_path")" in
    "$(realpath -m "$PFT_BURST_SCRATCH")"/*) ;;
    *) echo "Project and environment must be under $PFT_BURST_SCRATCH: $burst_path" >&2; return 2 ;;
  esac
done
export PFT_PROJECT_ROOT PFT_BURST_SCRATCH PFT_BURST_ENV
export HF_HOME="$PFT_BURST_SCRATCH/.cache/huggingface"
export TORCH_HOME="$PFT_BURST_SCRATCH/.cache/torch"
export PIP_CACHE_DIR="$PFT_BURST_SCRATCH/.cache/pip"
export TORCHINDUCTOR_CACHE_DIR="$PFT_BURST_SCRATCH/.cache/torchinductor"
export TRITON_CACHE_DIR="$PFT_BURST_SCRATCH/.cache/triton"
export TMPDIR="$PFT_BURST_SCRATCH/tmp"
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
