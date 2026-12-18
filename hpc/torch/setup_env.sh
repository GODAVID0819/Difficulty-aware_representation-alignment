#!/usr/bin/env bash
# Install into the Torch scratch environment. The legacy GPU setup uses its keeper.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
scratch=$PFT_SCRATCH_ROOT
project_root=$PFT_PROJECT_ROOT
env_dir=$PFT_ENV_DIR
conda_sh=$PFT_CONDA_SH
test -f "$conda_sh"

pft_set_cache_env
pft_make_cache_dirs
mkdir -p "$(dirname "$env_dir")"

if [[ "${PFT_SETUP_KEEPER:-1}" == 1 ]]; then
  source "$project_root/hpc/torch/cuda_keeper.sh"
  trap stop_cuda_keeper EXIT
  start_cuda_keeper
fi
source "$conda_sh"

if [[ ! -x "$env_dir/bin/python" ]]; then
  conda create -y --prefix "$env_dir" python=3.12 pip
fi
conda activate "$env_dir"
[[ "$CONDA_PREFIX" == "$env_dir" ]] || { echo "Wrong Conda environment: $CONDA_PREFIX" >&2; exit 1; }
"$env_dir/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
"$env_dir/bin/python" -m pip install --upgrade pip
"$env_dir/bin/python" -m pip install -r "$project_root/patch-forcing/requirements.txt"
"$env_dir/bin/python" -m pip freeze > "$scratch/$(basename "$env_dir").requirements.freeze.txt"
"$env_dir/bin/python" "$project_root/hpc/torch/check_setup.py" --cpu-only
if [[ "${PFT_PREFETCH_MODELS:-1}" == 1 ]]; then
  "$env_dir/bin/python" -c 'from transformers import AutoModel; AutoModel.from_pretrained("facebook/dinov2-base")'
  "$env_dir/bin/python" -c 'from diffusers.models import AutoencoderKL; AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema")'
  cd "$project_root/patch-forcing"
  "$env_dir/bin/python" -c 'from patch_flow.metrics import ImageMetricTracker; ImageMetricTracker()'
fi
