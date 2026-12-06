#!/usr/bin/env bash
# Run in the allocated Burst JupyterLab terminal, not on Torch.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
: "${SLURM_JOB_ID:?Run inside the Burst GPU session}"
nvidia-smi
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME"
if [[ ! -x "$PFT_BURST_ENV/bin/python" ]]; then
  python312=${PYTHON312:-python3.12}
  "$python312" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
  "$python312" -m venv "$PFT_BURST_ENV"
fi
python_bin="$PFT_BURST_ENV/bin/python"
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
"$python_bin" -m pip install --upgrade pip
"$python_bin" -m pip install --no-compile -r "$PFT_PROJECT_ROOT/patch-forcing/requirements.txt"
"$python_bin" "$PFT_PROJECT_ROOT/hpc/torch/check_setup.py" --require-gpu --data-source synthetic
"$python_bin" -m pip freeze > "$PFT_BURST_SCRATCH/cv-repa-burst.requirements.freeze.txt"
