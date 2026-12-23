#!/usr/bin/env bash
# Read-only login-node check. Run after uploading this checkout to scratch.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
pft_set_cache_env

status=0
check_file() {
  local label=$1 path=$2
  if [[ -f "$path" ]]; then
    printf 'OK      %-17s %s\n' "$label" "$path"
  else
    printf 'MISSING %-17s %s\n' "$label" "$path"
    status=1
  fi
}
check_executable() {
  local label=$1 path=$2
  if [[ -x "$path" ]]; then
    printf 'OK      %-17s %s\n' "$label" "$path"
  else
    printf 'MISSING %-17s %s\n' "$label" "$path"
    status=1
  fi
}

printf 'Torch path audit for %s\n' "$(id -un)"
printf 'PROJECT_ROOT       %s\n' "$PFT_PROJECT_ROOT"
printf 'ENV_DIR            %s\n' "$PFT_ENV_DIR"
printf 'HF_HOME            %s\n' "$HF_HOME"
printf 'TORCH_HOME         %s\n' "$TORCH_HOME"
check_file conda.sh "$PFT_CONDA_SH"
if [[ -x "$PFT_ENV_DIR/bin/python" ]]; then
  check_executable project_python "$PFT_ENV_DIR/bin/python"
  "$PFT_ENV_DIR/bin/python" --version
else
  printf 'PENDING project_python    %s (created by setup.sbatch)\n' "$PFT_ENV_DIR/bin/python"
fi
imagenet=/projects/work/public/ml-datasets/imagenet
if [[ -r "$imagenet" && -x "$imagenet" ]]; then
  printf 'OK      ImageNet access    %s\n' "$imagenet"
else
  printf 'BLOCKED ImageNet access    %s (separate NYU access grant)\n' "$imagenet"
fi
exit "$status"
