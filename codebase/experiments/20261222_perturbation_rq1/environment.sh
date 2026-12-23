#!/usr/bin/env bash
# Only reuse the original experiment's code, assets and frozen inference environment.
run_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$run_dir/../20261221_rae_vae_interpolation/environment.sh"
export PYTHONPATH="$run_dir:$PYTHONPATH" MPLCONFIGDIR="$run_dir/cache/mpl"
