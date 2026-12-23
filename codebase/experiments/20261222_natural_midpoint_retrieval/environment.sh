# Reuse the same checkpoints, statistics and image transformations as the interpolation run.
retrieval_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$retrieval_dir/../20261221_rae_vae_interpolation/environment.sh"
export MPLCONFIGDIR="$retrieval_dir/cache/mpl"
