#!/usr/bin/env bash
#SBATCH --partition=cpu_short
#SBATCH --time=03:59:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
set -euo pipefail
out=${1:?}
target=${2:-preview}
result="$out/comparison-5k.json"
if [[ $target == fid20k-* ]]; then
    result="$out/${target#fid20k-}/fid-20k.json"
fi
exec 9>"$out/$target.lock"
flock -n 9
[[ ! -s "$result" ]] || exit 0
export OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10 CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=2
unset PYTHONPATH
"$out/../adm/env/bin/python" "$out/preview.py" "$target"
