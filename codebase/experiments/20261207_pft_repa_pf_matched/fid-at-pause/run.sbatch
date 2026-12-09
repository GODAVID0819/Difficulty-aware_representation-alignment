#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --time-min=00:30:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
set -euo pipefail
out=${1:?}
arm=${2:?}
expt=$(dirname "$out")
root=$(realpath "$expt/../../..")
mkdir -p "$out/$arm"
exec 9>"$out/$arm/worker.lock"
flock -n 9
[[ ! -f "$out/$arm/fid.json" ]] || exit 0
export REPRO_WORK=/scratch/$USER/imagenet-repro-dec05
export PYTHONPATH="$expt:$root/codebase/src:$root/irepa/ldm:$root/irepa:$root/patch-forcing:$REPRO_WORK/deps"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$out/$arm/mpl"
py=/scratch/$USER/miniforge3/envs/patch-forcing/bin/python
"$py" "$out/sample.py" "$arm"
cd "$expt/adm"
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=2
env/bin/python score.py "$out/$arm" extract 0 1
env/bin/python score.py "$out/$arm" score
