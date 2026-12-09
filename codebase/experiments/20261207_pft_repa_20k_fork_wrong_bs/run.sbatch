#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --time-min=00:45:00
set -euo pipefail
export PILOT_OUT="${1:?experiment directory}"
stage=${2:?stage}
root=$(realpath "$PILOT_OUT/../../..")
cd "$root"
export REPRO_WORK=/scratch/$USER/imagenet-repro-dec05
export TORCH_HOME="$REPRO_WORK/torch" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$root/codebase/src:$root/patch-forcing:$root/irepa:$REPRO_WORK/deps"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PILOT_OUT/$stage/mpl" XFORMERS_DISABLED=1
mkdir -p "$PILOT_OUT/$stage"
exec 9>"$PILOT_OUT/$stage/worker.lock"
flock -n 9
[[ ! -s "$PILOT_OUT/$stage/done.json" ]] || exit 0
overlays=()
for path in /scratch/"$USER"/datasets/imagenet1k/squashfs/{train,val}-*.sqfs; do
    overlays+=(--overlay "$path:ro")
done
[[ ${#overlays[@]} -eq 40 ]]
nvidia-smi --query-gpu=name,memory.total --format=csv
singularity exec --nv --bind "$root:$root,/scratch/$USER:/scratch/$USER" "${overlays[@]}" \
    /share/apps/images/ubuntu-24.04.3.sif /scratch/"$USER"/miniforge3/envs/patch-forcing/bin/python \
    "$PILOT_OUT/train.py" "$stage"
test -s "$PILOT_OUT/$stage/done.json"
