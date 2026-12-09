#!/usr/bin/env bash
#SBATCH --job-name=pft-patch-repa
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --time-min=00:30:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root=$PWD
export REPRO_WORK=/scratch/$USER/imagenet-repro-dec05
export TORCH_HOME="$REPRO_WORK/torch" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$root/codebase/src:$root/patch-forcing:$root/irepa:$REPRO_WORK/deps"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PILOT_OUT/mpl"
export XFORMERS_DISABLED=1
exec 9>"$PILOT_OUT/worker.lock"
flock -n 9
[[ ! -s "$PILOT_OUT/summary.json" ]] || exit 0
overlays=()
for path in /scratch/"$USER"/datasets/imagenet1k/squashfs/{train,val}-*.sqfs; do
    overlays+=(--overlay "$path:ro")
done
[[ ${#overlays[@]} -eq 40 ]]
nvidia-smi --query-gpu=name,memory.total --format=csv
singularity exec --nv --bind "$root:$root,/scratch/$USER:/scratch/$USER" "${overlays[@]}" \
    /share/apps/images/ubuntu-24.04.3.sif /scratch/"$USER"/miniforge3/envs/patch-forcing/bin/python \
    "$root/hpc/torch/patch_weighting/pilot.py"
test -s "$PILOT_OUT/summary.json"
