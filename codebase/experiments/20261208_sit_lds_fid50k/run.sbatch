#!/bin/bash
#SBATCH --job-name=sit-lds
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200|l40s
#SBATCH --cpus-per-task=6
#SBATCH --mem=56G
#SBATCH --time=12:00:00
#SBATCH --time-min=01:00:00
set -euo pipefail
experiment="$SLURM_SUBMIT_DIR"
root=$(realpath "$experiment/../../..")
out="$experiment/runs/20261208_fid50k"
weight=${1:?LDS weight}
mkdir -p "$out/$weight"
exec 9>"$out/$weight/worker.lock"
flock -n 9
[[ ! -s "$out/$weight/done.json" ]] || exit 0
export REPRO_WORK="/scratch/$USER/imagenet-repro-dec05"
export PYTHONPATH="$root/codebase/src:$root/irepa/ldm:$root/irepa:$root/hpc/torch/reproduction:$REPRO_WORK/deps"
export TORCH_HOME="$REPRO_WORK/torch"
export MPLCONFIGDIR="$out/$weight/mpl" MPLBACKEND=Agg HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
overlays=()
for path in /scratch/"$USER"/datasets/imagenet1k/squashfs/val-*.sqfs; do
    overlays+=(--overlay "$path:ro")
done
nvidia-smi --query-gpu=name,memory.total --format=csv
singularity exec --nv --bind "$root:$root,/scratch/$USER:/scratch/$USER" "${overlays[@]}" \
 /share/apps/images/ubuntu-24.04.3.sif /scratch/"$USER"/miniforge3/envs/patch-forcing/bin/python \
 "$experiment/evaluate_50k.py" "$weight"
