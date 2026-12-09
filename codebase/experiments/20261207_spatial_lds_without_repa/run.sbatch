#!/usr/bin/env bash
#SBATCH --job-name=spatial-no-repa
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:35:00
set -euo pipefail
root=${SLURM_SUBMIT_DIR:?}
scripts="$root/codebase/experiments/20261207_spatial_lds_without_repa"
export REPRO_WORK=${REPRO_WORK:-/scratch/$USER/imagenet-repro-dec05}
export PYTHONPATH="$root/codebase/src:$REPRO_WORK/deps:$root/irepa/ldm:$root/irepa:$root/hpc/torch/reproduction:$root/patch-forcing"
export TORCH_HOME="$REPRO_WORK/torch" HF_HUB_OFFLINE=1 MPLCONFIGDIR="$SPATIAL_OUT/mpl" MPLBACKEND=Agg
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
py=/scratch/$USER/miniforge3/envs/patch-forcing/bin/python
mkdir -p "$MPLCONFIGDIR"
exec 9>"$SPATIAL_OUT/worker.lock"
flock -n 9
nvidia-smi --query-gpu=name,memory.total --format=csv
"$py" "$scripts/measure.py" main sit-xl-2-without-repa --baseline-checkpoint "$SPATIAL_OUT/assets/sit-xl-2-without-repa.pt"
"$py" "$scripts/report.py" main --aligned-results "$REPRO_WORK/spatial-lds-100k"
