#!/usr/bin/env bash
#SBATCH --job-name=spatial-lds
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=06:00:00
set -euo pipefail
root=${SLURM_SUBMIT_DIR:?}
scripts="$root/hpc/torch/spatial"
export REPRO_WORK=${REPRO_WORK:-/scratch/$USER/imagenet-repro-dec05}
export PYTHONPATH="$root/codebase/src:$REPRO_WORK/deps:$root/irepa/ldm:$root/irepa:$root/hpc/torch/reproduction:$root/patch-forcing"
export TORCH_HOME="$REPRO_WORK/torch" HF_HUB_OFFLINE=1 MPLCONFIGDIR="$SPATIAL_OUT/mpl" MPLBACKEND=Agg
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
py=/scratch/$USER/miniforge3/envs/patch-forcing/bin/python
mkdir -p "$MPLCONFIGDIR"
exec 9>"$SPATIAL_OUT/worker.lock"
flock -n 9
nvidia-smi --query-gpu=name,memory.total --format=csv
"$py" "$scripts/measure.py" teachers
for phase in pilot main; do
    for encoder in dinov2-vit-b pe-vit-g; do
        for method in repa irepa; do
            "$py" "$scripts/measure.py" "$phase" "sit-xl-2-$encoder-$method"
        done
    done
    "$py" "$scripts/report.py" "$phase"
done
