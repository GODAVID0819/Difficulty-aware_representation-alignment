#!/usr/bin/env bash
#SBATCH --job-name=pft-context
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:12:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export REPRO_WORK=${REPRO_WORK:-/scratch/$USER/imagenet-repro-dec05}
export PYTHONPATH="$REPRO_WORK/deps:$PWD/irepa/ldm:$PWD/patch-forcing:$PWD/hpc/torch/reproduction"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$CONTEXT_OUT/mpl"
exec 9>"$CONTEXT_OUT/worker.lock"
flock -n 9
py="/scratch/$USER/miniforge3/envs/patch-forcing/bin/python"
"$py" hpc/torch/context/measure.py
"$py" hpc/torch/context/report.py "$CONTEXT_OUT"
