#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --time=00:12:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
set -euo pipefail
experiment="$SLURM_SUBMIT_DIR"
root=$(realpath "$experiment/../../..")
export BENCH_OUT="$experiment/runs/20261208_batch256/test"
mkdir -p "$BENCH_OUT"
exec 9>"$BENCH_OUT/worker.lock"
flock -n 9
[[ ! -s "$BENCH_OUT/done.json" ]] || exit 0
export REPRO_WORK=/scratch/$USER/imagenet-repro-dec05
export TORCH_HOME="$REPRO_WORK/torch" MPLCONFIGDIR="$BENCH_OUT/mpl" MPLBACKEND=Agg
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$root/codebase/src:$root/irepa/ldm:$root/irepa:$root/hpc/torch/reproduction:$REPRO_WORK/deps"
nvidia-smi --query-gpu=name,memory.total --format=csv
singularity exec --nv --bind "$root:$root,/scratch/$USER:/scratch/$USER" /share/apps/images/ubuntu-24.04.3.sif \
 /scratch/"$USER"/miniforge3/envs/patch-forcing/bin/python "$experiment/benchmark.py"
