#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:15:00
set -euo pipefail
experiment="$SLURM_SUBMIT_DIR"
root=$(realpath "$experiment/../../..")
export PROBE_OUT="$experiment/runs/20261208_native256/probe"
mkdir -p "$PROBE_OUT"
exec 9>"$PROBE_OUT/worker.lock"
flock -n 9
[[ ! -s "$PROBE_OUT/done.json" ]] || exit 0
export REPRO_WORK=/scratch/$USER/imagenet-repro-dec05
export TORCH_HOME="$REPRO_WORK/torch" MPLCONFIGDIR="$PROBE_OUT/mpl" MPLBACKEND=Agg
export PYTHONPATH="$root/codebase/src:$root/irepa/ldm:$root/irepa:$root/hpc/torch/reproduction:$REPRO_WORK/deps"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
/scratch/"$USER"/miniforge3/envs/patch-forcing/bin/python "$experiment/batch_probe.py"
