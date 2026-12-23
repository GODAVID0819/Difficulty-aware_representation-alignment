#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h200|b200|l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:35:00
set -euo pipefail
exec 8<>submit.lock
flock 8
read -r worker monitor < current.jobs
[[ "$worker" == "$SLURM_JOB_ID" && "$monitor" =~ ^[0-9]+$ ]]
flock -u 8
exec 9>worker.lock
flock -n 9
[[ ! -s done.json ]] || exit 0
[[ "$(basename "$PWD")" == "$1" ]]
experiment=$(realpath ../..)
root=$(realpath "$experiment/../../..")
export REPRO_WORK="/scratch/$USER/imagenet-repro-dec05"
export PYTHONPATH="$root/codebase/src:$REPRO_WORK/deps:$root/irepa/ldm:$root/irepa:$root/hpc/torch/reproduction:$root/patch-forcing"
export HF_HUB_OFFLINE=1 MPLCONFIGDIR="$PWD/mpl" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
/scratch/"$USER"/miniforge3/envs/patch-forcing/bin/python -u "$experiment/measure.py" "$1"
test -s done.json
