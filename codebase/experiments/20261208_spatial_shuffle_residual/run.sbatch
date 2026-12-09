#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200|l40s
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
set -euo pipefail
experiment="$SLURM_SUBMIT_DIR"
root=$(realpath "$experiment/../../..")
out="$experiment/runs/20261208_ab/six"
mkdir -p "$out"
exec 9>"$out/worker.lock"
flock -n 9
[[ ! -s "$out/done.json" ]] || exit 0
export REPRO_WORK=/scratch/$USER/imagenet-repro-dec05
export TORCH_HOME="$REPRO_WORK/torch" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR="$out/mpl" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$root/codebase/src:$REPRO_WORK/deps:$root/irepa/ldm:$root/irepa:$root/hpc/torch/reproduction:$root/patch-forcing"
nvidia-smi --query-gpu=name,memory.total --format=csv
/scratch/"$USER"/miniforge3/envs/patch-forcing/bin/python "$experiment/diagnose.py" --output "$out" --template-count 128 --models "Vanilla SiT" "LDS-supervised SiT" "REPA SiT" "iREPA SiT" DINOv2 PE-Core-G
python3 "$experiment/report.py" "$out"
