#!/usr/bin/env bash
#SBATCH --job-name=repa_long
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err

set -euo pipefail
export PFT_PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from repo root}"
cd "$PFT_PROJECT_ROOT"
export PFT_ENV_DIR="${PFT_ENV_DIR:-/scratch/hm2991/conda/envs/cv-repa-alignment}"
source hpc/torch/paths.sh
pft_set_cache_env
pft_make_cache_dirs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
mkdir -p "$MPLCONFIGDIR"
export IMAGENET_TRAIN_DIR=/imagenet/train IMAGENET_VAL_DIR=/imagenet/val
export PFT_REFERENCE_RESULTS="${PFT_REFERENCE_RESULTS:-/scratch/hm2991/torch-imagenet-alignment-669ccde/results/torch}"
run_id=${1:-${SLURM_JOB_ID:?}}
[[ "$run_id" =~ ^[0-9]+$ ]] || { echo "Expected the original numeric job ID for resume" >&2; exit 2; }
out="results/long-noise-probe-$run_id"
overlay=/projects/work/public/ml-datasets/imagenet
image=${PFT_IMAGENET_IMAGE:-/share/apps/images/ubuntu-24.04.3.sif}
source hpc/torch/cuda_keeper.sh
trap stop_cuda_keeper EXIT
start_cuda_keeper
singularity exec --nv --bind "$PFT_SCRATCH_ROOT:$PFT_SCRATCH_ROOT" \
  --overlay "$overlay/imagenet-train.sqf:ro" --overlay "$overlay/imagenet-val.sqf:ro" \
  "$image" "$PFT_ENV_DIR/bin/python" -u hpc/torch/long_noise_probe.py "$out"
