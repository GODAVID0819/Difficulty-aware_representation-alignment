#!/usr/bin/env bash
#SBATCH --job-name=imagenet-cpu-pilot
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=hpc/logs/repro-%j.out
set -euo pipefail
root=${SLURM_SUBMIT_DIR:-$PWD}
export REPRO_WORK=${REPRO_WORK:-/scratch/$USER/imagenet-repro-dec05}
export PYTHONPATH="$REPRO_WORK/deps:$root/irepa/ldm:$root/patch-forcing"
export TORCH_HOME="$REPRO_WORK/torch"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=1
py=/scratch/$USER/miniforge3/envs/patch-forcing/bin/python
mkdir -p "$TORCH_HOME/hub/checkpoints"
ln -sfn "$root/patch-forcing/runs/20261101_pft_repa_preparation/assets/dinov2" "$TORCH_HOME/hub/facebookresearch_dinov2_main"
ln -sfn "$REPRO_WORK/assets/dinov2_vitb14_pretrain.pth" "$TORCH_HOME/hub/checkpoints/"
ln -sfn "$root/patch-forcing/runs/20261031_pft_b_pilot/cache/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth" "$TORCH_HOME/hub/checkpoints/"
if [[ $# -eq 0 ]]; then set -- pft dinov2-vit-b mocov3-vit-b; fi
for model in "$@"; do
    "$py" "$root/hpc/torch/reproduction/train_probe.py" "$model"
done
