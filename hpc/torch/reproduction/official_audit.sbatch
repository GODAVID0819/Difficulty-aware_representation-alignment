#!/usr/bin/env bash
#SBATCH --job-name=official-samples
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=hpc/logs/official-%j.out
set -euo pipefail
root=${SLURM_SUBMIT_DIR:?}
work=${REPRO_WORK:-/scratch/$USER/imagenet-repro-dec05}
audit="$work/official-audit"
export REPRO_WORK="$work" AUDIT_OUT="$audit/$SLURM_JOB_ID"
export HF_HUB_OFFLINE=1 TORCHINDUCTOR_CACHE_DIR="$audit/inductor" TRITON_CACHE_DIR="$audit/triton"
export PATH="/scratch/$USER/miniforge3/envs/patch-forcing/bin:$PATH"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
mkdir -p "$AUDIT_OUT/stabilityai" "$AUDIT_OUT/ldm"
ln -s "$work/assets/sd-vae-ft-ema" "$AUDIT_OUT/stabilityai/sd-vae-ft-ema"
ln -s "$work/assets" "$AUDIT_OUT/pretrained_models"
nvidia-smi --query-gpu=name,memory.total --format=csv
cd "$AUDIT_OUT/ldm"
export PYTHONPATH="$work/deps:$root/irepa/ldm"
torchrun --standalone --nproc-per-node=1 "$root/irepa/ldm/generate.py" \
    --ckpt "$work/assets/sit-xl-2-dinov2-vit-b-irepa.pt" --sample-dir "$AUDIT_OUT/sit" \
    --global-seed 0 --per-proc-batch-size 4 --num-fid-samples 4 --num-steps 250 --cfg-scale 4
cd "$AUDIT_OUT"
export PYTHONPATH="$work/deps:$audit/upstream-pft"
python "$audit/upstream-pft/scripts/sample.py" --ckpt "$work/assets/pft-b.ckpt" \
    --sample-fn-config "$audit/upstream-pft/configs/sampler/dual-loop.yaml" --num-sampling-steps 100 --cfg-scale 4
cp "$audit"/upstream-pft/steps100_*_cfg4.0_sample.png "$AUDIT_OUT/pft-official.png"
export PYTHONPATH="$work/deps:$root/irepa/ldm:$root/patch-forcing"
python "$root/hpc/torch/reproduction/official_audit.py"
