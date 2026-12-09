#!/usr/bin/env bash
#SBATCH --job-name=imagenet-repro
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=hpc/logs/repro-%j.out
set -euo pipefail
root=${SLURM_SUBMIT_DIR:?}
export REPRO_WORK=${REPRO_WORK:-/scratch/$USER/imagenet-repro-dec05}
work=$REPRO_WORK
py=${REPRO_PYTHON:-/scratch/$USER/miniforge3/envs/patch-forcing/bin/python}
export PYTHONPATH="$work/deps:$root/irepa/ldm:$root/patch-forcing"
export TORCH_HOME="$work/torch" HF_HOME="$work/hf" WANDB_MODE=offline WANDB_DIR="$work" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export IMAGENET_TRAIN_DIR="$work/data/imagenet/train" IMAGENET_VAL_DIR="$work/data/imagenet/val"
mkdir -p "$work/ldm" "$work/torch/hub/checkpoints" "$work/results"
ln -sfn "$work/assets" "$work/pretrained_models"
ln -sfn "$root/patch-forcing/runs/20261101_pft_repa_preparation/assets/dinov2" "$work/torch/hub/facebookresearch_dinov2_main"
ln -sfn "$work/assets/dinov2_vitb14_pretrain.pth" "$work/torch/hub/checkpoints/"
ln -sfn "$root/patch-forcing/runs/20261031_pft_b_pilot/cache/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth" "$work/torch/hub/checkpoints/"
nvidia-smi --query-gpu=name,memory.total --format=csv
case "${1:?mode}" in
    latents) "$py" "$root/hpc/torch/reproduction/latents.py" ;;
    pf-train)
        cd "$work"
        for exp in imnet-pft-b imnet-dit-b_lognorm; do
            "$py" "$root/patch-forcing/train.py" "experiment=$exp" data=imagenet256_overlay autoencoder=sd_ae_hf "autoencoder.params.model_name=$work/assets/sd-vae-ft-ema" "name=repro/$exp" "slurm_id=$SLURM_JOB_ID" model.params.compile=false data.params.batch_size=16 data.params.val_batch_size=16 data.params.num_workers=4 train_params.max_steps=100 train_params.val_check_interval=100 train_params.limit_val_batches=3 trainer.params.sample_kwargs.num_steps=8 checkpoint_params.every_n_train_steps=100
        done ;;
    irepa-train)
        cd "$work/ldm"
        for encoder in dinov2-vit-b mocov3-vit-b; do
            for method in irepa repa; do
                # MoCo's upstream loader resolves weights against its source directory.
                "$py" -c 'import os, pathlib, vision_encoder, train; vision_encoder.PRETRAINED_DIR=pathlib.Path(os.environ["REPRO_WORK"])/"assets"; train.main(train.parse_args())' \
                    --config "$root/irepa/ldm/configs/$method.yaml" --model SiT-B/2 --encoder-depth 4 --enc-type "$encoder" --proj-kwargs-kernel-size 3 --data-dir "$work/data" --output-dir "$work/training" --exp-name "$encoder-$method-$SLURM_JOB_ID" --batch-size 16 --num-workers 4 --n-samples 4 --max-train-steps 100 --checkpointing-steps 100 --mixed-precision bf16 --allow-tf32 --no-compile
            done
        done ;;
    train-val) "$py" "$root/hpc/torch/reproduction/validate_training.py" ;;
    pft-10k) "$py" "$root/hpc/torch/reproduction/pft_fid.py" ;;
    eval) cd "$work"; "$py" "$root/hpc/torch/reproduction/evaluate.py" "${2:?experiment}" ;;
    *) exit 2 ;;
esac
