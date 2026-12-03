#!/usr/bin/env bash
# Invoke from an sbatch allocation with one GPU. The sbatch owns account/resource flags.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
scratch=$PFT_SCRATCH_ROOT
project_root=$PFT_PROJECT_ROOT
env_dir=$PFT_ENV_DIR
experiment=${EXPERIMENT:-imnet-pft-b}
mode=${RUN_MODE:-smoke}
vae_source=${VAE_SOURCE:-hf}

case "$experiment" in
  imnet-pft-b|imnet-pft-b-repa) ;;
  *) echo "Unknown experiment: $experiment" >&2; exit 2 ;;
esac
case "$vae_source" in
  hf) vae_config=sd_ae_hf ;;
  ckpt)
    ae_ckpt=${SD_AE_CKPT:?Set SD_AE_CKPT under /scratch/hm2991}
    pft_require_scratch_path "$ae_ckpt"
    test -f "$ae_ckpt"
    vae_config=sd_ae
    ;;
  *) echo "VAE_SOURCE must be hf or ckpt" >&2; exit 2 ;;
esac
case "$mode" in
  smoke)
    data_source=${DATA_SOURCE:-synthetic}
    batch_size=${BATCH_SIZE:-2}
    val_batch_size=${VAL_BATCH_SIZE:-2}
    max_steps=${MAX_STEPS:-2}
    val_interval=${VAL_INTERVAL:-2}
    val_batches=${VAL_BATCHES:-1}
    sample_steps=${SAMPLE_STEPS:-2}
    checkpoint_interval=${CHECKPOINT_INTERVAL:-100000}
    ;;
  train)
    data_source=${DATA_SOURCE:-imagenet}
    [[ "$data_source" == imagenet ]] || { echo "Full training requires DATA_SOURCE=imagenet" >&2; exit 2; }
    batch_size=${BATCH_SIZE:?Set per-GPU BATCH_SIZE for a full run}
    val_batch_size=${VAL_BATCH_SIZE:-$batch_size}
    max_steps=${MAX_STEPS:-400000}
    val_interval=${VAL_INTERVAL:-10000}
    val_batches=${VAL_BATCHES:-40}
    sample_steps=${SAMPLE_STEPS:-50}
    checkpoint_interval=${CHECKPOINT_INTERVAL:-10000}
    ;;
  *) echo "RUN_MODE must be smoke or train" >&2; exit 2 ;;
esac
grad_accum=${GRAD_ACCUM:-1}
case "$data_source" in
  synthetic) data_config=synthetic256 ;;
  imagenet) data_config=imagenet256_overlay ;;
  *) echo "DATA_SOURCE must be synthetic or imagenet" >&2; exit 2 ;;
esac

pft_set_cache_env
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
pft_make_cache_dirs

python_bin="$env_dir/bin/python"
test -x "$python_bin"
if [[ "$data_source" == imagenet ]]; then
  export IMAGENET_TRAIN_DIR=${IMAGENET_TRAIN_DIR:-/imagenet/train}
  export IMAGENET_VAL_DIR=${IMAGENET_VAL_DIR:-/imagenet/val}
  imagenet_overlay_root=/projects/work/public/ml-datasets/imagenet
  imagenet_image=${PFT_IMAGENET_IMAGE:-/share/apps/images/ubuntu-24.04.3.sif}
  command -v singularity >/dev/null || { echo "singularity is not available" >&2; exit 2; }
  for path in "$imagenet_overlay_root/imagenet-train.sqf" \
      "$imagenet_overlay_root/imagenet-val.sqf" "$imagenet_image"; do
    [[ -r "$path" ]] || { echo "ImageNet overlay input is unreadable: $path" >&2; exit 2; }
  done
  run_python() {
    singularity exec --nv --bind "$scratch:$scratch" \
      --overlay "$imagenet_overlay_root/imagenet-train.sqf:ro" \
      --overlay "$imagenet_overlay_root/imagenet-val.sqf:ro" \
      "$imagenet_image" "$python_bin" "$@"
  }
else
  run_python() { "$python_bin" "$@"; }
fi
source "$project_root/hpc/torch/cuda_keeper.sh"
trap stop_cuda_keeper EXIT
start_cuda_keeper
run_python "$project_root/hpc/torch/check_setup.py" --require-gpu --data-source "$data_source"

cd "$project_root/patch-forcing"
args=(
  "experiment=$experiment"
  "data=$data_config"
  "autoencoder=$vae_config"
  "name=nyu-torch/$experiment/$mode"
  "data.params.batch_size=$batch_size"
  "data.params.val_batch_size=$val_batch_size"
  "train_params.accumulate_grad_batches=$grad_accum"
  "train_params.max_steps=$max_steps"
  "train_params.val_check_interval=$val_interval"
  "train_params.limit_val_batches=$val_batches"
  "trainer.params.sample_kwargs.num_steps=$sample_steps"
  "checkpoint_params.every_n_train_steps=$checkpoint_interval"
  "slurm_id=${SLURM_JOB_ID:-manual}"
)
if [[ "$vae_source" == ckpt ]]; then
  args+=("autoencoder.params.ckpt_path=$ae_ckpt")
fi
if [[ "$mode" == smoke ]]; then
  args+=("model.params.compile=false")
fi
if [[ -n "${RESUME_CKPT:-}" ]]; then
  pft_require_scratch_path "$RESUME_CKPT"
  test -f "$RESUME_CKPT"
  args+=("resume_checkpoint=$RESUME_CKPT")
fi

run_python train.py "${args[@]}"
