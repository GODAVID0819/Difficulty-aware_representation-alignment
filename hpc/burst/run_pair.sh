#!/usr/bin/env bash
# Two-step paired functional check; synthetic images do not measure quality.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
: "${SLURM_JOB_ID:?Run inside the Burst GPU session}"
python_bin="$PFT_BURST_ENV/bin/python"
data_source=${DATA_SOURCE:-synthetic}
run_python() { "$python_bin" "$@"; }
case "$data_source" in
  synthetic) data_config=synthetic256 ;;
  imagenet)
    data_config=imagenet256_overlay
    if [[ -z "${IMAGENET_TRAIN_DIR:-}" && -z "${IMAGENET_VAL_DIR:-}" ]]; then
      export IMAGENET_TRAIN_DIR=/imagenet/train IMAGENET_VAL_DIR=/imagenet/val
      burst_image=${PFT_BURST_IMAGE:-/share/apps/images/ubuntu-22.04.sif}
      burst_imagenet=${PFT_BURST_IMAGENET:-/share/apps/datasets/imagenet}
      command -v singularity >/dev/null
      for input in "$burst_image" "$burst_imagenet/imagenet-train.sqf" "$burst_imagenet/imagenet-val.sqf"; do
        [[ -r "$input" ]] || { echo "Unreadable Burst input: $input" >&2; exit 2; }
      done
      run_python() {
        singularity exec --nv --bind "$PFT_BURST_SCRATCH:$PFT_BURST_SCRATCH" \
          --overlay "$burst_imagenet/imagenet-train.sqf:ro" \
          --overlay "$burst_imagenet/imagenet-val.sqf:ro" \
          "$burst_image" "$python_bin" "$@"
      }
    else
      : "${IMAGENET_TRAIN_DIR:?Set both ImageNet directories, or leave both unset for overlays}"
      : "${IMAGENET_VAL_DIR:?Set both ImageNet directories, or leave both unset for overlays}"
    fi
    ;;
  *) echo 'DATA_SOURCE must be synthetic or imagenet' >&2; exit 2 ;;
esac
mkdir -p "$TMPDIR" "$PFT_PROJECT_ROOT/hpc/logs"
run_python "$PFT_PROJECT_ROOT/hpc/torch/check_setup.py" --require-gpu --data-source "$data_source"
cd "$PFT_PROJECT_ROOT/patch-forcing"
failed=0
for experiment in imnet-pft-b imnet-pft-b-repa; do
  args=(
    "experiment=$experiment" "data=$data_config" autoencoder=sd_ae_hf
    "name=nyu-burst/$experiment/smoke" "slurm_id=$SLURM_JOB_ID"
    model.params.compile=false data.params.batch_size=2 data.params.val_batch_size=2
    data.params.num_workers=0 train_params.max_steps=2 train_params.val_check_interval=2
    train_params.limit_val_batches=3 trainer.params.sample_kwargs.num_steps=2
    checkpoint_params.every_n_train_steps=100000
  )
  if [[ "$data_source" == synthetic ]]; then
    args+=(data.params.validation.params.num_samples=6)
  fi
  if run_python -u train.py "${args[@]}" 2>&1 | tee "$PFT_PROJECT_ROOT/hpc/logs/burst_${SLURM_JOB_ID}_${experiment}_${data_source}.log"; then
    echo "BURST_SMOKE_PASS $experiment $data_source"
  else
    echo "BURST_SMOKE_FAIL $experiment $data_source" >&2
    failed=1
  fi
done
if [[ "$failed" != 0 ]]; then exit 1; fi
echo BURST_SMOKE_SUITE_OK
