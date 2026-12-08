#!/usr/bin/env bash
#SBATCH --job-name=repa_alignment
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=hpc/logs/%x_%A_%a.out
#SBATCH --error=hpc/logs/%x_%A_%a.err

set -euo pipefail
preview=false
if [[ "${1:-}" == --plan ]]; then preview=true; shift; fi
weighted=false
if [[ "${1:-}" == --weighted ]]; then weighted=true; shift; fi
stage=${1:-train}
previous_array=${2:-}
if (( $# > 2 )); then echo "Too many arguments" >&2; exit 2; fi
steps=100000
interval=10000
per_class=10
warmup=1000
sample_steps=50
case "$stage" in
  diagnose) ;;
  train) ;;
  smoke) steps=2; interval=2; per_class=1; warmup=0; sample_steps=2 ;;
  first-half) steps=50000 ;;
  second-half)
    [[ "$previous_array" =~ ^[0-9]+$ ]] || { echo "Pass the completed first-half array ID" >&2; exit 2; } ;;
  *) echo "Expected smoke, train, first-half or second-half" >&2; exit 2 ;;
esac
if [[ -n "$previous_array" && "$stage" != second-half ]]; then
  echo "A previous array ID is only valid for second-half" >&2
  exit 2
fi

experiments=(imnet-pft-b-repa-hard imnet-pft-b-repa-random imnet-pft-b-repa)
if "$weighted"; then
  experiments=(imnet-pft-b-repa-hard-weighted imnet-pft-b-repa-random-weighted)
fi
build_args() {
  local experiment=$1 array_id=$2
  args=(--cluster torch --experiments "$experiment" --steps "$steps"
    --validation-every "$interval" --checkpoint-every "$interval"
    --batch-size 16 --grad-accum 4 --val-batch-size 32 --workers 4
    --samples-per-class "$per_class" --sample-steps "$sample_steps"
    --selection-warmup "$warmup" --visualization-samples 64 --compare-current-ema
    --run-id "alignment-$array_id-$stage-$experiment")
  if [[ "$stage" == second-half ]]; then
    args+=(--resume-run "$PFT_PROJECT_ROOT/results/torch/alignment-$previous_array-first-half-$experiment/$experiment")
  fi
}

if "$preview"; then
  if [[ "$stage" == diagnose ]]; then echo "python hpc/torch/patch_diagnostics.py"; exit 0; fi
  PFT_PROJECT_ROOT=${PFT_PROJECT_ROOT:-$PWD}
  for experiment in "${experiments[@]}"; do
    build_args "$experiment" ARRAY_ID
    printf '%q ' python hpc/burst/run_comparison.py "${args[@]}"
    printf '\n'
  done
  exit 0
fi

export PFT_PROJECT_ROOT="${PFT_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
cd "$PFT_PROJECT_ROOT"
source hpc/torch/paths.sh
pft_set_cache_env
pft_make_cache_dirs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
mkdir -p "$MPLCONFIGDIR"
export IMAGENET_TRAIN_DIR=/imagenet/train IMAGENET_VAL_DIR=/imagenet/val
overlay_root=/projects/work/public/ml-datasets/imagenet
image=${PFT_IMAGENET_IMAGE:-/share/apps/images/ubuntu-24.04.3.sif}
python_bin="$PFT_ENV_DIR/bin/python"
[[ -x "$python_bin" ]] || { echo "Missing Torch environment: $python_bin" >&2; exit 2; }
for file in "$overlay_root/imagenet-train.sqf" "$overlay_root/imagenet-val.sqf" "$image"; do
  [[ -r "$file" ]] || { echo "Cannot read $file" >&2; exit 2; }
done
index=${SLURM_ARRAY_TASK_ID:?Expected an array task}
[[ "$index" =~ ^[012]$ ]] || { echo "Unknown alignment array index: $index" >&2; exit 2; }
if [[ "$stage" == diagnose ]]; then
  [[ "$index" == 0 ]] || { echo "Submit diagnose with --array=0" >&2; exit 2; }
  program=(hpc/torch/patch_diagnostics.py --root "${PFT_REFERENCE_RESULTS:-$PFT_PROJECT_ROOT/results/torch}"
           --array-id "${PFT_REFERENCE_ARRAY:-25881870}" --output "results/patch-diagnostics-${SLURM_JOB_ID}.csv")
else
  (( index < ${#experiments[@]} )) || { echo "Submit weighted training with --array=0-1" >&2; exit 2; }
  build_args "${experiments[$index]}" "${SLURM_ARRAY_JOB_ID:?}"
  program=(hpc/burst/run_comparison.py "${args[@]}")
fi

source hpc/torch/cuda_keeper.sh
trap stop_cuda_keeper EXIT
start_cuda_keeper

singularity exec --nv --bind "$PFT_SCRATCH_ROOT:$PFT_SCRATCH_ROOT" \
  --overlay "$overlay_root/imagenet-train.sqf:ro" --overlay "$overlay_root/imagenet-val.sqf:ro" \
  "$image" "$python_bin" -u "${program[@]}"
