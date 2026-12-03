#!/usr/bin/env bash
#SBATCH --job-name=cv_repa_full_smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err

set -euo pipefail
export PFT_PROJECT_ROOT="${PFT_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
cd "$PFT_PROJECT_ROOT"
source hpc/torch/paths.sh

# Match full training except for the 100-step run length and the first
# checkpoint/validation trigger. The same CUDA keeper is used by each run.
export RUN_MODE=train
export DATA_SOURCE=imagenet
export BATCH_SIZE="${BATCH_SIZE:-64}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-32}"
export GRAD_ACCUM="${GRAD_ACCUM:-1}"
export MAX_STEPS="${MAX_STEPS:-100}"
export VAL_INTERVAL="$MAX_STEPS"
export CHECKPOINT_INTERVAL="$MAX_STEPS"
export VAL_BATCHES="${VAL_BATCHES:-40}"
export SAMPLE_STEPS="${SAMPLE_STEPS:-50}"

printf 'FULL_SETTINGS_SMOKE batch=%s val_batch=%s steps=%s val_batches=%s sample_steps=%s grad_accum=%s\n' \
  "$BATCH_SIZE" "$VAL_BATCH_SIZE" "$MAX_STEPS" "$VAL_BATCHES" "$SAMPLE_STEPS" "$GRAD_ACCUM"

failed=0
for experiment in imnet-pft-b imnet-pft-b-repa; do
  printf 'BENCHMARK_BEGIN %s\n' "$experiment"
  start=$SECONDS
  keeper_log="$PFT_PROJECT_ROOT/hpc/logs/cuda_keeper_${SLURM_JOB_ID}_${experiment}.log"
  if EXPERIMENT="$experiment" CUDA_KEEPER_LOG="$keeper_log" bash hpc/torch/run_experiment.sh; then
    printf 'BENCHMARK_PASS %s wall_seconds=%s\n' "$experiment" "$((SECONDS - start))"
  else
    code=$?
    printf 'BENCHMARK_FAIL %s exit=%s\n' "$experiment" "$code" >&2
    failed=1
  fi
done

if [[ "$failed" -ne 0 ]]; then
  printf 'BENCHMARK_SUITE_FAIL\n' >&2
  exit 1
fi

"$PFT_ENV_DIR/bin/python" hpc/torch/summarize_benchmark.py \
  --logs-root "$PFT_PROJECT_ROOT/patch-forcing/logs" \
  --job-id "${SLURM_JOB_ID:?}" --steps "$MAX_STEPS"
printf 'BENCHMARK_SUITE_OK\n'
