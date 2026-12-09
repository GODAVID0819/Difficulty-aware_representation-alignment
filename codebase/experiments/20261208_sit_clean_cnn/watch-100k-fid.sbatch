#!/usr/bin/env bash
#SBATCH --job-name=watch-100k-fid
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
models=(20261208_frozen_b200_h200_from_zero/frozen 20261209_frozen_zscore06_restart_from_zero/frozen-zscore)
while (( ${#models[@]} )); do
    waiting=()
    for model in "${models[@]}"; do
        if [[ -s "$model/ema-100000.pt" ]]; then
            bash "${model%/*}/queue-stage.sh" fid-100000
            echo "$model 100k FID dispatched or already registered"
        else
            waiting+=("$model")
        fi
    done
    models=("${waiting[@]}")
    if (( ${#models[@]} && SECONDS >= 13800 )); then
        next=$(sbatch --parsable --account="$SLURM_JOB_ACCOUNT" --dependency="afterany:$SLURM_JOB_ID" \
            --output="$PWD/watch-100k-fid-%j.log" ../watch-100k-fid.sbatch)
        printf '%s\n' "$next" >> watch-100k-fid.job
        exit 0
    fi
    if (( ${#models[@]} )); then sleep 60; fi
done
