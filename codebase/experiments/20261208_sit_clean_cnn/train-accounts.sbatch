#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --constraint=h100|h200|b200|a100|l40s
#SBATCH --cpus-per-task=26
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --time-min=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec 9>training-accounts-worker.lock
flock -n 9 || exit 0
(
    flock 8
    read -r tandon courant watcher < training-accounts.tsv
    case "$SLURM_JOB_ID" in
        "$tandon") peer=$courant ;;
        "$courant") peer=$tandon ;;
        *) exit 1 ;;
    esac
    scancel --state=PENDING "$peer" || true
) 8>training-accounts-submit.lock
# Keep the original trainer, checkpoint and independent milestone FID workflow.
bash ./stage.sbatch train
