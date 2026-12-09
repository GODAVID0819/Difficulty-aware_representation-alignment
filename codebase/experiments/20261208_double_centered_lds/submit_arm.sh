#!/bin/bash
# Submit an arm with one afterany monitor. Each interruption resumes the atomic checkpoint.
set -euo pipefail
if [[ $# -eq 4 ]]; then
    cd "${SLURM_SUBMIT_DIR:?}"
else
    cd "$(dirname "$(realpath "$0")")"
fi
out="$PWD/runs/20261208_native256"
mkdir -p "$out"
weight=${1:?weight}
account=${2:?account}
partitions=${3:?partitions}
exec 8>"$out/submit.lock"
flock 8
if [[ -s "$out/$weight/done.json" ]]; then
    flock -u 8
    if [[ "$weight" != fid-* ]]; then
        bash "$PWD/submit_arm.sh" "fid-$weight" "$account" "$partitions"
    fi
    exit 0
fi
previous=""
if [[ -s "$out/jobs.tsv" ]]; then
    previous=$(awk -v w="$weight" '$1==w {id=$2} END {print id}' "$out/jobs.tsv")
fi
if [[ -n "$previous" ]]; then
    [[ "$previous" == "${4:-}" ]] || exit 0
    state=$(sacct -X -nP -j "$previous" -o State | head -1)
    case "$state" in
        TIMEOUT*|PREEMPTED*|NODE_FAIL*|BOOT_FAIL*) ;;
        *) echo "Worker $previous ended in $state. Inspect worker log."; exit 1 ;;
    esac
    [[ -z "$(squeue -h -j "$previous" -o '%i' 2>/dev/null || true)" ]] || exit 0
fi
job=$(sbatch --parsable --account="$account" --partition="$partitions" --job-name="dc256-$weight" \
    --output="$out/%x-%j.log" worker.sbatch "$weight")
job=${job%%;*}
watch=$(sbatch --parsable --account="$account" --dependency="afterany:$job" --time=00:05:00 \
    --mem=1G --cpus-per-task=1 --job-name="dc256-watch-$weight" --output="$out/%x-%j.log" \
    "$PWD/submit_arm.sh" "$weight" "$account" "$partitions" "$job")
printf '%s\t%s\t%s\t%s\t%s\n' "$weight" "$job" "${watch%%;*}" "$account" "$partitions" | tee -a "$out/jobs.tsv"
