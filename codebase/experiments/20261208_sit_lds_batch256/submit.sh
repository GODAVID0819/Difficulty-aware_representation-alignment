#!/bin/bash
# Submit an arm with one afterany monitor. Each interruption resumes the atomic checkpoint.
set -euo pipefail
if [[ $# -eq 4 ]]; then
    cd "${SLURM_SUBMIT_DIR:?}"
else
    cd "$(dirname "$(realpath "$0")")"
fi
out="$PWD/runs/20261208_batch256"
mkdir -p "$out"
weight=${1:?weight}
account=${2:?account}
partitions=${3:?partitions}
exec 8>"$out/submit.lock"
flock 8
[[ ! -f "$out/$weight/done.json" ]] || exit 0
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
job=$(sbatch --parsable --account="$account" --partition="$partitions" --job-name="batch256-$weight" \
    --output="$out/%x-%j.log" run.sbatch "$weight")
job=${job%%;*}
watch=$(sbatch --parsable --account="$account" --dependency="afterany:$job" --time=00:05:00 \
    --mem=1G --cpus-per-task=1 --job-name="batch256-watch-$weight" --output="$out/%x-%j.log" \
    "$PWD/submit.sh" "$weight" "$account" "$partitions" "$job")
printf '%s\t%s\t%s\t%s\t%s\n' "$weight" "$job" "${watch%%;*}" "$account" "$partitions" | tee -a "$out/jobs.tsv"
