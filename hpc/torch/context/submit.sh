#!/usr/bin/env bash
# Run at the repository root. The afterany monitor calls this with its worker ID.
set -euo pipefail
export CONTEXT_OUT=${CONTEXT_OUT:-"$PWD/hpc/logs/pft-context-v1"}
: "${CONTEXT_ACCOUNT:?Select an associated Slurm account}"
mkdir -p "$CONTEXT_OUT"
exec 8>"$CONTEXT_OUT/submit.lock"
flock -x 8
ledger="$CONTEXT_OUT/jobs.tsv"
if [[ -s "$ledger" ]]; then
    read -r attempt worker monitor < <(tail -1 "$ledger")
    if [[ ${1:-} != "$worker" ]]; then
        echo "Registered worker $worker and monitor $monitor"
        exit 0
    fi
    # afterany may fire before sacct has the final record.
    for _ in {1..40}; do
        state=$(sacct -X -nP -j "$worker" -o JobIDRaw,State | awk -F'|' -v id="$worker" '$1==id {print $2}')
        case "$state" in
            COMPLETED|FAILED|CANCELLED*|PREEMPTED|TIMEOUT|NODE_FAIL|BOOT_FAIL|OUT_OF_MEMORY|DEADLINE|REVOKED) break ;;
        esac
        sleep 5
    done
    case "$state" in
        COMPLETED) test -s "$CONTEXT_OUT/summary.json" && exit 0 ;;
        PREEMPTED|TIMEOUT|NODE_FAIL|BOOT_FAIL|CANCELLED*|REVOKED|DEADLINE) ;;
        FAILED|OUT_OF_MEMORY) [[ "$attempt" -lt 3 ]] || exit 1 ;;
        *) echo "Cannot verify terminal state of $worker ($state)" >&2; exit 1 ;;
    esac
else
    attempt=0
fi
opts=(--parsable --account="$CONTEXT_ACCOUNT" --export=ALL --output="$CONTEXT_OUT/%x-%j.log")
worker=$(sbatch "${opts[@]}" hpc/torch/context/run.sbatch)
worker=${worker%%;*}
monitor=$(sbatch "${opts[@]}" --job-name=pft-ctx-monitor --cpus-per-task=1 --mem=1G --time=00:08:00 \
    --dependency="afterany:$worker" hpc/torch/context/submit.sh "$worker") || { scancel "$worker"; exit 1; }
monitor=${monitor%%;*}
printf '%d\t%s\t%s\n' "$((attempt+1))" "$worker" "$monitor" | tee -a "$ledger"
