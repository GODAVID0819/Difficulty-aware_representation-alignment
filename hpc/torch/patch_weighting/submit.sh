#!/usr/bin/env bash
set -euo pipefail
if [[ $# -gt 0 ]]; then cd "${SLURM_SUBMIT_DIR:?}"; fi
export PILOT_OUT=${PILOT_OUT:-"$PWD/hpc/logs/pft-patch-weighting-v1"}
: "${PILOT_ACCOUNT:?}" "${PILOT_PARTITION:?}"
mkdir -p "$PILOT_OUT"
exec 8>"$PILOT_OUT/submit.lock"
flock -x 8
ledger="$PILOT_OUT/jobs.tsv"
[[ ! -s "$PILOT_OUT/summary.json" ]] || exit 0
attempt=0
if [[ -s "$ledger" ]]; then
    read -r attempt worker monitor < <(tail -1 "$ledger")
    if [[ ${1:-} != "$worker" ]]; then
        echo "Registered worker $worker and monitor $monitor"
        exit 0
    fi
    terminal=false
    for _ in {1..50}; do
        state=$(sacct -X -nP -j "$worker" -o JobIDRaw,State | awk -F'|' -v job="$worker" '$1==job {print $2}')
        case "$state" in
            COMPLETED|FAILED|CANCELLED*|PREEMPTED|TIMEOUT|NODE_FAIL|BOOT_FAIL|OUT_OF_MEMORY|DEADLINE|REVOKED)
                terminal=true; break ;;
        esac
        sleep 5
    done
    [[ $terminal == true ]] || { echo "Cannot confirm terminal state of $worker ($state)"; exit 1; }
    live=$(squeue --me -h -o '%i')
    if grep -Fxq "$worker" <<< "$live"; then
        echo "Worker $worker still in the queue"; exit 1
    fi
    if [[ $state == FAILED || $state == OUT_OF_MEMORY || $state == COMPLETED ]]; then
        # Prevent a deterministic setup failure from consuming unbounded GPU time.
        errors=$(awk '$2=="FAILED" || $2=="OUT_OF_MEMORY" || $2=="COMPLETED" {n++} END {print n+0}' "$PILOT_OUT/history.tsv" 2>/dev/null || true)
        printf '%s\t%s\n' "$worker" "$state" >> "$PILOT_OUT/history.tsv"
        (( ${errors:-0} < 2 )) || exit 1
    fi
fi
args=(--parsable --account="$PILOT_ACCOUNT" --chdir="$PWD" --export=ALL --output="$PILOT_OUT/%x-%j.log")
worker=$(sbatch "${args[@]}" --partition="$PILOT_PARTITION" hpc/torch/patch_weighting/run.sbatch)
worker=${worker%%;*}
monitor=$(sbatch "${args[@]}" --job-name=pft-patch-watch --cpus-per-task=1 --mem=1G --time=00:08:00 \
    --dependency="afterany:$worker" hpc/torch/patch_weighting/submit.sh "$worker") || { scancel "$worker"; exit 1; }
monitor=${monitor%%;*}
printf '%d\t%s\t%s\n' "$((attempt+1))" "$worker" "$monitor" | tee -a "$ledger"
