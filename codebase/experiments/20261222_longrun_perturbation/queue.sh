#!/usr/bin/env bash
# User entry: bash queue.sh submit ACCOUNT MONITOR_ACCOUNT
# One reservation per experiment. Never submit a new attempt on an unknown state.
set -euo pipefail
mode=$1
account=$2
watch_account=$3
[[ "$mode" == submit || "$mode" == monitor ]] || exit 2
if [[ "$mode" == submit ]]; then
    cd "$(dirname "$0")"
elif [[ "$mode" == monitor ]]; then
    # Slurm copies batch scripts into its spool. Use the --chdir working directory.
    [[ -s current.jobs && -f ledger.py ]]
fi
run=$PWD
py=/scratch/$USER/miniforge3/bin/python
exec 8>submit.lock
flock 8
mkdir -p logs
[[ -s plan.json ]] || { echo "Missing selected plan" >&2; exit 2; }
settings=$("$py" ledger.py resources)
read -r gpus cpus ram wall sig <<< "$settings"
if [[ "$mode" == monitor ]]; then
    [[ "$sig" == "$5" ]] || { echo "Signature changed after submission" >&2; exit 2; }
    read -r previous watch < current.jobs
    [[ "$previous" == "$4" && "$watch" == "$SLURM_JOB_ID" ]] || exit 0
fi
if "$py" ledger.py check; then
    "$py" ledger.py report
    echo "Complete. No further attempts."
    exit 0
else
    rc=$?
    [[ "$rc" == 3 ]] || exit "$rc"
fi
query() {
    local delay
    for delay in 2 6 15; do
        if "$@"; then return 0; fi
        sleep "$delay"
    done
    "$@"
}
active=$(query squeue --me --noheader --format='%A|%j')
if [[ -s current.jobs ]]; then
    read -r previous watch < current.jobs
    if grep -Eq "^($previous|$watch)\|" <<< "$active" && [[ "$mode" == submit ]]; then
        cat current.jobs
        exit 0
    fi
    if grep -Eq "^$previous\|" <<< "$active"; then exit 0; fi
    state=
    for delay in 1 3 9 27; do
        report=$(query sacct -n -X -P -j "$previous" --format=State)
        state=$(awk -F'|' 'NF {print $1; exit}' <<< "$report")
        [[ -z "$state" ]] || break
        sleep "$delay"
    done
    echo "Previous attempt $previous: $state"
    case "$state" in
        TIMEOUT*|PREEMPTED*|NODE_FAIL*|BOOT_FAIL*|REVOKED*|DEADLINE*|COMPLETED*) ;;
        CANCELLED*|FAILED*|OUT_OF_MEMORY*)
            if [[ "$mode" == monitor ]]; then
                if [[ "$state" == FAILED* ]] && grep -q '^Longrun scratch environment unavailable on ' "logs/worker-$previous.log" && [[ ! -e cache/scratch-retry ]]; then
                    # One automatic retry for a transient missing mount, never for training errors.
                    mkdir -p cache
                    touch cache/scratch-retry
                else
                    echo "Inspect explicit cancellation or application error before another run." >&2
                    exit 1
                fi
            fi ;;
        *) echo "Nonterminal or unconfirmed state. No new attempt." >&2; exit 1 ;;
    esac
fi
if grep -Eq '\|longrun-rq1$' <<< "$active"; then
    echo "A worker is already active." >&2; exit 1
fi
shares=$(query sshare --user="$USER" --noheader --parsable2 --format=Account,User,FairShare)
printf '%s\n' "$shares"
for assoc in "$account" "$watch_account"; do
    awk -F'|' -v acc="$assoc" -v u="$USER" '$1==acc && $2==u {ok=1} END {exit !ok}' <<< "$shares"
done
export RUN_SIGNATURE="$sig"
# The A100 pool repeatedly assigned a node with no accessible scratch environment.
# Resume the same one-GPU run on one of the other eligible GPU types.
worker=$(sbatch --parsable --chdir="$run" --account="$account" --nodes=1 --ntasks=1 \
    --cpus-per-task="$((gpus*cpus))" --mem="$((gpus*ram))G" --gres="gpu:$gpus" \
    --constraint='h200|b200|l40s' --time="$wall" --job-name=longrun-rq1 \
    --output="$run/logs/worker-%j.log" "$run/worker.sbatch")
worker=$(cut -d';' -f1 <<< "$worker")
[[ "$worker" =~ ^[0-9]+$ ]]
watch=
cleanup_pair() {
    scancel "$worker" || true
    if [[ "$watch" =~ ^[0-9]+$ ]]; then scancel "$watch" || true; fi
}
trap cleanup_pair EXIT
watch=$(sbatch --parsable --chdir="$run" --account="$watch_account" --partition=cpu_short \
    --dependency="afterany:$worker" --job-name=watch-longrq1 --output="$run/logs/watch-%j.log" \
    --cpus-per-task=1 --mem=2G --time=00:10:00 "$run/queue.sh" monitor "$account" "$watch_account" "$worker" "$sig")
watch=$(cut -d';' -f1 <<< "$watch")
[[ "$watch" =~ ^[0-9]+$ ]]
printf '%s\t%s\n' "$worker" "$watch" > current.jobs.tmp
mv current.jobs.tmp current.jobs
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "$worker" "$watch" "$account" "$wall" "$sig" | tee -a jobs.tsv
trap - EXIT
