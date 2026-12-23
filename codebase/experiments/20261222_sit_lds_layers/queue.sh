#!/usr/bin/env bash
# Run as: bash queue.sh submit GPU_ACCOUNT CPU_ACCOUNT {fixed|trajectory|trajectory_online}
set -euo pipefail
mode=${1:?submit or monitor}
account=${2:?GPU account}
watch_account=${3:?CPU account}
protocol=${4:?Specify the approved protocol}
case "$protocol" in fixed|trajectory|trajectory_online) ;; *) exit 2 ;; esac
if [[ $mode == submit ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p "runs/$protocol"
    cd "runs/$protocol"
elif [[ $mode != monitor ]]; then
    exit 2
fi
scripts="$(realpath ../..)"
[[ "$(basename "$PWD")" == "$protocol" && -f "$scripts/measure.py" ]]
exec 8>submit.lock
flock 8
mkdir -p logs
if [[ $mode == monitor ]]; then
    read -r previous watch < current.jobs
    [[ $previous == "$5" && $watch == "$SLURM_JOB_ID" ]] || exit 0
fi
[[ ! -s done.json ]] || { echo "Layer measurement complete"; exit 0; }

active=$(squeue --me -h -o '%A|%j')
if [[ -s current.jobs ]]; then
    read -r previous watch < current.jobs
    if grep -q "^$previous|" <<< "$active" ||
        { [[ $mode == submit ]] && grep -q "^$watch|" <<< "$active"; }; then
        cat current.jobs
        exit 0
    fi
    state=
    for delay in 1 2 4 8 16; do
        states=$(sacct -nXP -j "$previous" --format=State)
        state=$(awk 'NF {print $1;exit}' <<< "$states")
        [[ -n $state ]] && break
        sleep "$delay"
    done
    echo "Previous worker $previous $state"
    case "$state" in
        PREEMPTED*|NODE_FAIL*|TIMEOUT*|BOOT_FAIL*|REVOKED*|DEADLINE*|COMPLETED*) ;;
        FAILED*|OUT_OF_MEMORY*|CANCELLED*) [[ $mode == submit ]] || exit 1 ;;
        *) echo "Cannot confirm terminal worker state"; exit 1 ;;
    esac
fi
if grep -q '|sit-lds-layers$' <<< "$active"; then
    echo "An LDS worker is already queued"
    exit 0
fi
shares=$(sshare -u "$USER" -nP -o Account,User,FairShare)
for a in "$account" "$watch_account"; do
    awk -F'|' -v a="$a" -v u="$USER" '$1==a && $2==u {found=1} END {exit !found}' <<< "$shares"
done
# The worker waits on submit.lock until the monitor and both IDs are recorded.
worker=$(sbatch --parsable --account="$account" --chdir="$PWD" --job-name=sit-lds-layers \
                --output="$PWD/logs/worker-%j.log" "$scripts/worker.sbatch" "$protocol")
worker=${worker%%;*}
[[ $worker =~ ^[0-9]+$ ]]
trap 'scancel "$worker" || true' EXIT
watch=$(sbatch --parsable --chdir="$PWD" --dependency="afterany:$worker" --partition=cpu_short \
               --account="$watch_account" --job-name=watch-lds-layers --time=00:05:00 \
               --cpus-per-task=1 --mem=1G --output="$PWD/logs/monitor-%j.log" \
               "$scripts/queue.sh" monitor "$account" "$watch_account" "$protocol" "$worker")
watch=${watch%%;*}
[[ $watch =~ ^[0-9]+$ ]]
printf '%s\t%s\n' "$worker" "$watch" > current.jobs.tmp
mv current.jobs.tmp current.jobs
printf '%s\t%s\t%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "$worker" "$watch" "$account" "$watch_account" | tee -a jobs.tsv
trap - EXIT
