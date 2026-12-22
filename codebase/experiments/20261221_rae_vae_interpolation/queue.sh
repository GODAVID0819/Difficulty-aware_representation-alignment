#!/usr/bin/env bash
# Run in this experiment directory. Worker and afterany monitor share the same reservation lock.
set -euo pipefail
mode=${1:?submit or monitor}
account=${2:?Slurm account}
walltime=${3:?worker walltime}
run=$PWD
[[ -s plan.json && -f study.py && -f worker.sbatch ]] || { echo "Missing plan or wrong directory" >&2; exit 2; }
py=/scratch/$USER/miniforge3/bin/python
gpus=$("$py" records.py gpus)
mkdir -p logs
exec 8>submit.lock
flock 8
if "$py" records.py check; then
    "$py" report.py
    echo "All shards verified."
    exit 0
fi
active=$(squeue --me --noheader --format=%A)
if [[ -s current.jobs ]]; then
    read -r previous monitor < current.jobs
    if [[ "$mode" == monitor && "${4:?monitored worker}" != "$previous" ]]; then exit 0; fi
    if grep -Fxq "$previous" <<< "$active"; then cat current.jobs; exit 0; fi
    if [[ "$mode" != monitor ]] && grep -Fxq "$monitor" <<< "$active"; then cat current.jobs; exit 0; fi
    if [[ "$mode" == monitor ]]; then
        state=$(sacct -n -X -P -j "$previous" --format=State | awk 'NF {print $1; exit}')
        echo "Previous worker $previous ended in ${state:-unknown}."
        case "$state" in
            FAILED*|OUT_OF_MEMORY*)
                echo "Inspect the failed worker before restarting with the same settings." >&2
                exit 1 ;;
        esac
    fi
fi
# Rechecking the account on retries avoids submitting to a revoked allocation.
shares=$(sshare --user="$USER" --noheader --parsable2 --format=Account,User,FairShare)
printf '%s\n' "$shares"
cut -d'|' -f1 <<< "$shares" | grep -Fxq "$account"
worker=$(sbatch --parsable --chdir="$run" --account="$account" --nodes=1 --ntasks=1 \
    --cpus-per-task="$((gpus * 6))" --mem="$((gpus * 48))G" \
    --gres="gpu:$gpus" --constraint='a100|h200|b200|l40s' --time="$walltime" \
    --job-name=rae-vae-paths --output="$run/logs/worker-%j.log" "$run/worker.sbatch")
worker=${worker%%;*}
watch=
trap 'scancel "$worker" ${watch:+"$watch"} || true' EXIT
watch=$(sbatch --parsable --chdir="$run" --account=torch_pr_41_tandon_advanced --partition=cpu_short \
    --dependency="afterany:$worker" --job-name=watch-rae-vae --output="$run/logs/watch-%j.log" \
    --cpus-per-task=1 --mem=1G --time=00:05:00 "$run/queue.sh" monitor "$account" "$walltime" "$worker")
watch=${watch%%;*}
printf '%s\t%s\n' "$worker" "$watch" > current.jobs.tmp
mv current.jobs.tmp current.jobs
printf '%s\t%s\t%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "$worker" "$watch" "$account" "$walltime" | tee -a jobs.tsv
trap - EXIT
