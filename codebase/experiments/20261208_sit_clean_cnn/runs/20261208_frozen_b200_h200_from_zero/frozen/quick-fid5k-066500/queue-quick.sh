#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
exec 8>queue.lock
flock 8
[[ ! -s fid5k.json ]] || exit 0
account=torch_pr_41_courant
parts=h200_courant,h200_public
last=''; monitor=''
if [[ -s jobs.tsv ]]; then read -r last monitor < <(tail -1 jobs.tsv); fi
if [[ ${1:-submit} == monitor ]]; then
    [[ "$last" == "${2:?}" ]] || exit 0
    state=$(sacct -nXP -j "$last" -o State | head -1)
    case "$state" in
        TIMEOUT*|PREEMPTED*|NODE_FAIL*|BOOT_FAIL*|REVOKED*|"CANCELLED by 0") last='' ;;
        *) echo "Incomplete evaluation, worker $last ended in $state"; exit 1 ;;
    esac
elif [[ -n "$last" && "$monitor" != "-" ]]; then
    echo "$last $monitor"; exit 0
fi
if [[ -z "$last" ]]; then
    worker=$(sbatch --parsable --account="$account" --partition="$parts" --job-name=cnn-fid5k-66500 --output="$PWD/quick-%j.log" "$PWD/quick.sbatch")
    last=${worker%%;*}
    printf '%s\t-\n' "$last" >> jobs.tsv
fi
watch=$(sbatch --parsable --account="$account" --partition=cpu_short --dependency="afterany:$last" --time=00:05:00 --mem=1G --cpus-per-task=1 --job-name=watch-cnn-fid5k --output="$PWD/watch-%j.log" "$PWD/queue-quick.sh" monitor "$last")
printf '%s\t%s\n' "$last" "${watch%%;*}" | tee -a jobs.tsv
