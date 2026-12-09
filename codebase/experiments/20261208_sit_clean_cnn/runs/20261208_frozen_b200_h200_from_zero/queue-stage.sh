#!/usr/bin/env bash
set -euo pipefail
phase=${1:?}
mode=${2:-submit}
case "$mode" in
    submit|handoff) cd "$(dirname "$(realpath "$0")")" ;;
    monitor) cd "${SLURM_SUBMIT_DIR:?}" ;;
    *) exit 2 ;;
esac
deps=()
case "$phase" in
    train) complete=frozen/training_done.json; name=cnn-fresh-train ;;
    fid-025000|fid-050000|fid-100000)
        complete="frozen/$phase/fid.json"; name=cnn-fresh-fid; deps+=(singleton)
        [[ -s "frozen/ema-${phase#fid-}.pt" ]] || exit 1 ;;
    *) exit 2 ;;
esac
account=torch_pr_41_courant
parts=b200_courant_short,b200_courant,h200_courant,h200_public
exec 8>stage-submit.lock
flock 8
[[ ! -s "$complete" ]] || exit 0
worker=''; watcher=''
if [[ -s jobs.tsv ]]; then
    read -r worker watcher < <(awk -v p="$phase" '$1==p {w=$2; m=$3} END {print w,m}' jobs.tsv)
fi
if [[ "$mode" == monitor ]]; then
    [[ "$worker" == "${3:?}" ]] || exit 0
    [[ -z "$(squeue -u "$USER" -h -o %A | awk -v id="$worker" '$1==id')" ]] || exit 0
    if [[ $phase == fid-100000 ]]; then
        echo "Resuming incomplete 100k FID after worker $worker"
        worker=''
    else
        state=$(sacct -XnP -j "$worker" -o State | head -1)
        case "$state" in
            TIMEOUT*|PREEMPTED*|NODE_FAIL*|BOOT_FAIL*|REVOKED*|"CANCELLED by 0") worker='' ;;
            *) echo "Incomplete stage $phase, worker $worker ended in $state"; exit 1 ;;
        esac
    fi
elif [[ -n "$worker" && "$watcher" != '-' ]]; then
    echo "$phase already submitted: $worker / $watcher"
    exit 0
fi
if [[ -z "$worker" ]]; then
    if [[ "$mode" == handoff ]]; then deps+=("afterany:${3:?}"); fi
    opts=()
    if (( ${#deps[@]} )); then dependency=$(IFS=,; echo "${deps[*]}"); opts+=(--dependency="$dependency"); fi
    worker=$(sbatch --parsable --account="$account" --partition="$parts" "${opts[@]}" --job-name="$name" \
        --output="$PWD/$phase-%j.log" "$PWD/stage.sbatch" "$phase")
    worker=${worker%%;*}
    printf '%s\t%s\t-\t%s\t%s\n' "$phase" "$worker" "$account" "$parts" >> jobs.tsv
fi
watcher=$(sbatch --parsable --account="$account" --partition=cpu_short --dependency="afterany:$worker" \
    --time=00:05:00 --mem=1G --cpus-per-task=1 --job-name="watch-$phase-cnn" --output="$PWD/watch-$phase-%j.log" \
    "$PWD/queue-stage.sh" "$phase" monitor "$worker")
printf '%s\t%s\t%s\t%s\t%s\n' "$phase" "$worker" "${watcher%%;*}" "$account" "$parts" | tee -a jobs.tsv
