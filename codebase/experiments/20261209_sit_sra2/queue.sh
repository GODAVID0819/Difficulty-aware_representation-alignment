#!/usr/bin/env bash
set -euo pipefail
phase=${1:?}
mode=${2:-submit}
run=$PWD
case "$phase" in
    train) done_file=training_done.json; constraint='l40s|a100|h200|b200' ;;
    fid-100000) done_file=fid-100000/fid.json; constraint='h200|b200'; test -s ema-100000.pt ;;
    *) exit 2 ;;
esac
exec 8>"$phase-submit.lock"
flock 8
[[ ! -s $done_file ]] || exit 0
active=$(squeue --me --noheader --format=%A)
if [[ -s "$phase.jobs" ]]; then
    read -r previous monitor < "$phase.jobs"
    if [[ $mode == monitor && ${3:?} != "$previous" ]]; then exit 0; fi
    if grep -Fxq "$previous" <<< "$active"; then cat "$phase.jobs"; exit 0; fi
    if [[ $mode != monitor ]] && grep -Fxq "$monitor" <<< "$active"; then cat "$phase.jobs"; exit 0; fi
fi
# The worker waits on the registration lock. Roll back only this new submission
# if Slurm fails to register its monitor.
worker=$(sbatch --parsable --chdir="$run" --account=torch_pr_41_courant --constraint="$constraint" \
    --job-name="sra2-$phase" --output="$run/$phase-%j.log" "$run/worker.sbatch" "$phase")
worker=${worker%%;*}
trap 'scancel "$worker"' EXIT
watch=$(sbatch --parsable --chdir="$run" --account=torch_pr_41_tandon_advanced --partition=cpu_short \
    --dependency="afterany:$worker" --cpus-per-task=1 --mem=1G --time=00:05:00 \
    --job-name="watch-sra2-$phase" --output="$run/watch-$phase-%j.log" "$run/queue.sh" "$phase" monitor "$worker")
watch=${watch%%;*}
printf '%s\t%s\n' "$worker" "$watch" > "$phase.jobs.tmp"
mv "$phase.jobs.tmp" "$phase.jobs"
trap - EXIT
printf '%s\t%s\t%s\t%s\t%s\n' "$phase" "$worker" "$watch" torch_pr_41_courant "$constraint" | tee -a jobs.tsv
