#!/usr/bin/env bash
set -euo pipefail
run=$PWD
exec 8>"$run/submit.lock"
flock 8
[[ ! -s "$run/vanilla/fid.json" || ! -s "$run/repa/fid.json" ]] || exit 0
active=$(squeue --me --noheader --format=%A)
if [[ -s current.jobs ]]; then
    read -r previous monitor < current.jobs
    if [[ ${1:-submit} == monitor && ${2:?} != "$previous" ]]; then exit 0; fi
    if grep -Fxq "$previous" <<< "$active"; then cat current.jobs; exit 0; fi
    if [[ ${1:-submit} != monitor ]] && grep -Fxq "$monitor" <<< "$active"; then cat current.jobs; exit 0; fi
fi
worker=$(sbatch --parsable --chdir="$run" --account=torch_pr_41_courant --job-name=sit100k-pair-fid \
    --output="$run/fid-%j.log" "$run/worker.sbatch")
worker=${worker%%;*}
watch=
trap 'scancel "$worker" ${watch:+"$watch"} || true' EXIT
watch=$(sbatch --parsable --chdir="$run" --account=torch_pr_41_tandon_advanced --partition=cpu_short \
    --dependency="afterany:$worker" --job-name=watch-sit100k-pair-fid --cpus-per-task=1 --mem=1G \
    --time=00:05:00 --output="$run/watch-%j.log" "$run/queue.sh" monitor "$worker")
watch=${watch%%;*}
printf '%s\t%s\n' "$worker" "$watch" > current.jobs.tmp
mv current.jobs.tmp current.jobs
trap - EXIT
printf '%s\t%s\n' "$worker" "$watch" | tee -a jobs.tsv
