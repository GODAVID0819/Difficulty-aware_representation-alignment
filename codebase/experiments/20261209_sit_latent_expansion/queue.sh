#!/usr/bin/env bash
set -euo pipefail
phase=${1:?}
mode=${2:-submit}
run=$PWD
exp=$(realpath ../..)
arm=${run##*/20261209_}
case "$arm" in orthogonal|mlp) ;; *) exit 2 ;; esac
case "$phase" in
    train) done_file=training_done.json ;;
    fid-100000) done_file=fid-100000/fid.json; test -s ema-100000.pt ;;
    *) exit 2 ;;
esac
exec 8>"$phase-submit.lock"
flock 8
[[ ! -s $done_file ]] || exit 0
if [[ -s "$phase.candidates" ]]; then
    read -r first second watcher < "$phase.candidates"
    if [[ $mode != monitor ]]; then cat "$phase.candidates"; exit 0; fi
    [[ "$first:$second" == "${3:?}" ]] || exit 0
    # This monitor runs afterany on both candidates. The completion marker above
    # takes precedence over scheduler exit codes, including a killed torchrun child.
    echo "Resuming unfinished stage after candidates $first and $second"
fi
workers=()
accounts=(torch_pr_41_tandon_advanced torch_pr_41_courant)
constraints=('h100|h200|b200|a100|l40s' 'h100|h200|b200|a100|l40s')
if [[ $phase == fid-100000 ]]; then constraints=('h100|h200' 'h200|b200'); fi
trap 'for id in "${workers[@]}"; do scancel "$id" || true; done' EXIT
for i in 0 1; do
    id=$(sbatch --parsable --chdir="$run" --account="${accounts[$i]}" --constraint="${constraints[$i]}" \
        --job-name="lat-$arm-$phase" --output="$run/$phase-%j.log" "$exp/worker.sbatch" "$phase" "$arm")
    workers+=("${id%%;*}")
done
pair="${workers[0]}:${workers[1]}"
watch=$(sbatch --parsable --chdir="$run" --account="${accounts[0]}" --partition=cpu_short --dependency="afterany:$pair" \
    --cpus-per-task=1 --mem=1G --time=00:05:00 --job-name="watch-lat-$arm-$phase" \
    --output="$run/watch-$phase-%j.log" "$exp/queue.sh" "$phase" monitor "$pair")
printf '%s\t%s\t%s\n' "${workers[0]}" "${workers[1]}" "${watch%%;*}" > "$phase.candidates.tmp"
mv "$phase.candidates.tmp" "$phase.candidates"
trap - EXIT
for i in 0 1; do
    printf '%s\t%s\t%s\t%s\t%s\n' "$phase" "${workers[$i]}" "${watch%%;*}" "${accounts[$i]}" "${constraints[$i]}"
done | tee -a jobs.tsv
