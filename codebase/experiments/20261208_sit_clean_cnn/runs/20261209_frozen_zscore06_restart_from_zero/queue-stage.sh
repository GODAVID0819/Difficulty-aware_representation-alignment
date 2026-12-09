#!/usr/bin/env bash
set -euo pipefail
phase=${1:?}
case ${2:-submit} in
    submit) cd "$(dirname "$(realpath "$0")")" ;;
    monitor) cd "${SLURM_SUBMIT_DIR:?}" ;;
    *) exit 2 ;;
esac
case $phase in
    train) done_file=frozen-zscore/training_done.json ;;
    fid-100000) done_file=frozen-zscore/fid-100000/fid.json; test -s frozen-zscore/ema-100000.pt ;;
    *) exit 2 ;;
esac
exec 8>stage-submit.lock
flock 8
[[ ! -s "$done_file" ]] || exit 0
if [[ -s "$phase.candidates" ]]; then
    read -r first second watcher < "$phase.candidates"
    if [[ ${2:-submit} != monitor ]]; then cat "$phase.candidates"; exit 0; fi
    [[ "$first:$second" == "${3:?}" ]] || exit 0
    # This monitor runs afterany on both candidates. The completion marker above
    # takes precedence over scheduler exit codes, including a killed torchrun child.
    echo "Resuming unfinished stage after candidates $first and $second"
fi
workers=()
cleanup() {
    for id in "${workers[@]}"; do scancel --state=PENDING "$id" || true; done
}
trap cleanup EXIT
accounts=(torch_pr_41_tandon_advanced torch_pr_41_courant)
for account in "${accounts[@]}"; do
    opts=(--constraint="h100|h200")
    if [[ "$account" == torch_pr_41_courant ]]; then
        opts=(--constraint=b200 --partition=b200_courant_short,b200_courant)
    fi
    if [[ "$phase" == train && "${2:-submit}" == submit && -n "${3:-}" ]]; then
        opts+=(--dependency="after:$3")
    fi
    id=$(sbatch --parsable "${opts[@]}" --account="$account" --job-name="z06-$phase" --output="$PWD/$phase-%j.log" "$PWD/stage-accounts.sbatch" "$phase")
    workers+=("${id%%;*}")
done
deps="${workers[0]}:${workers[1]}"
watch=$(sbatch --parsable --account="${accounts[0]}" --partition=cpu_short --dependency="afterany:$deps" --time=00:05:00 --mem=1G --cpus-per-task=1 --job-name="watch-z06-$phase" --output="$PWD/watch-$phase-%j.log" "$PWD/queue-stage.sh" "$phase" monitor "$deps")
watch=${watch%%;*}
printf '%s\t%s\t%s\n' "${workers[0]}" "${workers[1]}" "$watch" > "$phase.candidates.tmp"
mv "$phase.candidates.tmp" "$phase.candidates"
trap - EXIT
gpu_options=('h100|h200' b200)
for i in 0 1; do printf '%s\t%s\t%s\t%s\t%s\n' "$phase" "${workers[$i]}" "$watch" "${accounts[$i]}" "${gpu_options[$i]}"; done | tee -a jobs.tsv
