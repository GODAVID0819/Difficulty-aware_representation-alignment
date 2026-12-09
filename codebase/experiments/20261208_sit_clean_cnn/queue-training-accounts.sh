#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -d frozen-zscore ]]; then
    output=frozen-zscore
    name=z06-train
    wall=06:00:00
elif [[ -d frozen ]]; then
    output=frozen
    name=cnn-fresh-train
    wall=04:00:00
else
    echo "Expected a Frozen CNN run directory at $PWD" >&2; exit 1
fi
exp=$(realpath ../..)
exec 8>training-accounts-submit.lock
flock 8
[[ ! -s "$output/training_done.json" ]] || exit 0
if [[ -s training-accounts.tsv ]]; then
    read -r first second watcher < training-accounts.tsv
    if [[ ${1:-submit} != monitor ]]; then cat training-accounts.tsv; exit 0; fi
    [[ "$first:$second" == "${2:?}" ]] || exit 0
    # This monitor runs afterany on both candidates. The completion marker above
    # takes precedence over scheduler exit codes, including a killed torchrun child.
    echo "Resuming unfinished stage after candidates $first and $second"
fi
options=()
if [[ ${1:-submit} == submit && -n ${2:-} ]]; then options+=("--dependency=$2"); fi
models='h100|h200|b200|a100|l40s'
accounts=(torch_pr_41_tandon_advanced torch_pr_41_courant)
workers=()
cleanup() {
    for worker in "${workers[@]}"; do scancel --state=PENDING "$worker" || true; done
}
trap cleanup EXIT
for account in "${accounts[@]}"; do
    job=$(sbatch --parsable --account="$account" --time="$wall" --constraint="$models" "${options[@]}" --job-name="$name" --output="$PWD/train-%j.log" "$exp/train-accounts.sbatch")
    workers+=("${job%%;*}")
done
deps="${workers[0]}:${workers[1]}"
watch=$(sbatch --parsable --account="${accounts[0]}" --partition=cpu_short --dependency="afterany:$deps" --time=00:05:00 --mem=1G --cpus-per-task=1 --job-name="watch-$name" --output="$PWD/watch-train-%j.log" "$exp/queue-training-accounts.sh" monitor "$deps")
watch=${watch%%;*}
printf '%s\t%s\t%s\n' "${workers[0]}" "${workers[1]}" "$watch" > training-accounts.tmp
mv training-accounts.tmp training-accounts.tsv
trap - EXIT
for i in 0 1; do printf 'train\t%s\t%s\t%s\t%s\n' "${workers[$i]}" "$watch" "${accounts[$i]}" "$models"; done | tee -a jobs.tsv
