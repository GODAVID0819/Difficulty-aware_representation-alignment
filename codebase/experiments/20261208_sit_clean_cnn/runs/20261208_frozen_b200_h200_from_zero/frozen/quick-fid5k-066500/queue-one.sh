#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
exec 8>queue.lock
flock 8
[[ ! -s fid5k.json ]] || exit 0
if [[ ${1:-submit} == monitor ]]; then
    [[ "$2" == "$(paste -sd: single-workers.txt)" ]] || exit 0
    states=$(sacct -nXP -j "${2//:/,}" -o State)
    if ! grep -Eq '^((TIMEOUT|PREEMPTED|NODE_FAIL|BOOT_FAIL|REVOKED)|CANCELLED by 0)' <<< "$states"; then
        echo "Incomplete evaluation. Final worker states: $states"; exit 1
    fi
elif [[ -s single-workers.txt ]]; then
    cat single-jobs.tsv; exit 0
fi
workers=()
watch=''
cleanup() {
    for id in "${workers[@]}" "$watch"; do
        if [[ -n "$id" ]]; then scancel --state=PENDING "$id" || true; fi
    done
}
trap cleanup EXIT
for account in torch_pr_41_courant torch_pr_41_tandon_advanced; do
    worker=$(sbatch --parsable --account="$account" --job-name=cnn-5k-1gpu --output="$PWD/quick-%j.log" "$PWD/quick-one.sbatch")
    workers+=("${worker%%;*}")
done
deps=$(IFS=:; echo "${workers[*]}")
watch=$(sbatch --parsable --account=torch_pr_41_courant --partition=cpu_short --dependency="afterany:$deps" --time=00:05:00 --mem=1G --cpus-per-task=1 --job-name=watch-cnn-fid5k --output="$PWD/watch-%j.log" "$PWD/queue-one.sh" monitor "$deps")
watch=${watch%%;*}
printf '%s\n' "${workers[@]}" > single-workers.tmp
mv single-workers.tmp single-workers.txt
printf '%s\t%s\t%s\n' "${workers[0]}" "${workers[1]}" "$watch" >> single-jobs.tsv
trap - EXIT
tail -1 single-jobs.tsv
