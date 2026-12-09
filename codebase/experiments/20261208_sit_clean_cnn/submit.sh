#!/usr/bin/env bash
set -euo pipefail
arm=${1:?}
account=${2:?}
partitions=${3:?}
case "$arm" in frozen|trainable) ;; *) exit 2 ;; esac
if [[ $# -eq 4 ]]; then cd "${SLURM_SUBMIT_DIR:?}"; else cd "$(dirname "$(realpath "$0")")"; fi
out="$PWD/runs/20261208_imagenet100k"
mkdir -p "$out/$arm"
exec 8>"$out/submit.lock"
flock 8
[[ ! -s "$out/$arm/done.json" ]] || exit 0
previous=""
watch=""
if [[ -s "$out/jobs.tsv" ]]; then
    read -r previous watch < <(awk -v a="$arm" '$1==a {j=$2; m=$3} END {print j,m}' "$out/jobs.tsv")
fi
if [[ $# -eq 4 ]]; then
    [[ "$previous" == "$4" ]] || exit 0
    if squeue -h -u "$USER" -o '%A' | grep -Fx "$previous"; then exit 0; fi
    state=$(sacct -XnP -j "$previous" -o State | head -1)
    case "$state" in
        TIMEOUT*|PREEMPTED*|NODE_FAIL*|BOOT_FAIL*|REVOKED*|"CANCELLED by 0") ;;
        *) echo "Inspect worker $previous ($state), run remains incomplete"; exit 1 ;;
    esac
elif [[ -n "$previous" && -n "$watch" && "$watch" != "-" ]]; then
    echo "$arm already submitted: $previous / $watch"
    exit 0
fi
if [[ $# -eq 4 || -z "$previous" ]]; then
    previous=$(sbatch --parsable --account="$account" --partition="$partitions" --job-name="cnn-$arm" \
        --output="$out/%x-%j.log" "$PWD/worker.sbatch" "$arm")
    previous=${previous%%;*}
    printf '%s\t%s\t-\t%s\t%s\n' "$arm" "$previous" "$account" "$partitions" >> "$out/jobs.tsv"
fi
watch=$(sbatch --parsable --account="$account" --partition=cpu_short --dependency="afterany:$previous" \
    --time=00:05:00 --mem=1G --cpus-per-task=1 --output="$out/%x-%j.log" --job-name="watch-cnn-$arm" \
    "$PWD/submit.sh" "$arm" "$account" "$partitions" "$previous")
printf '%s\t%s\t%s\t%s\t%s\n' "$arm" "$previous" "${watch%%;*}" "$account" "$partitions" | tee -a "$out/jobs.tsv"
