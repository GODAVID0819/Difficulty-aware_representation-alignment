#!/bin/bash
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
out="$PWD/runs/20261208_native256"
report="$out/probe/done.json"
if [[ ! -s "$report" ]]; then
    # A preempted probe's own monitor has already submitted its replacement.
    read -r worker monitor < <(awk '$1=="probe"{w=$2;m=$3}END{print w,m}' "$out/jobs.tsv")
    if [[ "$worker" != "$1" ]]; then
        sbatch --parsable --account=torch_pr_41_courant --dependency="afterany:$monitor" \
            --output="$out/launch-%j.log" "$PWD/launch_after_probe.sh" "$worker" >> "$out/launch_jobs.txt"
        exit 0
    fi
    echo "Probe $worker ended without a report. Check its Slurm log."
    exit 1
fi
/scratch/"$USER"/miniforge3/envs/patch-forcing/bin/python -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r); sys.exit(0 if r["success"] and r["batch"] == 256 else 1)' "$report"
for weight in 0 0.01 0.05 0.2; do
    bash "$PWD/submit_arm.sh" "$weight" torch_pr_41_courant h200_courant
done
