#!/usr/bin/env bash
set -euo pipefail
exec 9>worker.lock
flock -n 9 || exit 1
(
    flock 8
    read -r worker monitor < current.jobs
    [[ "$worker" == "$SLURM_JOB_ID" && -n "$monitor" ]]
) 8>submit.lock
source environment.sh
py=/scratch/$USER/miniforge3/bin/python
# A missing scratch mount can make an otherwise valid environment disappear.
for delay in 2 5 10 20; do
    if [[ -x "$py" && -x "$PYTHON" ]]; then break; fi
    sleep "$delay"
done
if [[ ! -x "$py" || ! -x "$PYTHON" ]]; then
    echo "RQ2 scratch environment unavailable on ${SLURMD_NODENAME:-unknown}" >&2
    exit 75
fi
settings=$("$py" ledger.py resources)
read -r gpus cpus ram wall sig <<< "$settings"
[[ "$sig" == "$RUN_SIGNATURE" ]]
nvidia-smi --query-gpu=name,memory.total --format=csv
runner=("$PYTHON")
if (( gpus>1 )); then
    runner+=(-m torch.distributed.run --standalone --nproc-per-node="$gpus")
fi
overlays=()
for path in /scratch/"$USER"/datasets/imagenet1k/squashfs/train-?????.sqfs; do
    overlays+=(--overlay "$path:ro")
done
singularity exec --nv "${overlays[@]}" --bind "$repo_dir:$repo_dir,/scratch/$USER:/scratch/$USER" \
    /share/apps/images/ubuntu-24.04.3.sif "${runner[@]}" "$PWD/paired.py"
"$py" ledger.py check
"$py" ledger.py report
