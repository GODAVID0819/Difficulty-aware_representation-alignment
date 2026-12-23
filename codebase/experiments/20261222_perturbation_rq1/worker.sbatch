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
settings=$("$py" ledger.py resources)
read -r gpus cpus ram wall sig <<< "$settings"
[[ "$sig" == "$RUN_SIGNATURE" ]]
nvidia-smi --query-gpu=name,memory.total --format=csv
runner=("$PYTHON")
if (( gpus>1 )); then
    runner+=(-m torch.distributed.run --standalone --nproc-per-node="$gpus")
fi
singularity exec --nv --bind "$repo_dir:$repo_dir,/scratch/$USER:/scratch/$USER" \
    /share/apps/images/ubuntu-24.04.3.sif "${runner[@]}" "$PWD/probe.py"
"$py" ledger.py check
"$py" ledger.py report
