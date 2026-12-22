#!/usr/bin/env bash
set -euo pipefail
exec 9>worker.lock
flock -n 9 || exit 0
(
    flock 8
    read -r worker monitor < current.jobs
    [[ "$SLURM_JOB_ID" == "$worker" && -n "$monitor" ]]
) 8>submit.lock
source environment.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
gpus=$(/scratch/$USER/miniforge3/bin/python records.py gpus)
container=(singularity exec --nv --bind "$repo_dir:$repo_dir,/scratch/$USER:/scratch/$USER" /share/apps/images/ubuntu-24.04.3.sif)
cmd=("$PYTHON")
if ((gpus > 1)); then cmd+=(-m torch.distributed.run --standalone --nproc-per-node="$gpus"); fi
"${container[@]}" "${cmd[@]}" "$PWD/study.py"
/scratch/$USER/miniforge3/bin/python records.py check
/scratch/$USER/miniforge3/bin/python report.py
