#!/usr/bin/env bash
#SBATCH --job-name=pfmatch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --time-min=00:30:00
set -euo pipefail
out=${1:?experiment}
stage=${2:?stage}
world=${3:?gpu_count}
root=$(realpath "$out/../../..")
export REPRO_WORK=/scratch/$USER/imagenet-repro-dec05
py=/scratch/$USER/miniforge3/envs/patch-forcing/bin/python
export PYTHONPATH="$root/codebase/src:$root/irepa/ldm:$root/irepa:$root/patch-forcing:$REPRO_WORK/deps"
export TORCH_HOME="$REPRO_WORK/torch" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 XFORMERS_DISABLED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="/scratch/$USER/torchinductor-pfmatch"
export TRITON_CACHE_DIR="/scratch/$USER/triton-pfmatch"
export MPLCONFIGDIR="$out/$stage/mpl"
mkdir -p "$out/$stage"
exec 9>"$out/$stage/worker.lock"
flock -n 9
[[ ! -s "$out/$stage/done.json" ]] || exit 0
overlays=()
for path in /scratch/"$USER"/datasets/imagenet1k/squashfs/{train,val}-*.sqfs; do
    overlays+=(--overlay "$path:ro")
done
[[ ${#overlays[@]} -eq 40 ]]
if [[ "$stage" != warmup ]]; then
    PFT_MICRO=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["microbatch"])' "$out/warmup/launch.json")
    export PFT_MICRO
fi
if [[ -z ${SLURM_JOB_END_TIME:-} ]]; then
    end=$(scontrol show job -o "$SLURM_JOB_ID" | tr " " "\n" | sed -n 's/^EndTime=//p')
    SLURM_JOB_END_TIME=$(date -d "$end" +%s)
    export SLURM_JOB_END_TIME
fi
nvidia-smi --query-gpu=name,memory.total --format=csv
cd "$out"
set +e
singularity exec --nv --bind "$root:$root,/scratch/$USER:/scratch/$USER" "${overlays[@]}" \
 /share/apps/images/ubuntu-24.04.3.sif "$py" -m torch.distributed.run --standalone --nproc-per-node="$world" \
 "$out/train.py" "$stage"
result=$?
set -e
if [[ $result != 0 ]] && grep -Eqi 'CUDA out of memory|OutOfMemoryError: CUDA' "$out/pfmatch-$stage-$SLURM_JOB_ID.log" && [[ -e "$out/$stage/launch.json" ]]; then
    "$py" - "$out/$stage" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
n=json.loads((p/"launch.json").read_text())["microbatch"]
if n > 16:
    (p/"microbatch.txt").write_text(str(n//2))
PY
fi
exit "$result"
