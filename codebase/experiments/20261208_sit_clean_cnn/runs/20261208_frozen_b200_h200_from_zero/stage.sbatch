#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --constraint=b200|h200
#SBATCH --cpus-per-task=26
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --time-min=04:00:00
set -euo pipefail
run=${SLURM_SUBMIT_DIR:?}
cd "$run"
exp=$(realpath "$run/../..")
root=$(realpath "$exp/../../..")
out="$run/frozen"
phase=${1:?}
exec 9>"$out/$phase.lock"
flock -n 9
export REPRO_WORK=/scratch/$USER/imagenet-repro-dec05
export PYTHONPATH="$root/codebase/src:$root/irepa/ldm:$root/irepa:$root/hpc/torch/reproduction:$REPRO_WORK/deps"
export TORCH_HOME="$REPRO_WORK/torch" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export MPLCONFIGDIR="$out/mpl" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR="/scratch/$USER/torchinductor-clean-cnn" TORCHINDUCTOR_COMPILE_THREADS=1
py=/scratch/$USER/miniforge3/envs/patch-forcing/bin/python
mounts=(--bind "$root:$root,/scratch/$USER:/scratch/$USER")
if [[ $phase == train ]]; then
    for path in /scratch/"$USER"/datasets/imagenet1k/squashfs/train-*.sqfs; do
        mounts+=(--overlay "$path:ro")
    done
fi
container=(singularity exec --nv "${mounts[@]}" /share/apps/images/ubuntu-24.04.3.sif)
distributed=("$py" -m torch.distributed.run --standalone --nproc-per-node=2)
nvidia-smi --query-gpu=name,memory.total --format=csv
if [[ $phase == train ]]; then
    for step in 25000 50000 100000; do
        tag=$(printf '%06d' "$step")
        if [[ ! -s "$out/ema-$tag.pt" ]]; then
            "${container[@]}" "${distributed[@]}" "$exp/train.py" frozen "$out" "$step"
        fi
        bash "$run/queue-stage.sh" "fid-$tag"
    done
    printf '{"updates":100000}\n' > "$out/training.partial"
    mv "$out/training.partial" "$out/training_done.json"
else
    tag=${phase#fid-}
    fid="$out/$phase"
    adm="$root/codebase/experiments/20261207_pft_repa_pf_matched/adm"
    if [[ ! -s "$fid/fid.json" ]]; then
        if [[ $tag == 100000 ]]; then
            "${container[@]}" "${distributed[@]}" "$exp/generate_irepa_100k.py" "$out/ema-$tag.pt" "$fid"
        else
            batch=256
            if [[ $tag == 025000 ]]; then batch=16; fi
            "${container[@]}" "${distributed[@]}" "$exp/generate_fid.py" "$out/ema-$tag.pt" "$fid" --sample-batch "$batch"
        fi
        (
            cd "$adm"
            export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$adm" TF_CPP_MIN_LOG_LEVEL=2
            "${container[@]}" "$adm/env/bin/python" "$adm/score.py" "$fid" extract 0 1
            "${container[@]}" "$adm/env/bin/python" "$exp/score_fid.py" "$fid" "$adm/reference.npz"
        )
    fi
fi
(
    flock 8
    for path in "$out/training_done.json" "$out"/fid-{025000,050000,100000}/fid.json; do
        [[ -s $path ]] || exit 0
    done
    printf '{"updates":100000,"fid_steps":[25000,50000,100000]}\n' > "$out/done.tmp"
    mv "$out/done.tmp" "$out/done.json"
) 8>"$out/completion.lock"
