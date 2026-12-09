#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --constraint=a100|h100|h200|l40s|b200
#SBATCH --cpus-per-task=26
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --time-min=04:00:00
set -euo pipefail
exp=$SLURM_SUBMIT_DIR
root=$(realpath "$exp/../../..")
arm=${1:?}
out="$exp/runs/20261208_imagenet100k/$arm"
exec 9>"$out/worker.lock"
flock -n 9
[[ ! -s "$out/done.json" ]] || exit 0
export REPRO_WORK=/scratch/$USER/imagenet-repro-dec05
export PYTHONPATH="$root/codebase/src:$root/irepa/ldm:$root/irepa:$root/hpc/torch/reproduction:$REPRO_WORK/deps"
export TORCH_HOME="$REPRO_WORK/torch" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export MPLCONFIGDIR="$out/mpl" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR="/scratch/$USER/torchinductor-clean-cnn" TORCHINDUCTOR_COMPILE_THREADS=1
py=/scratch/$USER/miniforge3/envs/patch-forcing/bin/python
adm="$root/codebase/experiments/20261207_pft_repa_pf_matched/adm"
overlays=()
for path in /scratch/"$USER"/datasets/imagenet1k/squashfs/train-*.sqfs; do
    overlays+=(--overlay "$path:ro")
done
container=(singularity exec --nv --bind "$root:$root,/scratch/$USER:/scratch/$USER" "${overlays[@]}" /share/apps/images/ubuntu-24.04.3.sif)
distributed=("$py" -m torch.distributed.run --standalone --nproc-per-node=2)
nvidia-smi --query-gpu=name,memory.total --format=csv
for step in 25000 50000 100000; do
    tag=$(printf '%06d' "$step")
    snapshot="$out/ema-$tag.pt"
    fid="$out/fid-$tag"
    if [[ ! -s "$snapshot" ]]; then
        "${container[@]}" "${distributed[@]}" "$exp/train.py" "$arm" "$out" "$step"
    fi
    if [[ ! -s "$fid/fid.json" ]]; then
        "${container[@]}" "${distributed[@]}" "$exp/generate_fid.py" "$snapshot" "$fid"
        (
            cd "$adm"
            export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$adm" TF_CPP_MIN_LOG_LEVEL=2
            "${container[@]}" "$adm/env/bin/python" "$adm/score.py" "$fid" extract 0 1
            "${container[@]}" "$adm/env/bin/python" "$exp/score_fid.py" "$fid" "$adm/reference.npz"
        )
    fi
done
printf '{"updates":100000,"fid_steps":[25000,50000,100000]}\n' > "$out/done.tmp"
mv "$out/done.tmp" "$out/done.json"
