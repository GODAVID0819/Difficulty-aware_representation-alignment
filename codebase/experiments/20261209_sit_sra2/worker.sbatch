#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --constraint=h100|h200|b200|a100|l40s
#SBATCH --cpus-per-task=26
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --time-min=04:00:00
set -euo pipefail
run=$PWD
cd "$run"
exp=$run
root=$(realpath "$exp/../../..")
out=$run
reference=$(realpath "$exp/../20261208_sit_clean_cnn")
phase=${1:?}
exec 9>"$out/$phase.lock"
flock -n 9 || exit 0
# Submission holds this lock until the restart monitor is registered.
(
    flock 8
    read -r registered_worker registered_monitor < "$phase.jobs"
    [[ "$SLURM_JOB_ID" == "$registered_worker" ]]
) 8>"$phase-submit.lock"
export REPRO_WORK=/scratch/$USER/imagenet-repro-dec05
export PYTHONPATH="$reference:$exp/../20261209_sit_latent_expansion:$root/codebase/src:$root/irepa/ldm:$root/irepa:$root/hpc/torch/reproduction:$REPRO_WORK/deps"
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
            "${container[@]}" "${distributed[@]}" "$exp/train_sra2.py" "$out" "$step"
        fi
    done
    bash "$exp/queue.sh" fid-100000 submit
    printf '{"updates":100000}\n' > "$out/training.partial"
    mv "$out/training.partial" "$out/training_done.json"
else
    tag=${phase#fid-}
    fid="$out/$phase"
    adm="$root/codebase/experiments/20261207_pft_repa_pf_matched/adm"
    if [[ ! -s "$fid/fid.json" ]]; then
        "${container[@]}" "${distributed[@]}" "$exp/generate_sra2.py" "$out/ema-$tag.pt" "$fid"
        (
            cd "$adm"
            export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$adm" TF_CPP_MIN_LOG_LEVEL=2
            "${container[@]}" "$adm/env/bin/python" "$adm/score.py" "$fid" extract 0 1
            "${container[@]}" "$adm/env/bin/python" "$reference/score_fid.py" "$fid" "$adm/reference.npz"
        )
    fi
fi
(
    flock 8
    for path in "$out/training_done.json" "$out/fid-100000/fid.json"; do
        [[ -s $path ]] || exit 0
    done
    printf '{"updates":100000,"fid_steps":[100000]}\n' > "$out/done.tmp"
    mv "$out/done.tmp" "$out/done.json"
) 8>"$out/completion.lock"
