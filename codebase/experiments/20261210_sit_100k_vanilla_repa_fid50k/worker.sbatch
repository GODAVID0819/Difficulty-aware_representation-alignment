#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --constraint=h200|b200
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --time-min=02:00:00
set -euo pipefail
run=$PWD
root=$(realpath "$run/../../..")
ref="$root/codebase/experiments/20261208_sit_clean_cnn"
adm="$root/codebase/experiments/20261207_pft_repa_pf_matched/adm"
exec 9>"$run/worker.lock"
flock 9
(
    flock 8
    read -r worker monitor < "$run/current.jobs"
    [[ $SLURM_JOB_ID == "$worker" ]]
) 8>"$run/submit.lock"
export REPRO_WORK="/scratch/$USER/imagenet-repro-dec05"
export PYTHONPATH="$ref:$root/codebase/src:$root/irepa/ldm:$root/irepa:$root/hpc/torch/reproduction:$REPRO_WORK/deps"
export TORCH_HOME="$REPRO_WORK/torch" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$run/mpl"
py="/scratch/$USER/miniforge3/envs/patch-forcing/bin/python"
container=(singularity exec --nv --bind "$root:$root,/scratch/$USER:/scratch/$USER" /share/apps/images/ubuntu-24.04.3.sif)
nvidia-smi --query-gpu=name,memory.total --format=csv
for arm in vanilla repa; do
    out="$run/$arm"
    [[ ! -s "$out/fid.json" ]] || continue
    "${container[@]}" "$py" -m torch.distributed.run --standalone --nproc-per-node=2 \
        "$run/generate_baseline.py" "$arm" "$out"
    (
        cd "$adm"
        export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$adm" TF_CPP_MIN_LOG_LEVEL=2
        "${container[@]}" "$adm/env/bin/python" "$adm/score.py" "$out" extract 0 1
        "${container[@]}" "$adm/env/bin/python" "$ref/score_fid.py" "$out" "$adm/reference.npz"
    )
done
