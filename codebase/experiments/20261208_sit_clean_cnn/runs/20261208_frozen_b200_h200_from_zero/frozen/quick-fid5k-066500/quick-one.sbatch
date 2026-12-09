#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200|l40s|b200|rtx6000
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -euo pipefail
out=$SLURM_SUBMIT_DIR
cd "$out"
exec 9>worker.lock
flock -n 9 || exit 0
[[ ! -s fid5k.json ]] || exit 0
exp=$(realpath ../../../..)
root=$(realpath "$exp/../../..")
adm="$root/codebase/experiments/20261207_pft_repa_pf_matched/adm"
export REPRO_WORK=/scratch/$USER/imagenet-repro-dec05
export PYTHONPATH="$exp:$root/codebase/src:$root/irepa/ldm:$root/irepa:$root/hpc/torch/reproduction:$REPRO_WORK/deps"
export TORCH_HOME="$REPRO_WORK/torch" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export MPLCONFIGDIR="$out/../mpl" MPLBACKEND=Agg PYTHONUNBUFFERED=1
container=(singularity exec --nv --bind "$root:$root,/scratch/$USER:/scratch/$USER" /share/apps/images/ubuntu-24.04.3.sif)
py=/scratch/$USER/miniforge3/envs/patch-forcing/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv
"${container[@]}" "$py" -m torch.distributed.run --standalone --nproc-per-node=1 "$out/sample_5k.py" "$out/snapshot.pt" "$out" --sample-batch 256
cd "$adm"
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$adm" TF_CPP_MIN_LOG_LEVEL=2
"${container[@]}" "$adm/env/bin/python" "$out/extract_5k.py" "$out"
"${container[@]}" "$adm/env/bin/python" "$out/score_5k.py" "$out/../fid-025000" "$adm/reference.npz" "$out/fid5k-025000.json" 25000
"${container[@]}" "$adm/env/bin/python" "$out/score_5k.py" "$out" "$adm/reference.npz" "$out/fid5k.json" 66500

# Both accounts sample the same checkpoint. Release unused pending allocations after success.
while read -r peer; do
    if [[ "$peer" != "$SLURM_JOB_ID" ]]; then scancel --state=PENDING "$peer" || true; fi
done < "$out/single-workers.txt"
