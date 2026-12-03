#!/usr/bin/env bash
# Source from a Torch GPU job after paths.sh.

CUDA_KEEPER_PYTHON=${CUDA_KEEPER_PYTHON:-/scratch/hm2991/conda/envs/qwen38-vllm/bin/python}
CUDA_KEEPER_SCRIPT=${CUDA_KEEPER_SCRIPT:-/scratch/hm2991/Long-video-understanding-clip/hpc/shared/cuda_keeper.py}
CUDA_KEEPER_THRESHOLD=${CUDA_KEEPER_THRESHOLD:-75}
CUDA_KEEPER_RESERVE=${CUDA_KEEPER_RESERVE:-8.0}
CUDA_KEEPER_LOG=${CUDA_KEEPER_LOG:-${PFT_PROJECT_ROOT}/hpc/logs/cuda_keeper_${SLURM_JOB_ID:-manual}.log}
CUDA_KEEPER_PID=

stop_cuda_keeper() {
  if [[ -n "${CUDA_KEEPER_PID:-}" ]]; then
    kill "$CUDA_KEEPER_PID" 2>/dev/null || true
    wait "$CUDA_KEEPER_PID" 2>/dev/null || true
    CUDA_KEEPER_PID=
  fi
}

start_cuda_keeper() {
  : "${SLURM_JOB_ID:?CUDA keeper must run inside a Slurm GPU allocation}"
  pft_require_scratch_path "$CUDA_KEEPER_LOG" || return 2
  [[ -x "$CUDA_KEEPER_PYTHON" ]] || { echo "Missing CUDA keeper Python: $CUDA_KEEPER_PYTHON" >&2; return 2; }
  [[ -f "$CUDA_KEEPER_SCRIPT" ]] || { echo "Missing CUDA keeper script: $CUDA_KEEPER_SCRIPT" >&2; return 2; }
  "$CUDA_KEEPER_PYTHON" -c 'import torch, pynvml; assert torch.cuda.is_available()'
  nvidia-smi
  mkdir -p "$(dirname "$CUDA_KEEPER_LOG")"
  nohup "$CUDA_KEEPER_PYTHON" -u "$CUDA_KEEPER_SCRIPT" \
    --gpus all --threshold "$CUDA_KEEPER_THRESHOLD" --reserve "$CUDA_KEEPER_RESERVE" \
    > "$CUDA_KEEPER_LOG" 2>&1 &
  CUDA_KEEPER_PID=$!
  sleep 2
  if ! kill -0 "$CUDA_KEEPER_PID" 2>/dev/null; then
    cat "$CUDA_KEEPER_LOG" >&2
    wait "$CUDA_KEEPER_PID" 2>/dev/null || true
    CUDA_KEEPER_PID=
    return 3
  fi
  echo "CUDA keeper started: PID=$CUDA_KEEPER_PID log=$CUDA_KEEPER_LOG"
}
