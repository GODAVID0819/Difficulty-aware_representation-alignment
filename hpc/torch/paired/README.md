# Persistent shallow and temporary deep alignment

Set `export SBATCH_ACCOUNT=your_slurm_account` in your login shell before submission if your cluster requires an allocation. See [Torch setup](../README.md) for the environment and CUDA keeper paths.

Each training run uses one H200, 12 CPUs and 160 GB of host memory for up to 24 hours. Keep the depth module, patch-forcing, paths.sh and cuda_keeper.sh in the same checkout. Each allocation starts and stops its own CUDA keeper. The two allocations may run concurrently.

```bash
cd /scratch/$USER/repa-depth
bash hpc/torch/paired/submit.sh both
cat hpc/logs/paired-jobs.tsv
squeue -u "$USER"
tail -n 6 hpc/logs/repa_pair_*.out
```

Replace `both` with a training seed to run one job. Use `2025 --smoke` to test five schedule points with 64 validation images and two sampling steps in a separate directory.

## Matched comparisons

| Arm | Block 4 | Block 12 peak | Training ends |
|---|---|---|---|
| hard4 | Hard-W 0.50 | None | 100k |
| dual_low | Hard-W 0.50 | Low 0.25 | 100k |
| dual_uniform | Hard-W 0.50 | Uniform 0.25 | 100k |
| uniform4 | Uniform 0.50 | None | 100k |
| low_fast30 | None | Low 0.50 | 50k |
| fast30 | None | Uniform 0.50 | 50k |

All deep heads fade by cosine from 20k to zero at 30k. Hard-W starts uniform and after 1k mixes 75% full-grid loss with 25% loss on the most uncertain quarter. Low divides clean time by the mean over all patches in the 16-image microbatch. The two projections are separate. Backbone initialization, data, VAE draws and teacher features are matched. Batch 64, AdamW at 1e-4 after 1k warmup, EMA 0.9999. Validation uses 10k fixed examples and 50 Euler steps.

The planned endpoint is the paired mean of dual_low minus hard4 at 50k, with persistence assessed at 100k. The dual_uniform contrast isolates the weighting rule. Shared computations preclude a per-arm speed comparison.

## Results and restart

```bash
cd /scratch/$USER/repa-depth
cat results/repa-paired-{2025,1002025}-*/fid-20000.json
python hpc/torch/paired/compare.py results/repa-paired-{2025,1002025}-*/review-50000.zip
python hpc/torch/paired/compare.py results/repa-paired-{2025,1002025}-*/review.zip --step 100000
```

Allow about 90 GB across the two jobs. Checkpoints update atomically every 1k steps with milestone links at 20k and 50k. After a stopped job exits, run the same submission script with its seed and `--run-id ORIGINAL_JOB_ID`. The runner validates the plan and reuses completed evaluations. See the [archive](../../../docs/experiments/paired/README.md).
