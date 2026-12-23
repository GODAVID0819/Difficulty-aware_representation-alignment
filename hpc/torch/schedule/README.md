# Block-12 noise weights and alignment duration

The two independent jobs reuse the depth checkout, the same environment and the external CUDA keeper. Keep the 20k source checkpoint in its original location.

```bash
cd /scratch/$USER/repa-depth
bash hpc/torch/schedule/submit.sh both
cat hpc/logs/schedule-jobs.tsv
squeue -u "$USER"
tail -n 6 hpc/logs/repa_{noise,early}_*.out
```

Pass `noise` or `early` for a single job. Use `both --smoke` for two updates in isolated output directories. Even the early smoke run requires the 20k weights.

## Noise

Starting from scratch, train Vanilla, uniform DINO, low, middle, high and high-only weightings through 50k. In PFT clean time t, the four raw weights are t, 4t(1-t), 1-t and the indicator for t below 0.5. Normalize across each microbatch. The primary contrast is High minus Uniform at 50k.

## Early

Fork the block-12 DINO model at 20k. Continue training to 100k with immediate removal or a cosine fade to zero at 30k or 50k. The planned comparison is Stop20 against the matched Vanilla from the long experiment at 100k. All branches continue denoising training after teacher removal.

## Resume and retrieve

```bash
bash hpc/torch/schedule/submit.sh early --run-id ORIGINAL_EARLY_JOB_ID
bash hpc/torch/schedule/submit.sh noise --run-id ORIGINAL_NOISE_JOB_ID
```

Use the original job ID only once the old allocation exits. Read `results/repa-noise-JOBID` and `results/repa-early-JOBID`. A final FID file can appear before the probes finish. Wait for Completed and download review.zip. Keep the checkpoints on Torch.
