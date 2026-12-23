# Six-layer probes and alignment gradient calibration

The original deployment extracted the following archive next to repa-torch, preserving the previous checkpoints, cached models and environment. Both jobs use the external CUDA keeper.

```bash
cd /scratch/$USER
tar -xzf repa-next.tar.gz
cd repa-next
bash hpc/torch/followup/submit.sh both
```

Choose `info` or `grad` separately or `both --smoke` for a short pipeline test. The smoke run uses 32 fitting images, 16 test images and 32 additional classification examples. The gradient smoke run makes two updates and uses a reduced sampling check.

## Frozen features

Use the five spatial-control EMA weights at 20k. Compare hidden-only readouts at blocks 2, 4, 6, 8, 10 and 12 for three input noise levels. Use null labels and a held-out test set. Keep the 64 masked locations identical across methods. The planned contrast compares DINO and MLP at block 4, clean time 0.5.

## Gradient calibration

Train Vanilla, DINO at 0.50 and 1.31, and MLP at 0.50 and 0.19 with the same initial backbone and 20k updates. Monitor weighted alignment versus velocity gradients at block 4. The two additional coefficients were chosen in advance. Check the measured ratios before interpreting this as matched gradient strength.

## Monitor and retrieve

```bash
squeue -u "$USER"
cat hpc/logs/followup-jobs.tsv
tail -n 8 hpc/logs/repa_{info,grad}_*.out
ls -lh results/followup-*/
```

After the prior job exits, reuse its original ID. Start a fresh run for changed settings.

```bash
bash hpc/torch/followup/submit.sh info --run-id 12345
bash hpc/torch/followup/submit.sh grad --run-id 12346
```
