# PFT-B alignment depth and strong-teacher probes

Run from the Torch login node. Keep the previous repa-next directory intact. This workflow reuses the cv-repa-alignment environment, cached models, ImageNet overlay and shared CUDA keeper.

```bash
cd /scratch/$USER
tar -xzf repa-depth.tar.gz
cd repa-depth
bash hpc/torch/depth/submit.sh both
```

Replace `both` with `depth` or `strong`, or use `both --smoke` for an isolated one-hour pipeline check. Each job requests a separate H200, 12 CPUs and 160 GB. Create hpc/logs before submitting by hand. The launcher handles CUDA keeper startup and teardown.

## Depth, up to 24 hours

Train seven matched PFT-B models for 20k updates. Vanilla has no alignment. DINOv2-B and a frozen random MLP each supervise blocks 4, 8 and 12 in separate models. All six use a full-grid negative cosine loss at 0.5. Block indices are one-based. Compare the change from 4 to 12 within each teacher and then the difference of those changes.

## Strong, up to eight hours

Read the five 20k EMA checkpoints of the gradient experiment in repa-next. Hold training depth at four. Fit independent readouts for three noise levels and six readout depths. The primary comparison is strong DINO versus standard DINO at block 8 and clean time 0.5.

## Tracking

```bash
squeue -u "$USER"
cat hpc/logs/depth-jobs.tsv
tail -n 8 hpc/logs/repa_{depth,strong}_*.out
ls -lh results/repa-*/
```

Check the old job has exited before resuming with its original ID. The full state files remain on Torch. Download the review archives after completion.

```bash
bash hpc/torch/depth/submit.sh depth --run-id 12345
bash hpc/torch/depth/submit.sh strong --run-id 12346
```
