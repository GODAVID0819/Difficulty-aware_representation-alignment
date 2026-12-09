# ImageNet patch-weighting pilot

PFT-B starts from seed 2025 with a randomly initialized denoiser, uncertainty head and block-4 projector. The SD VAE and DINOv2-B/14 teacher use their frozen pretrained weights. Training, evaluation and generation all use the online student. The effective batch size is 16. The pilot uses the repository's AdamW, 1,000-update linear learning-rate warmup to 1e-4, uncertainty loss coefficient 0.01 and REPA coefficient 0.5.

## Shared warmup and interventions

All arms share the same uniform REPA warmup on ImageNet-1K. Starting at update 750, the worker checks 256 held-out images every 250 updates. At each of three fixed flow times (0.25, 0.50, 0.75), it measures the mean within-image Pearson correlation between predicted patch log variance and actual patch velocity MSE. Two successive checks must each reach 0.10 at every time. This pilot threshold gives an earliest fork at step 1,000. If the gate still fails at 2,500, the worker records the failure and stops.

Each arm runs 1,000 more updates from the same model, optimizer and learning-rate state, with matched images, flips, VAE sampling, noise, timesteps and class dropout. Each image has 256 tokens. Sorting by flow time and grouping consecutive sets of 16 matches the noise levels approximately. Within each group the hard arm gives weight 2 to the eight highest uncertainty scores and 0 to the rest. The easy arm selects the complementary eight. Random selects eight uniformly. Uniform gives all tokens weight 1. The difficulty score is detached. The mean weight remains 1 in every group.

## Outcomes

The final evaluation uses a distinct set of 1,000 held-out images, one per class, with paired inputs and noise for all arms. The primary endpoint is velocity MSE averaged over the three fixed flow times. Secondary endpoints are difficulty Pearson correlation and local-minus-distant cosine similarity (LDS) of the block-4 features before projection. LDS describes spatial organization. Larger LDS alone does not establish better generation. The report gives paired image-bootstrap 95% intervals as well as differences against uniform, and directly compares hard with random and easy. Intervals condition on this training seed.

The generation check uses the online weights, one class-conditional sample per class, shared initial noise, Euler with 25 steps and guidance scale 1. FID-1k uses the same 1,000 held-out real images across arms. It is an exploratory generation metric at this sample size. A run to 100k is a separate decision after these results.

## Jobs and outputs

The submission from the repository root uses `PILOT_ACCOUNT` and `PILOT_PARTITION` selected from the current associations and queue. Run `bash hpc/torch/patch_weighting/submit.sh`. The default output directory is `hpc/logs/pft-patch-weighting-v1`. Each row of `jobs.tsv` records the attempt number, GPU worker and afterany monitor. On interruption, the next attempt restores a complete checkpoint (saved every 250 updates), skips finished arms, and reuses valid image shards. The monitor exits after the worker publishes `summary.json`. Per-arm `validation.npz` records image indices, flow times and metric names alongside the per-image results.
