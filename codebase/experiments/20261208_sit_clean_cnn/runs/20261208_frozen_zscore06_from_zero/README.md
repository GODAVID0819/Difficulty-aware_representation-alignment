# Frozen CNN with spatial normalization

The seed-0 SiT-XL/2 is trained from scratch on ImageNet 256×256 to 100,000 updates. The reference run is `../20261208_frozen_b200_h200_from_zero`. The only change to its training objective is iREPA spatial normalization of the frozen CNN features, using (x − 0.6 × spatial mean) / (spatial std + 1e-6) per image and channel before the cosine loss. The block-8 MLP, alignment coefficient 0.5, global batch 256 (2 × 128, one backward), and 12 loader workers per GPU follow the reference. The reference teacher fingerprints are checked when starting and resuming.

EMA checkpoints are saved at 25k, 50k and 100k. Only 100k schedules an independent, monitored ADM FID-50K evaluation with two GPUs, 256 samples per GPU, 250 Euler–Maruyama steps and CFG 1. Use `bash queue-stage.sh train` from this directory; Slurm IDs are in `jobs.tsv`.

As a preflight, the exact reference teacher on 64 fixed validation images had mean off-diagonal token cosine 0.91807 and LDS 0.05048 (FP32). Applying this arm's normalization gave 0.76091 and 0.11712 on the same images. Training-time target diagnostics use the transformed target.
