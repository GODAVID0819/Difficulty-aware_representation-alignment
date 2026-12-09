# LDS FID-50K at 101K

Evaluate the four saved online SiT-XL/2 weights from the 100K-to-101K fine-tuning experiment. Generate 50,000 images per arm, 50 per ImageNet class, using the previous class permutation repeated 50 times. The original online model, VAE, float-to-uint8 conversion, Inception extractor, BF16 forward, 50 Euler steps, CFG 1, batch of 20 and batch seed rule are shared with the 1K run. The same seeds and labels are used across arms. The reference uses all 50,000 ImageNet validation images and the previous 256-pixel ADM center crop.

Score the 2048-dimensional Inception features with unbiased sample covariances and a float64 symmetric matrix square root. The real reference is shared across arms. Per-arm FID and the difference against lambda zero appear in `runs/20261208_fid50k/summary.json` after completion. Each worker saves 1,000-image feature shards and its Slurm monitor resumes interrupted runs.
