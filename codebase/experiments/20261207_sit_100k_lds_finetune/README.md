# Vanilla SiT-XL/2 100K to 101K LDS comparison

Start the four arms from the same audited 100,000-step online weights, EMA and AdamW moments. The original AdamW counter is 99,961. Preserve it. The discarded zero-coefficient projector has no role in the SiT velocity forward. Normalize sampled SD-VAE latents using the matching fixed statistics. This is a new BF16 fine-tuning stream, with matched ImageNet 256 center crops, class labels, uniform times, noise and dropout across arms. Global batch 256, learning rate 1e-4, gradient clipping at 1 and EMA decay 0.9999.

Train all online parameters with velocity MSE minus lambda times raw block-8 LDS. The LDS weights are 0, 0.01, 0.05 and 0.2. LDS is the average cosine for grid distance 1 minus the average for Manhattan distances of at least 6. Step numbers in per-arm logs count additional updates. At 0, 1, 10 and each 100 updates evaluate the same 128 held-out images, noise and location-preserving shuffles at t=0.1, 0.5 and 0.9. At nonzero validation steps record the gradient norms and cosine of the MSE and negative LDS at the raw block-8 output on the first training microbatch.

Compare online weights at the shared starting checkpoint and all four endpoints using the same 1,000 reference images, labels, noise seeds, 50-step Euler sampler, CFG=1 and Inception extractor. This pilot FID has a small reference set. Judge each regularized endpoint against the continued lambda-zero endpoint. Save EMA for subsequent sampling and optimizer state for extension.

Run `bash submit.sh <weight> <account> <partitions>` in this directory. Worker and monitor IDs, restart checkpoints, loss plots, fixed-input metrics, FID feature shards and the final four-arm summary are under `runs/20261207_100k_to_101k/`.
