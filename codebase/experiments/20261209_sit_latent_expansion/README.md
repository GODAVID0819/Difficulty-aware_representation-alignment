# Clean VAE latent alignment on ImageNet-256

Train independent SiT-XL/2 models from scratch to 100k. Arm A applies a frozen column-orthonormal linear map (16 → 768). Arm B applies a frozen bias-free 16 → 1024 → GELU → 768 MLP using PyTorch's default linear initialization. Both use row-major nonoverlapping 2×2 patches of the same normalized posterior sample used to form the noisy model input. Target transforms use FP32. The block-8 student projector and the 0.5 negative-cosine objective follow the frozen RGB reference. Each training uses 2 GPUs, global batch 256, 12 workers per GPU and one backward per update. Both retain the reference seed 0 and run independently.

The initial target diagnostics record centered token effective rank and mean off-diagonal within-image token cosine on the fixed 64 validation samples. Loss history contains velocity MSE, alignment loss, and validation MSE. Workers save restart checkpoints every 500 steps and EMA snapshots at 25k, 50k and 100k. Each arm submits an independent 2-GPU EMA gFID-50K job only at 100k, using 256 samples per GPU, 250 Euler–Maruyama steps and CFG 1.

From either dated arm directory under runs/, invoke bash ../../queue.sh train submit. Worker and monitor IDs are recorded in jobs.tsv.
