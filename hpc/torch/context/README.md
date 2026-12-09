# PFT-B context intervention

The primary question is whether raising the SNR of eight neighboring tokens reduces a target token's velocity MSE more in regions with high clean-latent similarity than in regions with low similarity.

## Paired design

- Use the frozen released PFT-B checkpoint, the matching SD-VAE-FT-EMA posterior mode, and the staged ImageNet validation sample of one image from each of the 1,000 classes. Center crop to 256 pixels and use the true class label without classifier-free guidance.
- On the 16 × 16 token grid, remove each latent channel's spatial mean. Flatten each 2 × 2 × 4 token to 16 components. Score each of the 196 interior tokens by its mean cosine similarity to the eight immediate neighbors. Within each image, uniformly sample one target from each of the top and bottom quartiles, using a seed fixed by the image index.
- Start with all tokens at flow time 0.5. With clean latent weighted by t and noise weighted by 1 − t, the nominal schedule SNR is (t / (1 − t))². Raise the time of the eight selected tokens to 0.75, increasing their nominal SNR from 1 to 9. The target remains at 0.5.
- Evaluate an unmodified baseline, the eight immediate neighbors, and an identically shaped ring shifted seven grid cells horizontally or vertically. Apply each intervention separately for each target. Pair clean image, class, target and full noise realization across conditions and use two noise draws per image.
- Average velocity MSE and predicted log-variance over the target token. Average the two noise draws before computing image-level contrasts. A positive baseline-minus-intervention difference indicates reduced difficulty.

## Endpoints and inference

The primary endpoint is the high-similarity group's near-ring MSE reduction minus the low-similarity group's near-ring MSE reduction. The distance control evaluates the same interaction after subtracting the far-ring reduction. Report model-predicted log-variance as a secondary endpoint. Use 5,000 paired bootstrap resamples of whole images for percentile 95% intervals. These intervals are pointwise. Group membership is observed and effects refer to these targeted interventions at this noise level.

An exploratory scale check divides each group's mean near-ring MSE reduction by that group's mean baseline MSE. Bootstrap images jointly and recompute both ratios for each resample. This endpoint was added after the 32-image pilot.

## Run

From the repository root on Torch, check account associations using `sshare`, then run `CONTEXT_ACCOUNT=<account> bash hpc/torch/context/submit.sh`. The default output directory is `hpc/logs/pft-context-v1`. The worker and afterany monitor IDs are in `jobs.tsv`. On interruption, the next worker validates and reuses complete ten-image shards. Each shard contains image IDs, target and remote ring center indices, grouping scores, and difficulty values indexed by image, similarity group (low, high), noise draw, condition (baseline, near, far), and metric (velocity MSE, predicted log-variance).

The CPU pilot uses a fixed random subset of 32 of the same 1,000 images and the same per-image noise seeds. To reproduce it in the worker environment, run `python hpc/torch/context/measure.py --cpu-pilot` and `python hpc/torch/context/report.py "$CONTEXT_OUT/cpu-check" --cpu-pilot`. The pilot and full evaluation overlap.
