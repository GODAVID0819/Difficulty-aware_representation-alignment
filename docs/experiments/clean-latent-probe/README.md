# Clean latent readout

Job 26782986 uses the [three 100k EMA models](../torch-100k/README.md). Ridge probes with penalty 0.001 predict a clean 16-component latent patch from a noisy patch and hidden features. Each class supplies four fit and two test images, for 4,000 and 2,000 images disjoint from FID. Latent samples, noise and true class labels are fixed. Here t denotes the clean coefficient.

| MSE at t = 0.5 | Uniform | Hard25 | Random25 |
|---|---:|---:|---:|
| Noisy input | 0.317506 | 0.317506 | 0.317506 |
| Input and block 4 | 0.235405 | 0.236497 | 0.235243 |
| Input and block 8 | 0.214300 | 0.214416 | 0.214249 |
| Input and block 12 | 0.198713 | 0.198725 | 0.198730 |
| Velocity reconstruction | 0.198365 | 0.198346 | 0.198374 |

The planned block-4 contrast Hard25 minus Uniform is +0.001092, with paired image interval [0.000993, 0.001192]. This gap shrinks in deeper layers. The CSV ref_minus_arm column has the opposite sign to the plot.

![Readout differences](summary.png)

[Plan](plan.json) · [Indices](indices.json) · [Estimates](probe.csv) · [Rerun instructions](../../../hpc/torch/mechanism/README.md). The archive contains compressed per-image records. Checkpoints are external.
