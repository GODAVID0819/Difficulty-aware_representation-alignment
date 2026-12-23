# Alignment coefficients and gradient strength

Job 26820305 repeats the [20k block-4 protocol](../spatial-flip/README.md) and changes two fixed coefficients. The shared controls repeat the same trajectory. At logging steps, the first microbatch yields the norm of the weighted alignment gradient divided by that of the velocity MSE gradient at the block-4 output.

| Teacher and coefficient | EMA FID-10K | Relative gradient, 15k to 20k | Block 8 MSE | Block 12 MSE |
|---|---:|---:|---:|---:|
| Vanilla | 238.75 | n/a | 0.22835 | 0.22393 |
| DINO 0.50 | 237.83 | 7.24% | 0.22903 | 0.22144 |
| DINO 1.31 | 233.36 | 13.42% | 0.23484 | 0.22042 |
| MLP 0.50 | 248.55 | 18.96% | 0.22780 | 0.22459 |
| MLP 0.19 | 246.12 | 8.58% | 0.22720 | 0.22436 |

The stronger DINO and weaker MLP improve FID by 4.47 and 2.42 points within teacher. These changes move the gradient ratios closer without matching them exactly. The readouts use the noisy input and hidden state at clean time 0.5.

![Gradient calibration](summary.png)

[Plan](plan.json) · [Gradient ratios](ratios.csv) · [Readouts](probe.csv) · [FID](fid.json) · [Workflow](../../../hpc/torch/followup/README.md)
