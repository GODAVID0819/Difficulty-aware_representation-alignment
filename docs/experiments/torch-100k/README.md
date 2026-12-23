# Does restricting alignment to hard patches help?

Torch array 25881870 trained PFT-B from scratch for 100k steps on 1,281,167 ImageNet images. All arms used batch 64, a frozen DINOv2-B teacher at block 4, coefficient 0.5 and a full-grid 1k warmup. Then Hard25 and Random25 averaged over 64 of 256 patches. Uniform continued on all positions. Every patch contributed to the velocity loss.

## Evaluation

The shared reference contains ten images per class. Each EMA checkpoint used 50 sampling steps and FP32 Inception. The last checkpoint also evaluated online weights.

| Coverage | EMA FID-10K | Current FID-10K |
|---|---:|---:|
| Uniform | **71.101** | **76.897** |
| Random25 | 71.560 | 76.990 |
| Hard25 | 71.629 | 79.756 |

Hard25 led at 10k, 20k, 50k and 60k. Uniform led at every evaluation from 70k through 100k. These checkpoints share a training trajectory. [Full precision](fid_final.csv) · [All checkpoints](fid_curves.csv)

## Fixed regions

Job 25999021 used Uniform EMA to rank the hardest quarter, middle half and easiest quarter per image. Models saw the same noisy latent, teacher features and target velocity. The following MSEs pool the actual patch counts from four noise bins.

| Region | Uniform | Hard25 | Random25 |
|---|---:|---:|---:|
| Hard | 1.073105 | 1.073103 | 1.073232 |
| Middle | 0.701875 | 0.702126 | 0.701932 |
| Easy | 0.358268 | 0.358417 | 0.358322 |

The ranking predicts error, while a policy concentrating alignment on those patches leaves a larger teacher distance on easy positions (0.4573 versus 0.4120). See [all regions](patch-region-summary.csv), [the noise-bin data](patch-diagnostics-25999021.csv), [the weighted follow-up](../torch-weighted-probes/README.md) and [the training procedure](../../../hpc/torch/ALIGNMENT.md).
