# Difficulty-aware representation alignment

How do patch difficulty, alignment depth and training time affect image generation? We study PFT-B on ImageNet at 256 × 256 with a frozen DINOv2 teacher. The [mechanism branch](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/tree/repa_mechanism) contains the team's complementary SiT and latent interpolation experiments.

## Persistent shallow alignment and temporary deep supervision

[Results by seed](docs/experiments/ablation/README.md) · [Full CSV](docs/experiments/ablation/summary.csv) · [Paired training](hpc/torch/paired/README.md) · [Schedule ablation](hpc/torch/ablation/README.md)

Mean EMA FID-10K over two training seeds, using 50 sampling steps. Lower is better. Each temporal comparison starts from the same 20k Dual Low checkpoint within a seed. Block 4 keeps its emphasis on uncertain patches. At block 12, Dual Low gives cleaner patches more weight and tapers the loss to zero between 20k and 30k.

| Method | 50k | 100k |
|---|---:|---:|
| Uniform4 | 105.831 | 70.549 |
| Hard4 | 105.372 | 70.356 |
| Dual Fixed | 104.765 | 69.148 |
| Dual Medium50 | 103.025 | — |
| Dual Stop20 | 102.796 | — |
| Dual Uniform | 102.552 | 69.202 |
| **Dual Low (Fast30)** | **102.268** | **69.101** |

Both seeds rank the four deep-loss schedules in the same order at 50k. Dual Low improves on Fixed by 2.498 FID and on Hard4 by 3.104. At the planned 100k ablation endpoint, Fixed minus Dual Low averages +0.047 and changes sign across seeds. Stop20 and Medium50 lack final evaluations because the jobs ended early. The small gap between Dual Low and Dual Uniform leaves the contribution of patch weighting uncertain.

## Earlier findings

- [Patch difficulty](docs/experiments/torch-100k/README.md). Restricting alignment to the hardest quarter gives 71.629 FID at 100k, compared with 71.101 for full coverage. Hard4 in the table above preserves full coverage and upweights difficult patches.
- [Spatial correspondence](docs/experiments/repa-schedule/README.md). Shuffling teacher targets within an image raises 20k FID from 224.09 to 265.38. Replacing all targets with the image mean gives 271.96.
- [Alignment depth](docs/experiments/repa-schedule/depth/fid.json). Moving DINO alignment from block 4 to block 12 lowers 20k FID by 13.74. The analogous change with a frozen MLP lowers FID by 0.66.

## Experiment index

| Question | Results | Code |
|---|---|---|
| Do difficult patches benefit from more supervision? | [Weighted updates](docs/experiments/torch-weighted-probes/README.md) | [Coverage and weighting](hpc/torch/ALIGNMENT.md) |
| Can a probe recover clean content? | [Latent readout](docs/experiments/clean-latent-probe/README.md) · [Masking](docs/experiments/information-probe/README.md) | [Probe workflow](hpc/torch/mechanism/README.md) |
| What happens when correspondence or loss strength changes? | [Reflection](docs/experiments/spatial-flip/README.md) · [Gradients](docs/experiments/gradient-calibration/README.md) | [Follow-up](hpc/torch/followup/README.md) |
| Where and when should alignment be active? | [All budgets](docs/experiments/repa-schedule/schedule-fid.csv) | [Depth](hpc/torch/depth/README.md) · [Targets](hpc/torch/extend/README.md) · [Schedules](hpc/torch/schedule/README.md) · [Two heads](hpc/torch/paired/README.md) |
| What did the initial Burst pilot show? | [FID-1K data](docs/experiments/results.csv) · [Evaluation protocol](docs/experiments/results.json) · [Curves](docs/experiments/assets/fid-curves-20k-50k.png) | [Burst setup](hpc/burst/README.md) · [Four-way design](hpc/burst/FOURWAY.md) |

The original Burst pilot screened five methods at 20k and continued four to 50k. Hard selection had the lowest 50k current and EMA FID-1K, 152.07 and 156.32 respectively. Its smaller evaluation cohort and budget preclude direct comparison with the later 100k experiments. [Hard samples](docs/experiments/assets/pft-hard-current-50k.png) · [Uniform samples](docs/experiments/assets/pft-uniform-current-50k.png)

### Burst pilot measurements

| Updates | Arm | Current FID-1K | EMA FID-1K | Hours including evaluation |
|---|---|---:|---:|---:|
| 20k | baseline | 190.0985 | 263.7792 | 2.82 |
| 20k | uniform | 184.6712 | 266.0961 | 3.24 |
| 20k | hard | 182.6015 | 264.4316 | 3.25 |
| 20k | easy | 184.0103 | 266.6536 | 3.30 |
| 20k | random | 185.2839 | 266.5457 | 3.28 |
| 50k | baseline | 157.3638 | 165.9186 | 7.09 |
| 50k | uniform | 156.2313 | 157.3286 | 8.10 |
| 50k | hard | 152.0721 | 156.3160 | 8.19 |
| 50k | random | 156.0777 | 156.8878 | 8.15 |

## Reproduce the results

The training implementation builds on [Patch Forcing](https://github.com/CompVis/patch-forcing) and [REPA](https://github.com/sihyun-yu/REPA). See [Torch setup](hpc/torch/README.md) or [Burst setup](hpc/burst/README.md). Set `SBATCH_ACCOUNT` in your shell for the relevant cluster. Torch jobs use `/scratch/$USER` and an external CUDA keeper configured with `CUDA_KEEPER_PYTHON` and `CUDA_KEEPER_SCRIPT`. Historical configuration files use `$USER` as a placeholder for private paths.

Run these checks from the repository root without submitting jobs.

```bash
python docs/experiments/verify_repa.py
python docs/experiments/repa-schedule/verify.py
python docs/experiments/ablation/summary.py
python hpc/torch/ablation/compare.py docs/experiments/ablation/27409400 docs/experiments/ablation/27409401 --step 50000 --full
```
