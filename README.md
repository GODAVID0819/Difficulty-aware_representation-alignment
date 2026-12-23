# Difficulty-aware representation alignment

Does concentrating representation alignment on patches that are harder to denoise improve diffusion model generation? This project builds on [Patch Forcing](https://github.com/CompVis/patch-forcing) and adds [REPA](https://github.com/sihyun-yu/REPA)-style alignment with patch selection based on predicted difficulty.

[Read the final report (PDF)](REPA_CV26_final.pdf)

## Repository guide

The branches below contain the experiment code, configurations, and results.

| Branch | Experiments | Start here |
| --- | --- | --- |
| `main` (this branch) | PFT-B baselines, the early Burst patch-selection pilot, the 100k-update Torch comparison, and basic training and evaluation workflows | [100k results](docs/experiments/torch-100k/README.md) · [Torch setup](hpc/torch/README.md) · [Burst setup](hpc/burst/README.md) |
| [`codex/experiment-results-readme`](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/tree/codex/experiment-results-readme) | Extended PFT-B experiments on patch weighting, teacher-token correspondence, alignment depth, noise weighting, two-layer alignment, and schedule ablations across two seeds | [PFT experiment index and verification commands](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/codex/experiment-results-readme/README.md) · [Single-layer alignment and schedules](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/codex/experiment-results-readme/docs/experiments/repa-schedule/README.md) · [Two-layer alignment and schedule results](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/codex/experiment-results-readme/docs/experiments/ablation/README.md) |
| [`repa_mechanism`](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/tree/repa_mechanism) | SiT experiments on local-vs-distant similarity (LDS), cross-image shuffling, and clean-latent supervision, plus VAE and RAE interpolation and perturbation probes | [Code layout and setup](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/repa_mechanism/codebase/README.md) · [Experiment code and results](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/tree/repa_mechanism/codebase/experiments) |

The Python commands in the extended PFT branch README verify archived results without submitting GPU jobs. To rerun training, use the setup instructions and experiment configurations on the corresponding branch.

## Results on this branch

**Three full ImageNet-1K runs on Torch completed 100,000 updates. Uniform had the lowest final EMA and current-weight FID-10K, at 71.101 and 76.897. Hard25% led at some intermediate checkpoints. At 100k, its EMA FID differed from random selection by 0.069.** [100k results, learning curves, and patch diagnostics](docs/experiments/torch-100k/README.md)

The earlier Burst pilot used FID-1000. Five methods reached 20k updates and four continued to 50k. Hard25% had the lowest current-weight and EMA FID at 50k in that pilot.

## Methods and terminology

| Method | Training setup | REPA supervision |
| --- | --- | --- |
| baseline | Original Patch Forcing B without REPA | None |
| uniform | Patch Forcing with uniform REPA-style alignment | All 256 patches |
| hard | Patch Forcing with difficulty-based selection | Hardest 64 patches |
| easy | Patch Forcing with difficulty-based selection | Easiest 64 patches |
| random | Patch Forcing with random selection | 64 randomly selected patches |

The completed uniform runs use the PFT backbone. The independent SiT-B baseline from the original REPA work was added in a separate round whose long-run results are still absent from the tables below.

The uncertainty head predicts local log variance. We average the predictions within each patch and rank patches by that score, with higher values indicating harder patches. The scores are detached before ranking, so the selection receives no gradients through the ranking operation. All methods use full-grid alignment for the first 1,000 updates before switching to their configured selection strategies. All patches continue to receive denoising supervision.

We project the features of the fourth transformer block and compute negative cosine similarity with frozen DINOv2-B patch features from the clean image. The teacher receives the full image and alignment uses a 16 × 16 grid.

## Burst pilot setup at 20k and 50k updates

- **Data and model.** ImageNet-1K at 256 × 256 with a PFT-B backbone.
- **Training.** One Burst A100, a microbatch of 16, four gradient accumulation steps, an effective batch of 64, seed 2025, and EMA decay of 0.9999.
- **Evaluation.** A fixed set of 1,000 validation images with one image per class, selected with seed 2025. All runs use the same validation manifest hash.
- **Generation.** 50 sampling steps with a BF16 generator. Inception feature extraction runs with autocast disabled, and FID is reported in FP32. Covariance computation follows the metric library implementation.
- **Metrics.** We report FID for current training weights and exponential moving average (EMA) weights. Lower is better. FID-1000 and FID-50000 use different sample counts and should be compared within their respective protocols.

SHA-256 of the fixed validation manifest

```text
56d9864e49516085067efe77fb4fa48a0f5a8e93a0c1b325417e24d7cd6dca61
```

## Burst pilot at 20k updates

All five arms completed 20,000 optimizer updates, final current-weight and EMA evaluations, and checkpoint export with exit code 0. The baseline and uniform runs succeeded on retry after an evaluation export error was fixed. We kept the successful runs for the three patch selectors.

| Method | Current FID-1000 ↓ | EMA FID-1000 ↓ | Training and evaluation hours |
| --- | ---: | ---: | ---: |
| baseline | 190.0985 | 263.7792 | 2.82 |
| uniform | 184.6712 | 266.0961 | 3.24 |
| hard | 182.6015 | 264.4316 | 3.25 |
| easy | 184.0103 | 266.6536 | 3.30 |
| random | 185.2839 | 266.5457 | 3.28 |

Hard selection had the lowest current-weight FID, and the baseline had the lowest EMA FID. The difference in rankings warrants reporting both measures. The easy run ended at 20k.

## Burst continuation to 50k updates

Baseline, uniform, hard, and random resumed from their own 20k checkpoints and reached **50,000 total updates**. All four passed the checks for source files and the validation manifest.

| Method | Current FID-1000 ↓ | EMA FID-1000 ↓ | Total training and evaluation hours across both stages |
| --- | ---: | ---: | ---: |
| baseline | 157.3638 | 165.9186 | 7.09 |
| uniform | 156.2313 | 157.3286 | 8.10 |
| hard | 152.0721 | 156.3160 | 8.19 |
| random | 156.0777 | 156.8878 | 8.15 |

- Hard selection reduced current-weight FID by **2.66%** relative to uniform, **2.57%** relative to random, and **3.36%** relative to baseline.
- Hard selection reduced EMA FID by **0.64%** relative to uniform and **0.36%** relative to random. The small EMA gaps warrant evaluation on more images and across more seeds.
- The current-weight FID of hard selection fell from 182.6015 at 20k to 152.0721 at 50k. All four arms continued improving over this window, so the curves provide limited evidence about convergence.
- Timings include training, staged validation, and checkpoint writes. They exclude queue time and the GPU resume check and apply to this configuration.

![FID curves from 20k to 50k](docs/experiments/assets/fid-curves-20k-50k.png)

The left panel shows intermediate EMA evaluations. The right panel connects the current-weight results at 20k and 50k. The dashed line marks the resume point at 20k.

Before the main continuation, each arm passed a GPU resume check from update 20,000 to 20,002. The continuation restored the model, EMA, Adam optimizer, scheduler, and selector counters. The original checkpoints lacked global RNG state and data position, so the continuations restarted the random seed and data order. They do not provide bitwise continuity with uninterrupted 50k runs.

## Generated samples

These are the complete first batches of fixed validation samples generated with current weights at 50k. Both runs use the same validation manifest and sampling rules.

| PFT + uniform REPA | PFT + hard25% |
| --- | --- |
| ![Uniform samples at 50k](docs/experiments/assets/pft-uniform-current-50k.png) | ![Hard-selection samples at 50k](docs/experiments/assets/pft-hard-current-50k.png) |

The images exhibit color, texture, and some object structure, alongside visible distortions and incomplete semantics. The small FID advantage provides limited evidence about generation quality.

## Burst pilot conclusions and limitations

**The pilot supports further study of hard patch selection.** The 50k comparison uses PFT with uniform REPA as its alignment baseline. The original SiT-based REPA method has no completed long-run result in this pilot.

The selector experiments used the following alignment losses.

```text
uniform: 0.5 × sum of losses across all 256 patches / 256
hard:    0.5 × sum of losses across the 64 selected patches / 64
```

Each selected patch has four times the direct REPA coefficient under hard selection as it does under uniform alignment. Unselected patches receive no direct alignment loss. This coefficient ratio alone cannot determine the ratio of parameter gradient norms. The hard-versus-uniform comparison changes both which patches receive the loss and how much each contributes. Hard and random use the same number of selected patches and the same normalization, so their comparison better isolates patch choice.

The pilot did not establish a speed advantage from selecting 25% of patches. The teacher still processes the full image. Over the additional 30k updates, baseline, uniform, hard, and random took 4.27, 4.86, 4.94, and 4.87 hours, respectively.

This pilot used one training seed and 1,000 evaluation images. It reports no confidence intervals or across-seed significance tests. Evaluation on a larger fixed set and across seeds would help assess whether the observed gains warrant additional training budget.

## Follow-up experiments

The table records the last verified status of job array 60097 as of December 6, 2026, at 11:47 a.m. EST. These are historical job statuses. The pilot results above exclude metrics from this round.

| Arm | Target updates | Fixed evaluation image count | Last verified status |
| --- | ---: | ---: | --- |
| Patch Forcing | 100,000 | 10,000 | GPU smoke training in progress |
| Original REPA / SiT-B/2 | 100,000 | 10,000 | Passed the GPU smoke test and began full training |
| Hard25% | 100,000 | 10,000 | Waiting for a cloud node |
| Hard25% with unchanged per-patch coefficients | 50,000 | 1,000 | Waiting for a cloud node |

The fourth arm uses `0.5 × sum of losses across the 64 selected patches / 256`, which gives selected patches the same direct coefficient as full-grid alignment. Its FID-1000 should be compared with the historical 50k FID-1000 runs. Interpret that comparison with the difference in resumed data order in mind.

This round uses all 1,281,167 ImageNet training images. The training file and label manifest hashes match between the original REPA and PFT runs. The first three arms share one 10,000-image validation manifest.

Every 10,000 updates, training saves a checkpoint with the model, EMA, optimizer, update count, and applicable scheduler, selector, and main-process RNG state. The original REPA run successfully wrote a 2.20 GB checkpoint on A100. Resuming restarts the data order because worker data positions are not restored.

## Results and verification

- [Full-precision metrics and evaluation protocol](docs/experiments/results.json)
- [CSV for recalculating the comparisons](docs/experiments/results.csv)
- The curves and fixed samples above come from the original 50k result exports.

This branch includes experiment results, training code, Burst submission and reporting scripts, and regression tests. Large checkpoints, ImageNet data, and raw run logs are excluded from Git. The original REPA baseline uses a pinned official commit, with the nested checkout kept outside the tracked repository.

The full local results are in `results/burst/screen-58714-final/`, `results/burst-extension-50000/final/`, and each arm's `completed/` directory. These directories are excluded from the public snapshot. See [Patch Forcing](patch-forcing/) and the [Torch workflow notes](hpc/torch/README.md) for historical code and instructions. This round ran on **Burst** with course allocation `csci_ga_2271-2026fa`, partition `c12m85-a100-1`, and one A100 per job.

## Reproducing the training code

See [deployment.json](docs/experiments/deployment.json) for file-by-file checks against the training deployment archive. The archive for job array 60097 has SHA-256
`07d95a6f539b2642b397d68809603f4e58696d911a390b1d871c9a50439e101b`.

This branch also includes a fix and regression test for moving RNG state back to the CPU after loading a checkpoint on the GPU. The fix leaves the model, training losses, and jobs already running unchanged.

```bash
# Set up the official REPA checkout at the pinned commit and check its working tree.
bash hpc/burst/setup_repa.sh

# Run the tests in an environment with the project dependencies installed.
python -m unittest discover -s patch-forcing/tests -v

# Print the four experiment budgets and commands without submitting jobs.
python hpc/burst/fourway.py --run-id review
```

- [Four-arm protocol, submission commands, and resume instructions](hpc/burst/FOURWAY.md)
- [Burst setup and historical experiments](hpc/burst/README.md)
- [Single-GPU entry point for the original REPA baseline](hpc/burst/repa_original.py)

The submission scripts retain the verified A100 settings. For future jobs on Burst, use H200 only after confirming partition access, course allocation permissions, and a successful GPU smoke test. Otherwise, use A100 on Burst.
