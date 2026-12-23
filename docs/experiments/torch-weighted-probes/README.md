# Full coverage with more weight on difficult patches

Job 25999023 trained two policies and reused Uniform from 25881870. After the 1k warmup, Hard-W gives weight 1.75 to the most uncertain quarter of tokens, 0.75 elsewhere. Random-W chooses the same number uniformly at random. Mean weight is one.

| 100k updates | EMA FID-10K | Current FID-10K |
|---|---:|---:|
| Hard-W | **70.785** | 77.114 |
| Random-W | 71.319 | **76.673** |
| Uniform | 71.101 | 76.897 |

Hard-W leads eight of ten EMA checkpoints. The ordering changes for online weights. See [training scores](weighted-fid.csv) and the [original coverage experiment](../torch-100k/README.md).

## Paired continuations

Start from identical online Uniform weights and AdamW states. Train on the same images and noise and compare velocity MSE on a held-out batch. All differences below are in millionths of MSE. Positive means the second policy had lower error.

- [One step](one-step.csv), job 26069359. At 100k, Random-W minus Hard-W was -9.50 with paired standard error 1.40 over 32 trials.
- [Short probe](short-probe.csv), job 26078738. At 20k, 60k and 100k, use 64 trials per start. The equal-start mean changes from -5.63 at one step to +7.48 at eight steps, with a paired 95% interval of [3.52, 11.44].
- [Long probe](long-probe/summary.csv), job 26108526. Each of 16 trajectories uses the same 128 validation images across starting points and policies. The 2,048 unique images cover all classes and are disjoint from FID. Average across starting points before computing paired intervals across trajectories.

Matched Random copies the Hard-W counts in each of four noise bins per image. Within-bin Hard selects the hardest tokens under quotas proportional to bin size. Both pick 64 tokens.

| Extra updates | Random minus Within-bin Hard | Matched Random minus Hard-W |
|---:|---:|---:|
| 1 | -6.24 [-9.47, -3.01] | -5.66 [-8.20, -3.12] |
| 8 | +10.98 [3.40, 18.57] | +10.22 [2.96, 17.47] |
| 32 | +10.55 [2.99, 18.12] | +9.11 [1.83, 16.39] |
| 64 | +4.19 [-7.69, 16.08] | +0.06 [-9.17, 9.29] |
| 128 | -3.63 [-18.66, 11.40] | -1.72 [-14.99, 11.56] |
| 256 | +5.03 [-5.46, 15.53] | +2.02 [-7.94, 11.98] |

The prespecified primary endpoint was the first contrast at 256 updates. Its interval includes zero. The early benefit may be transient. These intervals describe short continuations of shared checkpoints.

[Plan](long-probe/plan.json) · [Trials](long-probe/trials.csv.gz) · [Cases](long-probe/cases.csv) · [Matched samples](figures/paired-samples.jpg) · [Timeline](figures/paired-timeline.jpg) · [All example grids](figures/)

## Proposed follow-up

Continue three copies of the same 20k Uniform checkpoint to 50k. Keep full-grid alignment in every arm. Compare no relation loss with matching teacher token relations on 64 random versus 64 hard positions, using the same per-image noise-bin quotas. This proposal has no reported outcome.
