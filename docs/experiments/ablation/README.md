# When should block-12 alignment end?

[All scores and paired differences](summary.csv) · [Original paired runs](../paired/README.md) · [Training procedure](../../../hpc/torch/ablation/README.md)

For each seed the four schedules share a Dual Low checkpoint at update 20,000. Block 4 keeps Hard-W alignment at 0.50. Block 12 gives cleaner patches more weight and starts at 0.25. Only the block-12 schedule changes after the fork.

## EMA FID-10K on ImageNet at 256 × 256

All runs use the same 10,000 validation indices and 50 sampling steps. Lower is better. Means give equal weight to the two seeds.

| Block-12 schedule | 50k · 2025 | 50k · 1002025 | 50k mean | 100k mean |
|---|---:|---:|---:|---:|
| Dual Low (Fast30), cosine decay from 20k to 30k | **104.035** | **100.500** | **102.268** | 69.101 |
| Stop20, immediate removal at 20k | 104.447 | 101.144 | 102.796 | — |
| Medium50, cosine decay from 20k to 50k | 104.747 | 101.303 | 103.025 | — |
| Fixed, constant weight | 106.385 | 103.146 | 104.765 | 69.148 |

At 50k both seeds rank the schedules in the same order. Dual Low improves on Fixed by 2.498 FID and on the separate shallow-only Hard4 baseline by 3.104. Dual Uniform averages 102.552 and beats Dual Low on one seed. The benefit of the deep weighting rule remains uncertain.

The planned ablation endpoint was Fixed minus Dual Low at 100k. The differences are +0.153 and −0.058, averaging +0.047. These two runs show no consistent final advantage. Both jobs finished Fixed before cancellation during the extra arms. The dashes mark missing evaluations. The last complete comparison of all four schedules is at 50k.

## Reproduce the comparison

| Seed | Paired job | Continuation job |
|---|---|---|
| 2025 | [27264917](../paired/27264917/) | [27409400](27409400/) |
| 1002025 | [27264918](../paired/27264918/) | [27409401](27409401/) |

Run from the repository root with standard Python.

```bash
python docs/experiments/ablation/summary.py
python hpc/torch/ablation/compare.py docs/experiments/ablation/27409400 docs/experiments/ablation/27409401 --step 50000 --full
python hpc/torch/ablation/compare.py docs/experiments/ablation/27409400 docs/experiments/ablation/27409401 --step 100000
```

The ablation comparison prints Fast30 for the paired arm `dual_low`. The CSV preserves the original arm names. Its `fast30` row is a separate single-head experiment. Each continuation directory contains JSON and CSV records from the 50k review archive, including the completed Fixed evaluations. The extra training logs cover the archived snapshot through 50k.
