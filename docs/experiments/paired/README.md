# Temporary deep supervision with persistent block-4 alignment

[Training procedure](../../../hpc/torch/paired/README.md) · [Job 27264917](27264917/) · [Job 27264918](27264918/) · [Continuation design](../../../hpc/torch/ablation/README.md)

This archive includes the original plans, validation indices, training metrics, and per-arm FID records. The [temporal ablation archive](../ablation/README.md) reports both seeds and their means. The planned paired comparison can be reproduced independently from the repository root.

```bash
for step in 20000 50000 100000; do
  python hpc/torch/paired/compare.py docs/experiments/paired/27264917 docs/experiments/paired/27264918 --step "$step"
done
```

The 50k low_fast30 and fast30 branches ended as planned. The four block-4 branches completed 100k updates. Lower FID is better. The additional fixed-loss ablation requires the original 20k checkpoint on the cluster. No model weights or private evaluation images are included here.
