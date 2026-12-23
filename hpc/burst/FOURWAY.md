# Four-way comparison of original REPA and Patch Forcing

The following is a separate experiment plan. Do not relabel historical 50k measurements as outcomes of these jobs.

| Array | Model and objective | Alignment |
|---|---|---|
| 0 | PFT-B velocity and uncertainty | None |
| 1 | Upstream SiT-B/2 and SILoss with one image time | Full grid at 0.5 |
| 2 | PFT-B hard quarter | Selected loss sum times 0.5 divided by 64 |
| 3 | PFT-B hard quarter, unscaled | Same selected loss divided by 256 instead of 64 |

Both hard variants use full coverage for the first 1k updates. The fourth arm preserves each selected token's original coefficient, leaving 0.125 effective total weight. The third retains total weight 0.5. The selected count, mask and denoising objective are shared.

## Implementation and budgets

The adapter in repa_original.py loads a separate [upstream REPA](https://github.com/sihyun-yu/REPA) checkout from repa-original. repa_upstream.json pins the upstream files by SHA-256. The adapter uses the upstream model, loss, encoder loader and sampler with a shared validation manifest. SiT-B and PFT-B differ in time sampling and uncertainty modeling. Their difference cannot isolate the alignment policy alone.

The full plan uses 100k updates and 10k evaluation images for arms 0 through 2. The fourth uses 50k and 1k. Compare matched budgets and sample sizes. Use the Burst portal and the course account for these commands. Prepare the upstream checkout with network access, inspect the dry run, then submit from the uploaded checkout.

```bash
bash hpc/burst/setup_repa.sh

python hpc/burst/fourway.py --run-id fourway-review

mkdir -p hpc/logs
export PFT_PROJECT_ROOT="$PWD"
sbatch --export=ALL,PFT_PROJECT_ROOT hpc/burst/fourway.sbatch
```

## Collect and compare

```bash
python hpc/burst/compare_fourway.py \
  --root results/burst --run-id fourway-ARRAY_ID \
  --output results/burst/fourway-ARRAY_ID-final
```

Keep checkpoints separate from reports. A short acceptance run or small FID cohort is for debugging. For continuation, restore the original configuration, step, optimizer and EMA state.

```bash
bash hpc/burst/run_comparison.sh \
  --experiments imnet-pft-b-repa-hard-unscaled \
  --resume-run results/burst/fourway-ARRAY_ID-main-3/imnet-pft-b-repa-hard-unscaled \
  --steps 100000 --validation-every 10000 --checkpoint-every 10000 \
  --samples-per-class 1 --compare-current-ema --run-id unscaled-50k-to-100k
```
