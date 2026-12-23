# When should deep supervision end?

Set `export SBATCH_ACCOUNT=your_slurm_account` in your login shell before submission if your cluster requires an allocation. See [Torch setup](../README.md) for the environment and CUDA keeper paths.

Run one job per training seed. The fixed arm trains to 100k first and immediately writes `fixed.zip`. The optional Stop20 and Medium50 arms then restart independently from the same original 20k checkpoint. Each job uses one H200, 12 CPUs, 160 GB host memory and the shared CUDA keeper for up to 24 hours.

| Training seed | Read-only source under the project root |
|---|---|
| 2025 | `results/repa-paired-2025-27264917` |
| 1002025 | `results/repa-paired-1002025-27264918` |

Provide training-20000.pt, plan.json, indices.json and the 50k and 100k FID JSONs for each source. The fork restores the dual_low model, EMA and AdamW states, then resumes at update 20001 with matched data and noise. Hard-W stays at 0.5. The low-noise block-12 coefficient remains 0.25 for Fixed, drops immediately for Stop20 or tapers to zero by 50k for Medium50. Compare against the original dual_low taper to 30k. The single-head fast30 run is a different experiment.

## Submit and monitor

```bash
cd /scratch/$USER/repa-depth
bash hpc/torch/ablation/submit.sh both
cat hpc/logs/ablation-jobs.tsv
squeue -u "$USER"
tail -n 8 hpc/logs/repa_abl_*.out
```

Use `both --fixed-only` for just the primary arm, or `2025 --smoke` for a separate reduced check with the real source checkpoint. Avoid duplicate submissions. Reserve approximately 25 GB of additional space across both jobs. When the log says `Completed: fixed`, its archive is ready even if the optional arms are running.

```bash
python hpc/torch/ablation/compare.py results/repa-ablate-{2025,1002025}-*/fixed.zip
python hpc/torch/ablation/compare.py results/repa-ablate-{2025,1002025}-*/review-50000.zip --step 50000 --full
python hpc/torch/ablation/compare.py results/repa-ablate-{2025,1002025}-*/review.zip --full
```

Use exact paths if multiple directories match. The planned comparison is the paired mean at 100k of Fixed minus dual_low. Positive favors early removal. Each run uses the same 10k validation images and 50-step EMA sampler. The script accepts directories or review ZIPs.

## Resume after the previous job exits

```bash
bash hpc/torch/ablation/submit.sh 2025 --run-id ORIGINAL_JOB_ID
bash hpc/torch/ablation/submit.sh 1002025 --run-id OTHER_ORIGINAL_JOB_ID
```

Run `python hpc/torch/ablation/test_cpu_ablation.py` with patch-forcing on PYTHONPATH to test schedules, forks and state restoration. See the [completed comparisons](../../../docs/experiments/ablation/README.md).
