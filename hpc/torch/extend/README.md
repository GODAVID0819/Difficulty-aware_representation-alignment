# Block 12 experiments

Sync hpc/torch/extend alongside hpc/torch/depth and patch-forcing. Keep the old results directory intact. Run from the project root on Torch.

```bash
bash hpc/torch/extend/submit.sh both --smoke
bash hpc/torch/extend/submit.sh both
cat hpc/logs/extend-jobs.tsv
tail -n 8 hpc/logs/repa_{targets,long}_*.out
```

Each job starts and stops the shared CUDA keeper. Smoke runs exercise two updates, reduced evaluation and both schedule endpoints without reading the old checkpoint. Each production job requests one H200 for up to 24 hours. Use targets or long in place of both to submit one job.

- targets trains six arms from scratch to 20k. The primary contrast is shuffled minus intact DINO FID. Shuffling permutes the tokens independently per image and update. Global mean broadcasts the mean patch vector. Wrong image rolls the microbatch by one with spatial indices unchanged. Random MLP uses the previous frozen projection.
- long starts from /scratch/hm2991/repa-depth/results/repa-depth-26997680/{training.pt,indices.json,plan.json}. Override DEPTH_SOURCE for another location. Vanilla resumes vanilla. Three copies of DINO 12 use constant 0.5, cosine decay from 0.5 at 20k to zero at 80k, or linear growth to 1.31 at 25k followed by constant alignment. Primary contrast is fade minus fixed FID at 100k. Boost is exploratory. Use --fresh if the original files are unavailable. This trains all four from zero with identical DINO schedules through 20k.

Both use seed 2025, batch 64, EMA 0.9999, 50 sampling steps and the same 10k validation images. Check fid-50000.json for long and fid.json for final scores. Negative minus_dino12 favors the variant. Probe differences use DINO 12 as reference. Return results/repa-{targets,long}-JOBID/review.zip for each run.

Resume with bash hpc/torch/extend/submit.sh long --run-id ORIGINAL_JOB_ID using the original flags and unchanged code. The latest checkpoint is replaced every 500 updates. Evaluation resumes by arm. Keep training.pt on scratch.
