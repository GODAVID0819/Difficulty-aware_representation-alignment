# Direct LDS across SiT-XL/2 blocks

The figure displays the `trajectory_online` run. It loads the online parameters
(`model`) of the 101k Direct LDS checkpoint trained with λ = 0.01 in
`20261207_sit_100k_lds_finetune/runs/20261207_100k_to_101k/0.01/latest.pt`.
The earlier `trajectory` run used the `ema` parameters of the same checkpoint.
Vanilla, REPA and iREPA retain their original 100k EMA measurements from
`20261207_spatial_lds_without_repa/main/layer-model-lds.csv`.
Direct comparisons across the four curves therefore mix weight types and
training budgets. The two Direct LDS runs differ only in weight selection.

The worker replays the original 2,000 class and noise-seed pairs in batches of
16 on one GPU. It uses the same 50-step Euler sampler with guidance scale 1,
BF16 model forwards and FP32 cosine similarities. For each of the 28 blocks,
it averages LDS over the final 10 calls (t = 0.20 through 0.02) and then over
trajectories. The shuffle and centering tests use separate fixed inputs and
online weights.

## Outputs

Each run has its own `jobs.tsv` under `runs/trajectory_online/` or
`runs/trajectory/` recording both worker and monitor IDs.
Each file in `shards/Direct_LDS/` contains sample IDs, labels and seeds in
`ids` and per-trajectory means in `scores`. The online shards also store the
full [16, 50, 28] array in `lds`, the time grid in `t`, and the checkpoint
key in `state`. The worker validates and reuses
completed shards on restart. It writes `layer-model-lds.csv` and `done.json`
after checking all 125 shards and reproducing the archived Vanilla curve.

From the project root, regenerate either figure from the summaries without sampling.

```bash
python reports/plot_spatial_similarity.py
python reports/plot_spatial_similarity.py \
    --layers codebase/experiments/20261222_sit_lds_layers/runs/trajectory/layer-model-lds.csv \
    --output /tmp/spatial_similarity_ema.pdf
```
