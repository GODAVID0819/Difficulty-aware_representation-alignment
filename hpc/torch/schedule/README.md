# Block 12 的噪声加权和提前停止对齐

将整个 schedule 目录复制到 Torch 原项目 hpc/torch/ 下。保留原来的 depth、extend、patch-forcing、共享 keeper 和 results/repa-depth-26997680。两个作业各用一张 H200，最长 24 小时。同一作业内各实验组共享输入、噪声、标签和数据顺序。每次启动都会调用 start_cuda_keeper，退出时执行 stop_cuda_keeper。

## 提交

```bash
cd /scratch/hm2991/repa-depth
bash hpc/torch/schedule/submit.sh both
cat hpc/logs/schedule-jobs.tsv
squeue -u "$USER"
tail -n 6 hpc/logs/repa_{noise,early}_*.out
```

只提交一个任务时，将 both 换成 noise 或 early。可单独用 both --smoke 测试两次更新和缩小版评估。Early 的 smoke 也会读取原始 20k 权重，并用 25k 和 50k 的系数验证开关。Smoke 输出使用独立目录，不纳入正式比较。

## Noise

从头训练至 50k，20k 和 50k 评估 EMA FID-10k。主要比较 50k 的 high 减 uniform，同时保留 vanilla。每个 patch 的 t 表示 clean 比例。所有对齐组外层系数均为 0.5。

| 组 | patch 原始权重 |
| --- | --- |
| vanilla | 关闭 |
| uniform | 1 |
| high | 1 − t |
| mid | 4t(1 − t) |
| low | t |
| high_only | t < 0.5 时取 1，其余取 0 |

每个微批次在 16 张图的全部 256 个 patch 上统一归一化到均值 1。若整个微批次没有符合条件的 patch，对齐项为零。training.csv 的 patch_mean、active_fraction、weighted_t 以及梯度诊断记录所采样更新的首个微批次。align_grad 已包括外层系数。关闭对齐后梯度诊断留空。均值归一化不保证梯度相等。

## Early

从 26997680 的 training.pt 读取 DINO 12 的模型、EMA 和 AdamW，三个分支独立续训至 100k。stop20 从 20001 步起关闭对齐，fast30 和 medium50 从 20k 开始分别在 30k、50k 余弦衰减至零。关闭后继续训练 diffusion 和 uncertainty 目标。50k 后不再计算 teacher。

如原始结果目录搬迁，可在提交前 export DEPTH_SOURCE 指向含 training.pt、indices.json 和 plan.json 的原 20k 目录。不能使用 100k 权重。reference-long.json 来自上一轮 27083726 的两次 FID，正式运行核对 20k 实验元数据和验证索引。新结果在 fid 字段，历史对照在 historical_fid 字段。主要比较是 100k 的 stop20 减历史 vanilla，负值更好。final probe 以内部分支 stop20 为参考。

## 恢复与交付

每 500 步原子替换 training.pt。确认原作业已经退出后，用首次提交的 ID 恢复同一任务。若原任务是 smoke，也需加 --smoke。不要在续跑前改动训练源文件。

```bash
bash hpc/torch/schedule/submit.sh early --run-id ORIGINAL_EARLY_JOB_ID
bash hpc/torch/schedule/submit.sh noise --run-id ORIGINAL_NOISE_JOB_ID
```

输出在 results/repa-noise-JOBID 和 results/repa-early-JOBID。每个里程碑生成 fid-步数.json。最终 fid.json 后还会运行逐图 probe，请等日志出现 Completed 再下载各自的 review.zip。检查点仅保留在 Torch。CPU 测试可在有项目依赖的环境运行 python -B hpc/torch/schedule/test_cpu_schedule.py。
