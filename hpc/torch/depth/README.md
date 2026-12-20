# PFT-B 监督深度与强 DINO 探针

在 Torch 登录节点执行下列命令。保留原 repa-next 目录，直接使用已跑通的 cv-repa-alignment 环境、离线权重、ImageNet SquashFS 和共享 keeper。

```bash
cd /scratch/hm2991
tar -xzf repa-depth.tar.gz
cd repa-depth
bash hpc/torch/depth/submit.sh both
```

也可把 both 换成 depth 或 strong。可选的 GPU 小规模验收命令为 `bash hpc/torch/depth/submit.sh both --smoke`。验收各限一小时，depth 训练 2 步、64 张图采样 2 步，探针小样本仅验证流程，输出目录带 smoke。正式运行需另外提交。若手动 sbatch，请先在仓库根目录执行 mkdir -p hpc/logs。

两个任务独立申请 torch_pr_111_tandon_advanced 下各 1 张 H200、12 CPU 和 160 GB 主存，可能同时运行。launch.sh 在每个分配中 source hpc/torch/cuda_keeper.sh，调用 start_cuda_keeper，退出时 stop_cuda_keeper，日志在 hpc/logs/cuda_keeper_JOBID.log。请确保共享的 keeper 和 qwen38-vllm 环境仍在原位置。

## depth · 24 小时上限

单 GPU 内同步训练七组 PFT-B，各 20k 次更新。vanilla 不对齐。dino_4、dino_8、dino_12 对齐冻结 DINOv2-B。mlp_4、mlp_8、mlp_12 对齐相同的冻结随机 MLP 干净 latent 目标。数字表示第几个 Transformer block 之后接投影头，从 1 开始编号。全图负余弦损失系数固定 0.5。七组共享初始化、增强、VAE posterior 采样、时间、噪声、类别丢弃和评估输入。沿用 seed 2025、16 × 4、AdamW 1e-4、预热 1k 步、EMA 0.9999。与前轮同种子的基线用于核对一致性。

主指标为 EMA FID-10K，50 步 Euler、CFG 1。fid.json 的 interaction_12 = (MLP12 − MLP4) − (DINO12 − DINO4)。负值表示从第 4 层移到第 12 层时 MLP 的相对变化更有利。另看各组与 Vanilla 的差值，以及第 8 层的次要对照。单种子无法估计训练波动。

training.csv 记录目标层以及统一第 4 层的梯度范数和夹角余弦，按记录步首个微批计算。ratios.csv 的 ratio 与 b4_ratio 分别表示上述两个位置的加权对齐梯度范数除以去噪梯度范数，跳过分母为零的点。第 4 层接头的两列应一致。固定系数无法保证不同层的梯度匹配。probe.csv 复用有真实类别条件的 4、8、12 层 latent 读出，另存图片级 CSV 和生成预览。

保留约 40 GB 新的可用空间，七组模型、EMA、优化器和随机教师共同写入 training.pt，原子替换期间需要两份空间。第 10 步及之后每 500 步保存。FID 按整组恢复。

## strong · 8 小时上限

默认只读 /scratch/hm2991/repa-next/results/followup-grad-26820305 下的 plan.json、indices.json、training.pt。若已迁移，在提交前设置 `export GRAD_SOURCE=/scratch/hm2991/实际结果目录`。review.zip 不含训练权重。depth 不依赖这些文件。

直接读取原始 20k EMA 的 vanilla、dino、mlp、mlp_019、dino_131。逐一验证数据划分、系数和步数。置空类别条件，按与上轮信息实验一致的协议，在 t=0.25、0.50、0.75 的第 2、4、6、8、10、12 层拟合独立岭回归。读取干净 latent、DINO 特征、ImageNet 类别和遮挡位置。目标 64 个 patch 用纯噪声，另做换图上下文对照。4000 张拟合，分类另加 16000 张，2000 张测试，排除 FID 图片。

主要比较 t=0.5、第 8 层 DINO 1.31 减 DINO 0.5 的 Top-1 和遮挡 MSE。其他层及 MLP 0.19 减 MLP 0.5 等比较作为探索。information.csv 报告各组均值，paired.csv 的 arm_minus_ref 为前组减参考组，Top-1 越高越好、MSE 越低越好。按 16 张一组聚类的近似 95% 区间不代表跨训练种子差异。每组每个 t 独立保存。

## 进度与恢复

```bash
squeue -u "$USER"
cat hpc/logs/depth-jobs.tsv
tail -n 8 hpc/logs/repa_{depth,strong}_*.out
ls -lh results/repa-*/
```

如中断，先确认原作业已退出，然后用首次提交时的 Job ID 和原配置重提对应任务。不会自动重提。下面数字仅为示例。

```bash
bash hpc/torch/depth/submit.sh depth --run-id 12345
bash hpc/torch/depth/submit.sh strong --run-id 12346
```

两个目录 results/repa-depth-JOBID/ 和 results/repa-strong-JOBID/ 完成后各含 done.json、review.zip。下载两个 review.zip 即可，保留服务器 training.pt。若更换训练种子，用新的目录运行 `bash hpc/torch/depth/submit.sh depth --seed 2026`。离线 CPU 逻辑测试入口为 `python -B hpc/torch/depth/test_cpu.py`。
