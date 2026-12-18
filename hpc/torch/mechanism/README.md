# Torch 上的两项 REPA 机制实验

独立包使用桌面仓库 f50d562 的 patch_flow 代码和 25881870 的 PFT-B 配置。解压后直接在根目录操作。无需访问另一位同学的 SiT 目录。项目、环境、模型缓存和历史权重都沿用 hm2991 的 scratch 路径。

## 提交

```bash
cd /scratch/hm2991
tar -xzf repa-torch.tar.gz
cd repa-torch
bash hpc/torch/mechanism/submit.sh both
```

这会独立提交两个单卡任务。只需要一个时，将 both 换为 probe 或 flip。等价的手动提交方式如下，和上面的命令二选一。

```bash
mkdir -p hpc/logs
sbatch hpc/torch/mechanism/probe.sbatch
sbatch hpc/torch/mechanism/flip.sbatch
```

可选的快速验收命令为 `bash hpc/torch/mechanism/submit.sh both --smoke`。每项单独分配 GPU。probe 使用 32 张拟合图和 16 张测试图，flip 只跑 2 次更新和 64 张图的 2 步采样。输出目录带 smoke，指标只用于验收。

- 每个任务请求 torch_pr_111_tandon_advanced、1 张 H200、12 CPU、160 GB 主存。probe 上限 4 小时，flip 上限 24 小时。上限不是完成时间估计。
- 使用 /scratch/hm2991/conda/envs/cv-repa-alignment 和默认 Singularity 镜像。挂载 Torch 只读 ImageNet train、val。VAE、DINOv2 和 Inception 依赖现有离线缓存。
- 两个任务通过 launch.sh 调用 hpc/torch/cuda_keeper.sh 的 start_cuda_keeper，退出时调用 stop_cuda_keeper。沿用原脚本的 Python、keeper 路径、阈值和保留量，启动失败会退出。日志在 hpc/logs/cuda_keeper_JOBID.log。
- probe 读取 /scratch/hm2991/torch-imagenet-alignment-669ccde/results/torch。迁移过旧作业时，可在提交前 export PFT_REFERENCE_RESULTS 指向包含 alignment-25881870-train-* 的目录。只加载你自己可信的 Lightning 文件。若只保留了 Uniform，可运行 `bash hpc/torch/mechanism/submit.sh probe --arms uniform`，此时只能比较层和噪声强度。
- flip 不需要历史训练 checkpoint。五组共同保存一次约 11 GB，原子替换时同时占用两份空间。建议预留至少 30 GB 可用 scratch。

## 任务 1 · 冻结模型的干净 latent 读出

读取已有 Uniform、Hard25%、Random25% 的 100k EMA。固定 10k FID 图片之外，每类 4 张用于拟合、2 张测试，共 4000/2000 张，按图分组。各模型共享相同 VAE posterior 样本、噪声和标签。每个 t 单独拟合标准化 ridge，系数 0.001，截距不正则化。PFT 的 t 表示干净信号系数，0.25 比 0.75 更吵。所有 patch 在测试时使用同一 t。

主读数为 t=0.5、第 4 层的 noisy+h4 测试 MSE，相对 Uniform 的配对差。另报第 8、12 层、单独的投影前特征、只用带噪 latent 的线性基线和最终速度还原。方向余弦越高越好，模长 MAE 越低越好。ref_minus_arm 为正代表当前组 MSE 更低，noisy_minus_reader 为正代表超过线性输入基线。95% 区间用独立测试图片上的配对差近似计算，不反映训练种子波动。三组都接受过对齐监督，Vanilla 对照在任务 2。

## 任务 2 · 教师目标与当前位置的对应关系

五组从同一随机初始化同步训练，每组 20,000 步。共用训练图、随机增强、VAE 样本、时间、噪声和类别丢弃。每组 batch 16 × 4，AdamW 1e-4，1000 步线性 warmup，梯度裁剪 1，EMA 0.9999。保留 PFT 去噪和不确定性损失，非 Vanilla 分支额外施加第 4 层全图负余弦损失，系数 0.5。五组都有相同架构，Vanilla 不调用投影头。

| 组 | 监督目标 |
| --- | --- |
| vanilla | 无对齐 |
| dino / dino_flip | 冻结 DINOv2-B 原始目标 / 翻转目标 |
| mlp / mlp_flip | 相同干净 latent patch 的冻结随机 MLP 原始目标 / 翻转目标 |

MLP 为 16 → 1024 → GELU → 768，无偏置。每图独立随机选水平或垂直轴，两种教师共用同一轴。只翻转教师输出，完整保留网格距离分组、LDS 和 token 集合。第一微批在日志点记录第 4 层速度 MSE 与加权对齐损失对特征的梯度范数及夹角余弦，零梯度时余弦留空。training.csv 是抽样记录，首步学习率为零。

终点复用任务 1 的读出和同一个 FID-10K 图集，50 步 Euler，EMA，CFG 1，Inception FP32。主比较为两种 flip FID 减去各自正确对齐 FID。先检查正确对齐是否优于 Vanilla。若只有错配变差，证据仅支持错配有害。20k 单种子为早期筛查，勿与 SiT-XL/2 或 FID-50K 横向比较。

## 恢复与取回

```bash
squeue -u "$USER"
cat hpc/logs/mechanism-jobs.tsv
# 将 12345 替换为原任务首次提交的 Job ID，确认旧任务已退出
bash hpc/torch/mechanism/submit.sh flip --run-id 12345
bash hpc/torch/mechanism/submit.sh probe --run-id 12346
```

flip 在第 10 步以及之后每 500 步原子保存五组模型、EMA、优化器和固定教师 MLP。每步按索引重建训练数据和随机抽样。两项实验都跳过已完成的整组读出，FID 按整组恢复。使用相同代码、输入、seed、模式及原 run ID。用文件锁阻止同一目录的并发写入。不会自动重提作业。

结果在 results/mechanism-probe-JOBID/ 和 results/mechanism-flip-JOBID/。完成后各有 review.zip、done.json。取回两个 review.zip 即可，压缩包包含 probe.csv、按图数据、实验设置，flip 另含 training.csv、fid.json 和配对样图。无需传回 training.pt。若重跑不同种子，请用新任务编号，例 `bash hpc/torch/mechanism/submit.sh flip --seed 2026`。此 seed 只影响训练，测试集、探针输入和 FID 采样保持固定。

离线逻辑测试可运行 `python -B hpc/torch/mechanism/test_cpu.py`，需要与项目匹配的 PyTorch、torchvision、timm、OmegaConf、einops 和 jaxtyping。
