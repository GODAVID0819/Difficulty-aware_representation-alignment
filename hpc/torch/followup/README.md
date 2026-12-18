# REPA follow-up · NYU Torch

上传 repa-next.tar.gz 到 /scratch/hm2991，保持上一轮 repa-torch 目录不变。新目录包含所需的 PFT 源码和脚本，沿用上一轮 Conda 环境、离线缓存和外部 CUDA keeper。

```bash
cd /scratch/hm2991
tar -xzf repa-next.tar.gz
cd repa-next
bash hpc/torch/followup/submit.sh both
```

只提交其中一个时将 both 换成 info 或 grad。提交前可选用 `bash hpc/torch/followup/submit.sh both --smoke` 做独立小规模 GPU 验收。验收任务各申请 1 小时，使用 32 张拟合图、16 张测试图，分类额外用 32 张，grad 只有两次更新和 64 张图两步采样。验收指标不用于研究结论。

默认账号 torch_pr_111_tandon_advanced。每个任务单卡 H200、12 CPU、160 GB 内存，info 最长 8 小时、grad 最长 24 小时。两个正式任务独立申请资源，可能同时运行。launch.sh 调用原来的 start_cuda_keeper，退出时 stop_cuda_keeper。日志和提交编号在 hpc/logs/。grad 预留至少 30 GB 新空间，旧作业保留不动。

## info · 冻结模型的六层信息读出

只读 /scratch/hm2991/repa-torch/results/mechanism-flip-26782987 的 training.pt、plan.json、indices.json。如已移动目录，提交前设置 `export FLIP_SOURCE=/scratch/hm2991/新的结果目录`。仅有 review.zip 无法运行 info。旧模型的五套 20k EMA 分别是 vanilla、dino、dino_flip、mlp、mlp_flip。读取训练存档每组第二个 state_dict。检查归档步数、模型顺序、验证清单和划分。

第 2、4、6、8、10、12 层使用投影前特征。PFT 时间 t=0.25、0.5、0.75，低 t 表示高噪声。所有探针用空类别标签 1000，避免分类标签泄漏。相比旧实验，本次去除了真实标签条件，干净读出也只使用隐藏特征，请在同一协议内比较。模型不更新，读出器独立拟合，使用标准化 ridge 和 0.001 正则系数。

- clean_mse ↓ 从单个 token 预测对应干净 VAE latent 的 16 个分量。
- dino_cos ↑ 从单个 token 预测同位置单位化 DINOv2-B 特征，报告余弦。DINO 组直接接受过同类监督，须结合分类和上下文结果解读。
- top1、top5 ↑ 全图 token 平均池化后线性预测 ImageNet 类别，值为 0–1 比例。每类 20 张拟合、2 张测试，在验证集内部划分，并非标准 ImageNet 线性评估。
- masked_mse ↓ 每图固定随机 64 个目标位置，其输入全部为纯噪声。其余 192 个位置按指定 t 加噪。只在目标位置训练和评分。
- donor_mse 和 context_gain 用同一个已拟合的上下文读出器，固定噪声和掩码，把可见部分的干净成分替换为同批下一张或上一张图的成分（循环移位一位）。context_gain = donor_mse − masked_mse。正值说明替换同图上下文会损害预测，不能单独说明模型理解语义。上下文还包含局部纹理和 VAE 感受野带来的相关性。

复用此前 4000 张拟合图和 2000 张测试图，分类另外使用 16000 张拟合图，均避开 FID 的 10000 张图。主要比较 t=0.5 的第 4 层 DINO 与 MLP 的 masked_mse 和 top1。其余层和时间为探索性分析。information.csv 是各组均值，paired.csv 为左组减参考组，按 16 张一组估计近似 95% 区间，不包含训练种子波动。每图记录在 images-*.csv。按模型和 t 原子落盘。

## grad · 梯度强度校准实验

重新同步训练五组 PFT-B，各 20k 步。保持相同初始化、训练图片、VAE 样本、时间、噪声、类别丢弃。全局 batch 64，每次 16 张累积 4 次。AdamW 1e-4、1000 步预热、EMA 0.9999。Vanilla 无对齐。dino 和 mlp 沿用 0.5，mlp_019 用 0.19，dino_131 用 1.31。默认 seed 2025 与旧实验一致，三个重跑基线不算独立种子。新种子可用 `bash hpc/torch/followup/submit.sh grad --seed 2026`。

主差值为 MLP 0.19 减 MLP 0.5，以及 DINO 1.31 减 DINO 0.5 的 EMA FID-10K，负值说明改系数后改善。沿用 50 步 Euler、CFG 1、FP32 Inception 和旧的第 4/8/12 层带真实标签读出。包含 fid.json、probe.csv、training.csv、ratios.csv、样图和按图数据。

两组新系数基于先前 15–20k 的梯度比反推，固定不变，实际匹配程度需看 ratios.csv。每个记录点在第一个微批计算对第 4 层特征的加权对齐梯度范数除以速度 MSE 梯度范数，跳过分母为零的点。low_pair 为 MLP 0.19 与 DINO 0.5 的平均比值之比，high_pair 为 DINO 1.31 与 MLP 0.5 的平均比值之比。接近 1 表示该阶段强度相近。若差距仍大，只能按固定系数对照解释。即使范数相近也不能说明梯度方向相同。

## 进度、恢复和取回

```bash
squeue -u "$USER"
cat hpc/logs/followup-jobs.tsv
tail -n 8 hpc/logs/repa_{info,grad}_*.out
ls -lh results/followup-*/
```

若中断，确认旧作业退出后，按首次 Job ID 恢复，保持原来的 seed 和模式。下面数字仅为示例。

```bash
bash hpc/torch/followup/submit.sh info --run-id 12345
bash hpc/torch/followup/submit.sh grad --run-id 12346
```

grad 在第 10 步及之后每 500 步保存五组状态。FID 按完成组恢复。两项均有写锁，不自动重提。每项完成后生成 results/followup-任务名-JOBID/review.zip 和 done.json。取回时把两个 review.zip 分别命名为 info.zip 和 grad.zip。无需传回 training.pt。

CPU 测试命令为 `python -B hpc/torch/followup/test_cpu.py`。
