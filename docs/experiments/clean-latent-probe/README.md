# 100k PFT-B 的干净 latent 读出

Torch 作业 26782986，使用 [25881870 的三个 EMA 模型](../torch-100k/README.md)。检验训练时仅对齐最难的四分之一位置，是否使干净 latent 更容易从中间层线性恢复。

每类选 4 张拟合、2 张测试，共 4000 和 2000 张，与 FID 的 10k 图互斥。固定 VAE 样本、噪声和真实类别条件。每个模型、时间和层独立拟合标准化 ridge，系数 0.001，目标为每个 2×2 latent patch 的 16 个分量。PFT 的 t 为干净信号系数，越小噪声越强。

| t = 0.5 的 MSE ↓ | Uniform | Hard25% | Random25% |
|---|---:|---:|---:|
| 只用带噪 patch | 0.317506 | 0.317506 | 0.317506 |
| 带噪 patch + 第 4 层 | 0.235405 | 0.236497 | 0.235243 |
| 带噪 patch + 第 8 层 | 0.214300 | 0.214416 | 0.214249 |
| 带噪 patch + 第 12 层 | 0.198713 | 0.198725 | 0.198730 |
| 从最终速度还原 | 0.198365 | 0.198346 | 0.198374 |

预设比较为 t=0.5、第 4 层与带噪输入联合读出。Hard25% 减 Uniform 为 +0.001092，图片配对 95% 区间 [+0.000993, +0.001192]。差距在后续层缩小。图中正值代表比 Uniform 误差高，CSV 的 ref_minus_arm 符号相反。单个训练种子的测试图区间不涵盖训练波动。三组均有对齐监督，无法由此估计相对 Vanilla 的收益。

![分层误差差值](summary.png)

[设置](plan.json) · [图片索引](indices.json) · [全部读出和区间](probe.csv) · [运行说明](../../../hpc/torch/mechanism/README.md)

逐图数据保留在 images-*.csv.gz。plan 中 checkpoint 路径相对 PFT_REFERENCE_RESULTS。复现需要原始模型权重，在仓库根目录执行 `bash hpc/torch/mechanism/submit.sh probe`。
