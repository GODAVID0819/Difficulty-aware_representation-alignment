# 翻转教师网格会怎样影响生成质量？

Torch 作业 26782987。PFT-B 从相同初始化训练 20k 次更新，seed 2025，batch 64，第 4 层全图负余弦对齐，系数 0.5。各组使用同一训练图片、增强、VAE 采样、噪声、时间和类别丢弃。教师为冻结 DINOv2-B 或对干净 latent patch 做 16 → 1024 → GELU → 768 映射的冻结随机 MLP。

每图随机水平或垂直翻转教师的 16×16 网格，保留 token 集合、有效秩、曼哈顿距离分组及 LDS。学生输入和速度标签保持不变。下表为 EMA 0.9999、50 步 Euler、CFG 1、固定 10k 图片、FP32 Inception 的结果。点击组名可查看相同采样顺序的首批图片。

| 组别 | FID-10K ↓ | 第 4 层 MSE ↓ | 第 12 层 MSE ↓ |
|---|---:|---:|---:|
| [Vanilla](vanilla.png) | 238.75 | 0.24190 | 0.22393 |
| [DINO](dino.png) | 237.83 | 0.25024 | 0.22144 |
| [DINO 翻转](dino_flip.png) | 242.21 | 0.25405 | 0.22285 |
| [MLP](mlp.png) | 248.55 | 0.23202 | 0.22459 |
| [MLP 翻转](mlp_flip.png) | 239.71 | 0.23752 | 0.22380 |

翻转减正确对应的 FID 在 DINO 为 +4.38，在 MLP 为 −8.84。MLP 两组均落后于 Vanilla。错配可能改变目标的可预测性和梯度强度，尚不能据此认定翻转本身有益。MLP 在 t=0.5 的浅层联合读出最准确，FID 却最高。读出协议见[干净 latent 探针](../clean-latent-probe/README.md)。

![两类教师翻转对照](summary.png)

[设置](plan.json) · [图片索引](indices.json) · [训练记录](training.csv) · [FID](fid.json) · [读出](probe.csv) · [运行说明](../../../hpc/torch/mechanism/README.md)

在仓库根目录执行 `bash hpc/torch/mechanism/submit.sh flip`。保留生成的 training.pt 供[六层探针](../information-probe/README.md)使用。逐图数据见 images-*.csv.gz。
