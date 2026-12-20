# Difficulty-aware representation alignment

我们在 ImageNet-1K 256×256 上研究两个问题。把对齐监督集中到难去噪的 patch，能否改善生成质量？更换教师或改变监督强度时，PFT-B 的不同层能恢复哪些信息？项目基于 [Patch Forcing](https://github.com/CompVis/patch-forcing) 和 [REPA](https://github.com/sihyun-yu/REPA)。

## 最新实验 · 对齐位置、噪声加权与早停

[中文组会简报（PDF）](docs/experiments/repa-schedule/REPA-brief-zh.pdf) · [六项实验与原始指标](docs/experiments/repa-schedule/README.md) · [FID 汇总](docs/experiments/repa-schedule/schedule-fid.csv)

在这轮 PFT-B 单种子比较中，打乱同图 DINO patch 的空间对应关系使 20k FID 上升 41.29。第 12 层对齐时，偏重低噪声区域的 Low 在 20k 领先，但到 50k 优势消失。Fast30 在 20k 到 30k 步逐步关闭对齐，50k 的 FID 为 **108.03**，比 Vanilla 低 **5.38**。到 100k，本轮已测组中 Vanilla 最低，为 **78.84**。这些结果尚未验证跨种子稳定性或实际 GPU 加速比。

![不同训练预算下的 EMA FID-10k](docs/experiments/repa-schedule/schedule-summary.png)

[深度与信息探针](hpc/torch/depth/README.md) · [教师对照与长训](hpc/torch/extend/README.md) · [噪声加权与提前停止](hpc/torch/schedule/README.md) · [数据核验脚本](docs/experiments/repa-schedule/verify.py)

## 上一轮实验 · 2026-12-16

**20k 步的五组系数对照中，DINO 1.31 的 EMA FID-10K 最低，为 233.36。** Vanilla 为 238.75。增强 DINO 后，第 8 层的干净 latent 读出误差上升，第 12 层下降。浅层重建更准确并不保证终点 FID 更低。各组共享单一训练种子，尚未验证长期收敛或跨种子稳定性。

| 实验与数据 | 作业 | 主要观察 |
|---|---|---|
| [干净 latent 读出](docs/experiments/clean-latent-probe/README.md) | 26782986 | 在旧 100k 模型上，Hard25% 的第 4 层读出落后于 Uniform，差异到第 12 层缩小。 |
| [翻转教师网格](docs/experiments/spatial-flip/README.md) | 26782987 | 翻转后 DINO 的 FID 增加 4.38，随机 MLP 降低 8.84，两组 MLP 都落后于 Vanilla。 |
| [六层信息探针](docs/experiments/information-probe/README.md) | 26820304 | 同一批 20k 模型上，遮挡恢复由第 4 层 MLP 领先转为第 12 层 DINO 领先。 |
| [梯度强度与对齐系数](docs/experiments/gradient-calibration/README.md) | 26820305 | 提高 DINO 系数和降低 MLP 系数分别改善 4.47 和 2.42 FID。实际梯度比例未完全匹配。 |

![系数对照与实际梯度比例](docs/experiments/gradient-calibration/summary.png)

[第一轮脚本与恢复说明](hpc/torch/mechanism/README.md) · [第二轮脚本与恢复说明](hpc/torch/followup/README.md) · [同学的独立 SiT 机制实验](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/tree/a25f7fb/codebase/experiments)

在仓库根目录运行 `python docs/experiments/verify_repa.py`，可用 Python 标准库核对四项实验的源码哈希、样本划分、逐图指标均值与终点 FID 记录。每项保留 plan、图片索引、CSV 和压缩逐图记录。归档省略机器路径、原始日志、训练权重和重复样图。重新跑探针需要相应的原始 checkpoint。

以上四个作业在第 4 层施加对齐监督，探针只改变读取位置。后续 [Depth 实验](docs/experiments/repa-schedule/depth/fid.json) 已直接比较第 4、8、12 层的对齐效果。

## 早期难度选择实验

保持全图 REPA 后，Hard-W 的 100k 终点 EMA FID-10K 为 70.785，Random-W 的 Current FID-10K 为 76.673，分别在对应口径领先。按难度选块在 8–32 步的配对测试中有短期收益，256 步时的整图优势仍不确定。[加权结果、配对探针和早期关系监督提案](docs/experiments/torch-weighted-probes/README.md)

第一轮 Torch 全量 ImageNet-1K 比较了 Uniform 和只监督四分之一位置的 Hard25%、Random25%。该轮 Uniform 的终点 EMA / Current FID-10K 最低，分别为 71.101 / 76.897。[第一轮 10 万步结果、学习曲线及局部诊断](docs/experiments/torch-100k/README.md)

较早的 Burst 初筛采用 FID-1000。五组完成两万步，四组续训至五万步；Hard25% 在当时五万步的 Current 和 EMA FID 均最低。

## 方法与命名

| 本文名称 | 训练方法 | REPA 监督范围 |
| --- | --- | --- |
| baseline | 原始 Patch Forcing B，不加 REPA | 无 |
| uniform | **Patch Forcing + 全量 REPA 风格对齐** | 全部256个 patch |
| hard | Patch Forcing + 难度选择 | 最难的64个 patch |
| easy | Patch Forcing + 难度选择 | 最容易的64个 patch |
| random | Patch Forcing + 随机选择 | 随机64个 patch |

这里已完成实验的 **uniform 不是原始 REPA 论文的独立 SiT 方法**。原始 REPA / SiT-B 已作为新一轮单独对照接入，尚无完成的长训结果可列入下表。

模型的 uncertainty head 预测局部 log variance，经 patch 平均后排序；较大的预测值作为较难 patch。排序分数会 detach，选取本身不通过排序反传梯度。前1000次更新统一使用全量对齐，之后切换为各自选择策略。全部 patch 仍接受去噪训练。

对齐使用冻结 DINOv2-B 的干净图像 patch 特征，投影模型第4个 transformer block 的特征，计算负余弦相似度。Teacher 处理完整图像，对齐网格为16×16。

## Burst 两万步与五万步实验的统一标准

- 数据：ImageNet-1K，256×256；PFT-B 骨干。
- 训练：单张 Burst A100，每次 microbatch16，梯度累积4次，有效 batch64；seed2025；EMA0.9999。
- 评估：固定1000张验证图，每类1张，seed2025；所有组清单哈希一致。
- 生成：50步采样，生成器使用 BF16；Inception 特征提取禁用 autocast，FID 报告值为 FP32。FID 内部协方差计算沿用指标库实现。
- 同时报告 Current（当前训练权重）和 EMA（指数移动平均权重），FID 越低越好。下述 FID-1000 不能直接与论文的 FID-50000 比较。

固定验证清单 SHA256：

```text
56d9864e49516085067efe77fb4fa48a0f5a8e93a0c1b325417e24d7cd6dca61
```

## 两万步：五组初筛

五组均完成20000次 optimizer update、最终 Current/EMA 评估与 checkpoint 导出，退出码均为0。最初 baseline/uniform 的评估导出错误修复后通过重试；三种选择器的成功结果保留。

| 方法 | Current FID-1000 ↓ | EMA FID-1000 ↓ | 训练及评估小时 |
| --- | ---: | ---: | ---: |
| baseline | 190.0985 | 263.7792 | 2.82 |
| uniform | 184.6712 | 266.0961 | 3.24 |
| hard | 182.6015 | 264.4316 | 3.25 |
| easy | 184.0103 | 266.6536 | 3.30 |
| random | 185.2839 | 266.5457 | 3.28 |

两万步时 hard 的 Current FID 最低，baseline 的 EMA FID 最低。此时两个权重口径的排名不同，不能只选择有利的一项来宣布方法有效。easy 只完成这一阶段，没有五万步结果。

## 五万步：四组续训

baseline、uniform、hard、random 各自从原两万步检查点继续训练到**总计50000次更新**。四组均完整通过，源码逐文件及验证清单核验一致。

| 方法 | Current FID-1000 ↓ | EMA FID-1000 ↓ | 两阶段训练及评估合计小时 |
| --- | ---: | ---: | ---: |
| baseline | 157.3638 | 165.9186 | 7.09 |
| uniform | 156.2313 | 157.3286 | 8.10 |
| hard | 152.0721 | 156.3160 | 8.19 |
| random | 156.0777 | 156.8878 | 8.15 |

- hard 的 Current FID 比 uniform 低 **2.66%**，比 random 低 **2.57%**，比 baseline 低 **3.36%**。
- hard 的 EMA FID 比 uniform 低 **0.64%**，比 random 低 **0.36%**。EMA 优势很小，仍需更大评估样本和多个种子验证。
- hard 从两万步的182.6015降到五万步的152.0721，四组也都继续改善；曲线尚不能支持已经收敛的判断。
- 耗时包括训练、阶段验证和保存，排除排队与 GPU 恢复验收。它是本配置的实测墙钟时间，不是通用训练时长或纯训练速度。

![两万步至五万步的 FID 曲线](docs/experiments/assets/fid-curves-20k-50k.png)

左图为 EMA 的阶段评估，右图为两万/五万步 Current 的终点比较，右图连线不代表期间逐点评估。虚线处为两万步续训边界。

续训前各组先通过20000→20002的真实 GPU 恢复验收，再从原始两万步检查点进行主续训。模型、EMA、Adam、scheduler 与 selector 计数器均恢复；旧检查点没有保存全局 RNG 和数据位置，因此四组重启种子及数据顺序。**这一结果不能称为逐位无缝的连续五万步训练。**

## 生成样本

以下为五万步 Current 权重导出的完整首批固定验证样本，没有另行挑选较好的图。两组使用相同验证清单和采样规则。

| PFT + uniform REPA | PFT + hard25% |
| --- | --- |
| ![Uniform 五万步样本](docs/experiments/assets/pft-uniform-current-50k.png) | ![Hard 五万步样本](docs/experiments/assets/pft-hard-current-50k.png) |

图像已出现颜色、纹理和部分物体结构，但仍有明显形状失真与语义不完整。FID 的小幅领先不等于已经获得可靠的生成质量。

## Burst 五万步结果的结论与限制

**当前结果支持继续研究 hard 选择，但不支持宣称稳定胜过原始 REPA 论文方法。** 原始 REPA 的独立长训结果尚未完成，现有五万步对照为 PFT + uniform REPA。

选中 patch 的监督权重也是一个需要拆开的因素。已有选择器实验采用：

```text
uniform: 0.5 × 全部256个 patch 损失之和 / 256
hard:    0.5 × 选中64个 patch 损失之和 / 64
```

因此 hard 每个选中位置的直接 REPA 系数是 uniform 的4倍，未选中位置没有直接对齐损失；这不意味着实际参数梯度一定增大4倍。hard 对 uniform 的收益同时涉及位置选择和局部系数集中。hard 与 random 的选中数及归一化相同，其差距更能反映选取位置的作用。

选择25%的 patch 没有带来已验证的速度优势：Teacher 仍处理整张图。额外三万步阶段，baseline/uniform/hard/random 耗时分别为4.27/4.86/4.94/4.87小时。

目前仅一个训练种子、1000张评估图，没有置信区间或跨种子统计显著性证据。下一步优先验证更大固定评估集和多个训练种子，再判断是否值得增加训练预算。

## Burst 数组 60097 的历史状态

数组60097已提交。**以下为2026-12-06 11:47 EST的最后核验记录，不代表实时状态；没有新长训终点指标纳入上述结果。**

| 组别 | 训练目标 | 固定评估图数 | 最后核验阶段 |
| --- | ---: | ---: | --- |
| Patch Forcing | 100000 | 10000 | GPU验收训练中 |
| 原始 REPA / SiT-B/2 | 100000 | 10000 | GPU验收通过，正式训练已开始 |
| Hard25% | 100000 | 10000 | 等待云节点 |
| Hard25% 不放大局部权重 | 50000 | 1000 | 等待云节点 |

第四组改为 `0.5 × 选中64个损失之和 / 256`，使选中位置的直接系数与全量对齐一致；仅与历史五万步 FID-1000 比较，不与前三组 FID-10000 直接排名。历史续训重启数据顺序的差异也需要保留在解释中。

新一轮训练集为完整1281167张 ImageNet 图像；原始 REPA 与 PFT 已实测训练文件/标签清单哈希一致。前三组共享同一份10000张验证清单。

每10000次更新保留完整训练检查点，包含模型、EMA、优化器、步数以及适用的 scheduler、selector 和主进程 RNG，支持之后继续训练。原始 REPA 已在 A100 上实测写出2.20GB完整检查点。Worker 数据位置不恢复，续训会重启数据顺序。

## 结果附件与复核

仓库中的精简记录：

- [完整精度的指标与评估协议](docs/experiments/results.json)
- [便于复算的 CSV](docs/experiments/results.csv)
- 上方曲线及固定生成样本均来自已下载的五万步结果导出。

本分支同时包含实验结果、训练实现、Burst 提交与报告脚本、回归测试。大权重、ImageNet 数据和原始运行日志不放入 Git。独立原始 REPA 通过锁定官方提交复现，不把嵌套克隆目录直接提交。

完整本地结果保留于 `results/burst/screen-58714-final/`、`results/burst-extension-50000/final/` 和各组 `completed/` 目录；这些目录不随本次 push 发布。历史代码及运行说明可从仓库已有的 [patch-forcing](patch-forcing/) 和 [Torch 工作流记录](hpc/torch/README.md) 查看；本轮实验实际使用 **Burst** 课程账号 `csci_ga_2271-2026fa`、分区 `c12m85-a100-1`，每个任务1张 A100。


## 复现训练代码

训练实现与部署归档的逐文件校验记录见 [deployment.json](docs/experiments/deployment.json)。
对应正在运行的数组60097，部署归档SHA256为
`07d95a6f539b2642b397d68809603f4e58696d911a390b1d871c9a50439e101b`。
本次发布另补上GPU载入checkpoint后的RNG状态转回CPU处理及回归测试；不修改模型、训练损失或当前运行作业。

```bash
# 在仓库根目录恢复独立官方REPA源码（锁定提交并检查工作树）。
bash hpc/burst/setup_repa.sh

# 使用已安装项目依赖的环境验证代码。
python -m unittest discover -s patch-forcing/tests -v

# 仅输出四组预算和实际命令，不提交作业。
python hpc/burst/fourway.py --run-id review
```

- [四组实验协议、提交命令及续训说明](hpc/burst/FOURWAY.md)
- [Burst 环境与历史实验记录](hpc/burst/README.md)
- [原始 REPA 单卡适配入口](hpc/burst/repa_original.py)

当前提交脚本保留已验证的A100设置。后续新任务仅在 **Burst** 核实H200分区、课程权限和真实GPU验收后优先使用H200；不可用时回退A100，不使用Torch平台。
