# PFT-B 的对齐深度、教师信号与训练阶段

[三页中文简报](REPA-brief-zh.pdf) · [各步数 FID](schedule-fid.csv) · [梯度统计](schedule-gradients.csv) · [逐图配对 MSE](schedule-paired-mse.csv)

**20k 步时，优先对齐低噪声 patch 的 Low 最好。50k 步时，提前结束对齐的 Fast30 最好。100k 步时，本轮测到的最低 FID 仍来自 Vanilla。** Low、Mid、High、High Only 仅训练到 50k。不同训练预算的最优值来自不同策略，未串成一次训练。

![各预算下的 EMA FID-10k 及相对 Vanilla 的差值](schedule-summary.png)

## 六个作业与预设比较

| 作业 | 设计与数据 | 主要结果 |
|---|---|---|
| 26997679 [Strong](strong/) | 复用 [26820305](../gradient-calibration/) 的 20k、Block 4 权重。[探针](strong/information.csv) · [配对差值](strong/paired.csv) | 在 t=0.5、第 8 层，DINO 1.31 相对 0.5 的 Top-1 差 0.00 个百分点，遮挡 MSE 增加 0.00870。 |
| 26997680 [Depth](depth/) | 20k，在第 4、8、12 层分别对齐 DINO 或冻结随机 MLP。[FID](depth/fid.json) | 由第 4 层移至第 12 层，DINO 降 13.74，MLP 降 0.66。两种教师的变化量之差为 13.08。 |
| 27083725 [Targets](targets/) | 第 12 层，系数 0.5，20k。[FID](targets/fid.json) | 同图打乱位置相对正常 DINO 增加 41.29。广播全图均值增加 47.87。错图增加 16.73。 |
| 27083726 [Long](long/) | 从 Depth 的 Vanilla 和 DINO 12 续训。[50k](long/fid-50000.json) · [100k](long/fid.json) | 100k 时，Fade80 相对 Fixed 降 3.46，仍比 Vanilla 高 0.67。 |
| 27194838 [Noise](noise/) | 从头比较四种噪声权重、等权对齐和 Vanilla。[20k](noise/fid-20000.json) · [50k](noise/fid.json) | 预设比较 High 减 Uniform 在 50k 为 −0.79。探索性比较 Low 减 Uniform 从 20k 的 −6.28 变成 50k 的 +0.37。 |
| 27194839 [Early](early/) | 从 Depth 的同一份 DINO 12 检查点分叉。对照来自 Long。[50k](early/fid-50000.json) · [100k](early/fid.json) | 预设比较 Stop20 减 Vanilla 在 100k 为 +0.33。Fast30 在 50k 比 Vanilla 低 5.38，比 Fixed 低 5.57。 |

## 怎样读这些结果

- 统一训练设置为 ImageNet-1K 256×256、PFT-B、有效 batch 64、seed 2025、EMA 0.9999。采样使用 50 步 Euler 和固定的 10,000 张验证图，每类 10 张。FID 越低越好。Strong 只做探针。
- 本轮 Uniform 对应第 12 层、DINO 系数 0.5，即 Long 中的 Fixed（`dino_12`）。Noise 和 Long 在 50k 的两组共同基线 FID 完全相同。更早 [Torch 100k](../torch-100k/) 使用其他设置，未并入这里的排名。
- `t` 是干净信号系数。High、Mid、Low、High Only 的原始权重为 1−t、4t(1−t)、t 和指示量 t<0.5。每个微批在全部图片与 patch 上归一化到平均权重 1。因此 Low 也改变了图片间的监督分配，尚不能单独归因于图内选择。
- Stop20 关闭对齐后继续训练生成模型。Fast30、Medium50、Fade80 从 20k 开始余弦衰减至各自指定步数，Boost 从 20k 到 25k 线性增至 1.31。减少教师调用不等于同比减少 GPU 小时。
- 50k 探针对应 Noise，100k 探针合并 Early 和 Long。每个模型用相同的 2,000 张测试图。表中 `final_velocity` 是从速度恢复出的干净 latent 误差。配对区间用均值差加减 1.96 倍逐图差的标准误，仅反映固定模型的样本差异。Strong 的区间按原始程序分组计算。探针在整图使用相同 t，无法直接验证混合噪声下跨 patch 的信息传递。
- 梯度汇总使用每 100 步的首个微批，按 5k 分段。范数比是加权对齐梯度范数除以去噪 MSE 梯度范数，再对有效记录取平均。缺失值表示未采集或没有对齐信号。所有结论仅基于一个训练种子。

## 复核与复现

在仓库根目录执行 `python docs/experiments/repa-schedule/verify.py`。脚本使用 Python 标准库核对源码哈希、样本索引、压缩逐图记录和 FID 汇总。它核验已保存的指标，未重新生成图像。子目录保留各次作业的设置、索引、逐图 CSV（gzip）与标量结果。计划中的源目录改用相对标识，省略时间戳、训练权重、原始日志和采样预览。

1. [Depth 与 Strong](../../../hpc/torch/depth/README.md) 分别训练深度对照和读取上轮模型。请保留 Depth 的 training.pt。
2. [Targets 与 Long](../../../hpc/torch/extend/README.md) 分别训练目标对照和从 Depth 的 20k 权重分叉。
3. [Noise 与 Early](../../../hpc/torch/schedule/README.md) 分别从头训练权重对照和从同一 Depth 权重分叉。使用不同权重或种子复现时需要同步更换历史对照，不能沿用旧数值。

下一步建议先对比 Low 与 Uniform 在相同 Fast30 策略下的 50k 结果，记录 GPU 小时并补独立种子。另做逐图归一化对照，区分图内 patch 和整图难度的影响。
