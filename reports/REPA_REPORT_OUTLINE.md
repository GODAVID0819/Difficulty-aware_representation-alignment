# What Makes Representation Alignment Useful for Diffusion Transformers?

**ICLR 风格研究报告大纲**　｜　证据截至 2026 年 12 月 21 日

**核心问题**　REPA 把干净图像的特征提供给正在去噪的中间层。哪些信息能改善生成，应该在什么位置、什么训练阶段提供？

**建议主张**　在已测条件下，单独提高学生特征的局部空间相似性，或优先监督最难去噪的位置，都未带来稳定的生成收益。对 DINO 目标而言，保留图像与位置的对应关系很重要。收益的大小和方向还随对齐层及训练预算变化。VAE 和 RAE 的推理实验进一步提示，端点附近的小扰动和跨类别插值可以表现得很不一样。

**正文结构**　1. Introduction → 2. Related Work → 3. Experiments → 4. Conclusion。Abstract、References 和附录不参与正文编号。实验设置、所有定量结果、图表、解释和局限都放在第 3 节。附录提供复现细节、完整曲线和原始记录索引。

## Abstract

用五句话完成摘要。

1. 介绍中间层对齐的收益，以及尚不清楚的部分，即哪些监督信息真正有用。
2. 说明在 ImageNet-256 上，用 SiT-XL/2 和 PFT-B 分别干预空间相似性、教师目标、监督位置和训练时段。
3. 概括两项互补的发现。提高学生的局部空间相似性未带来稳定收益，保持教师空间统计却改变位置对应也会影响生成。
4. 点明训练预算会改变结论。提前关闭对齐的中期优势在更长训练后消失。
5. 落在有条件的结论上。评估对齐目标时，应同时看它传递的图像内容、作用的网络深度以及训练阶段。

摘要优先使用受控训练证据。猫狗插值适合作为全文后段的探索性结果。

## 1. Introduction

**第一段写现象。** 从 REPA 让扩散网络中间层预测干净图像表征讲起。用一句话说明对齐能够改善早期生成表现，随后提出核心问题。教师提供的哪些信息使这种监督有用？SiT 的定量参照和权重差异放在第 3.4 节。

**第二段提出可区分的解释。** 如果邻近 patch 的相似性足以解释收益，直接奖励这种结构应当有帮助。如果同一张图上的位置对应也很重要，那么即使保留教师的空间统计，改变监督位置仍可能影响生成。两种预测在第 3 节的 Figure 1 中并列检验。

**第三段写研究路径。** 从“哪些 patch 值得更多监督”出发，依次检验局部相似性、目标内容、监督深度和训练阶段。最后追问，当生成空间本身包含视觉语义时，模型对输入扰动的响应会怎样变化？

**结尾列三项贡献。**

- 用直接优化、打乱和翻转三种实验，区分空间分数、图像依赖性和位置对应。
- 用干净目标替换、分层读出和对齐深度实验，比较不同监督能恢复哪些信息，以及这些信息和 FID 的关系。
- 用难度分配、噪声加权和提前关闭对齐的配对实验，报告收益随训练时间的变化。把潜空间扰动作为延伸分析。

## 2. Related Work

建议分四段，每段用一个尚未解决的问题收尾。

| 小节 | 文献定位 | 本报告推进的问题 |
| --- | --- | --- |
| 2.1 Representation alignment | [REPA](https://arxiv.org/abs/2410.06940) 在扩散网络中间层对齐干净图像特征。[iREPA](https://arxiv.org/html/2512.10794v1) 研究教师特征的空间结构与生成质量的关系。 | 跨教师的相关性，能否直接转化为学生的有效训练目标？ |
| 2.2 Patch difficulty and context | [Patch Forcing](https://arxiv.org/abs/2604.19141) 研究局部去噪难度、上下文和采样分配。 | 高去噪误差是否也预测额外对齐监督的边际收益？ |
| 2.3 Supervision from clean latents | [SRA 2](https://arxiv.org/abs/2601.17830) 使用现有 VAE 特征监督中间层。 | 去掉额外视觉教师后，哪些收益仍然存在？ |
| 2.4 Representation autoencoders | [RAE](https://arxiv.org/abs/2510.11690) 用预训练表示作为生成空间。[RAEv2](https://arxiv.org/html/2605.18324v2#S2.SS3) 把同空间对齐写成浅层干净特征预测，并用于内部引导。 | 表示本身富含语义时，跨类别插值与局部噪声响应有何不同？ |

相关工作中要明确，本文直接优化的是学生层的 LDS。iREPA 中关于不同教师特征的统计关联是实验动机。本文没有否定该关联。

## 3. Experiments

**开场段**　我们先检验去噪难度能否帮助选择监督位置，再研究对齐目标需要保留的空间结构与图像内容。随后改变对齐层和训练日程，检验前述收益依赖哪些条件。最后通过配对扰动，考察这些模型在推理时如何响应局部编辑和跨类别插值。

| 小节 | 核心任务 | 建议图表 |
| --- | --- | --- |
| 3.1 Experimental Setup | 说明共同目标、模型、测量方式和比较范围 | 协议表与 Figure 1 的两项核心对照 |
| 3.2 Patch Difficulty | 难度能否预测额外监督的收益？ | Figure 2 与 100k FID 表 |
| 3.3 Local Spatial Similarity | 直接提高学生的 LDS 是否足够？ | Figure 3 与系数消融表 |
| 3.4 Alignment Targets | 教师目标需要保留哪些图像和位置信息？ | Figure 4 与两张独立的目标对照表 |
| 3.5 Alignment Depth and Timing | 收益是否随层、噪声水平和训练阶段变化？ | Figure 5 与日程表 |
| 3.6 Latent Perturbations | 类别转换与局部扰动响应是否同步变化？ | Figure 6 和 Figure 7 |
| 3.7 Discussion and Limitations | 综合五个问题，区分数据支持的结论和待检验的解释 | 证据汇总表 |

**写作方式**　每个结果小节围绕一个问题展开。先写假设和能区分解释的对照，再给结果与局限，最后用一句话引出下一个问题。小节内用加粗段首短语来区分各项测试。共同设置只在 3.1 交代一次，后文说明各组变化的条件。

### 3.1 Experimental Setup

**统一记号**

用一张训练示意图和一个目标函数说明全文复用的操作。令 $z$ 表示干净 latent，$s$ 表示**噪声系数**，$z_s=(1-s)z+s\epsilon$。PFT 文件中的 $t$ 表示干净信号系数，换算为 $s=1-t$。SiT 与本轮插值使用 $s=t$。区分加噪水平 $s$、训练更新步 $k$ 和对齐层 $\ell$。

$$
\mathcal L=\mathcal L_{\rm velocity}
+\lambda(k)\sum_i w_i\,d\big(g(h_i^{(\ell)}),y_{\pi(i)}\big),
\qquad \sum_i w_i=1.
$$

这是一种描述逐位置对齐的统一记号，求和范围与归一化按各组实现说明。$w_i$ 控制监督分配，$y$ 选择教师或干净目标，$\pi$ 改变对应位置，$\ell$ 选择训练层，$\lambda(k)$ 控制持续时间。直接 LDS 实验另写为 $\mathcal L_{\rm velocity}-\lambda\,\mathrm{LDS}(h)$。DINO 用负余弦，直接回归 16 维 VAE patch 的实验用 Smooth L1。

**用协议表划清比较范围**

| 实验系列 | 训练或权重 | 评估 | 合理的比较 |
| --- | --- | --- | --- |
| PFT-B 难度选择与加权 | 100k，batch 64，第 4 层，训练种子 2025 | 50 步，FID-10K，EMA 与 Current 分列 | Hard25% 对 Random25%，Hard-W 对 Random-W，均保留 Uniform |
| PFT-B 教师、深度与日程 | 20k 至 100k，独立实验系列 | 50 步 Euler，EMA FID-10K | 同一训练预算和同一轮的 Vanilla、Fixed 及其分支 |
| SiT 直接 LDS | 同一 100k 起点，追加 1k | 在线权重，50 步 Euler，FID-50K | 三档正系数分别与继续训练的零系数组比较 |
| SiT 双中心化 LDS | 100k 到 110k | EMA，250 步 Euler–Maruyama，FID-10K | 只在双中心化四组内部比较 |
| SiT 干净目标 | 100k，公开检查点与项目训练模型标明来源 | EMA，250 步 Euler–Maruyama，CFG 1，FID-50K | 统一评估口径的性能参照，逐项标注残留训练差异 |
| VAE、RAE、RAEv2 | 预训练模型，空类别，配对部分去噪 | 两档起始噪声、250 步 SDE、独立 ResNet-50 | 同表示内配对，跨系统描述行为 |

特别标注两个看似冲突的数字。旧 PFT 的 Uniform 为 71.101，新日程实验的 Vanilla 为 78.84、Fixed 为 82.98。它们属于两套训练设置。SiT 100k 的 41.79 与 101k 的 44.94 也不能用来推断继续训练后质量变差。

**度量与证据强度**

- 明确定义本仓库的 Local-vs-Distant Similarity（LDS）。在 16×16 网格上取曼哈顿距离 1 的平均余弦相似度，减去距离至少 6 的平均值。区分教师 LDS、学生 LDS 与减去位置均值后的残差 LDS。
- 生成质量用同协议 FID，局部难度用速度 MSE 和预测不确定性，信息读出用冻结特征的 probe，跨类别路径用独立分类器。每种指标只回答对应的问题。
- 标明共享起点、训练种子、图像或噪声的配对单位。图像区间和短程更新轨迹区间不能替代跨训练种子的方差。重复使用的基线只算一次。

**Figure 1 · 核心对照概览**

| 操作 | 保留了什么 | 发生了什么 | 可以回答什么 |
| --- | --- | --- | --- |
| SiT 直接奖励第 8 层的 LDS（局部与远处位置的平均相似度之差） | 固定 100k 起点、训练流和追加更新数 | LDS 从 0.117 升到 1.101，FID-50K 从 44.94 变为 45.14 | 这个标量被直接提高，是否足以改善这次微调的生成质量？ |
| PFT-B 翻转 DINO 教师网格 | 保留同图的 token 集合、网格距离和教师 LDS | 第 4 层对齐，20k 时 FID-10K 从 237.83 变为 242.21 | 教师 LDS 不变时，破坏位置对应是否仍会影响结果？ |

将第 3.3 和 3.4 节的核心实验画成左右两栏，各用自己的基线与纵轴。左栏操作学生的统计量，右栏操作监督目标。两者结合能解释为什么需要研究逐图、逐位置的对应信息。它们来自不同模型，不能当成同一个析因实验。

### 3.2 Does Patch Difficulty Predict the Benefit of Alignment?

**论点**　预测哪些位置难去噪，与预测哪些位置能从额外对齐中获益，是两个可分别测量的问题。

**难度分数是否有意义**

用固定 Uniform 模型划分区域，所有方法在同一批位置上比较。难区与易区的 Uniform 去噪 MSE 为 1.073 与 0.358。再单独报告冻结 PFT-B 的[上下文干预结果](../hpc/logs/pft-context-v1/summary.json)。按干净 latent 与邻域的相似性分组。将 8 个近邻变得更干净，低相似区与高相似区的中心 MSE 分别下降 0.205 和 0.129，远处同形区域对照仅下降 0.004 和 0.003。探索性分析再按原始误差归一化，低相似和高相似区域相对降幅约为 22.6% 和 21.8%，差值区间跨零。局部上下文有用，哪类区域获益更多仍依赖度量。

**只选最难的 25% 会怎样**

先交代为什么值得做更长的对照。早期 50k 的 EMA FID-1K 中，Hard 为 156.32，Random 为 156.89。另一批实验暂停时，各组进度从 57,702 到 61,889 步不等，其 FID-20K 仅作探索性记录。下文用训练步数匹配、评估样本更多的 100k 对照检验早期趋势。不同系列的采样协议见附录 B。

前 1,000 步三组都做全图对齐。之后 Hard25% 按预测不确定性选点，Random25% 随机选点，两组都对 64 个位置取平均，Uniform 对 256 个位置取平均。前两组每个入选位置的直接系数是 Uniform 的四倍。Hard 与 Random 是选点效果的主要对照。在 50k 和 60k，Hard25% 的 EMA FID-10K 比 Random25% 分别低 0.869 和 1.208。到 100k，Hard25%、Random25% 与 Uniform 依次为 71.629、71.560 和 71.101。Hard25% 相对 Uniform 的难区 DINO 距离从 0.4361 降到 0.4330，易区从 0.4120 升到 0.4573，难区 MSE 几乎未变。

补充一个信息读出检验。用带噪 patch 和第 4 层特征共同预测干净 latent，噪声 0.5 时 Hard25% 的测试 MSE 比 Uniform 高 0.001092，图像配对 95% 区间为 [0.000993, 0.001192]。到第 12 层，差值仅剩 0.000012。难区对教师的拟合有所改善，全图浅层的干净信息读出却没有同步改善。这里三个模型都接受了对齐监督。

**保留全图覆盖后，优势能持续多久**

Hard-W 和 Random-W 给入选及其余位置分配 1.75 与 0.75 倍权重。EMA 下 Hard-W 为 70.785，Random-W 为 71.319，Current 排名反转，分别为 77.114 和 76.673。

补充配对更新实验。Within-noise Hard 在四个噪声区间按位置数分配名额，再各自挑最难的位置。相对 Random-W，第 1 步误差更高，第 8 和第 32 步有小幅收益。预设的 256 步整图主比较为 $+5.03\times10^{-6}$，95% 区间 $[-5.46,15.53]\times10^{-6}$，方向定义为 Random-W 减 Within-noise Hard。

把难区结果作为补充。第 256 步，Hard-W 相对 Uniform 在难区比易区多降低了 $21.20\times10^{-6}$ MSE，95% 区间为 $[2.38,40.02]\times10^{-6}$。换成每张图逐噪声区间复用 Hard-W 名额的随机对照后，差值仅为 $5.71\times10^{-6}$，区间跨零。可据此讨论按噪声水平分配监督与挑选具体位置各起多大作用。

**Figure 2**　左侧画固定难易区域的实际误差和教师距离。右侧画 1 至 256 步的配对差与区间。将 100k FID 放在同节小表中。

**小结与过渡**　去噪难度能定位高误差区域，但按难度选点没有持续改善整图生成。既然给哪些位置更多监督只能解释一部分现象，接下来考察监督在这些位置上塑造了什么结构。

数据来自 [Torch 100k 难度对照](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/49f916f090bd055946e9c6b9345b423ef7483ac6/docs/experiments/torch-100k/README.md)、[加权与短程配对实验](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/e0cd8bc5130186a2f3ca10851d8d603e05b39f5b/docs/experiments/torch-weighted-probes/README.md)、[干净 latent 读出](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/e0cd8bc5130186a2f3ca10851d8d603e05b39f5b/docs/experiments/clean-latent-probe/README.md) 和 [PFT 上下文干预](../hpc/torch/context/README.md)。

### 3.3 Is Local Spatial Similarity Sufficient?

这一节与下一节构成文章核心。先给出“为什么 LDS 值得研究”的正面证据，再用训练干预和打乱实验检验解释。

**空间结构的变化集中在哪里**

先画同一输入下各层的 LDS。SiT-XL/2 在噪声 0.5 时，DINOv2-B REPA 相比 Vanilla 的第 8 层高 0.149，第 28 层差值约为 −0.005。用 DINOv2、PE-Core-G 和 iREPA 的曲线检查层间规律，区分固定输入与沿各自生成轨迹的测量。

**直接优化这个统计量**

四组从同一份 100k Vanilla 权重及优化器状态继续训练 1,000 步。将下面两项指标放在同一张表，显示被优化的量和真正关心的生成质量如何一起变化。

| LDS 系数 | 第 8 层 LDS，噪声 0.5 | 在线 FID-50K ↓ |
| ---: | ---: | ---: |
| 0 | 0.117 | 44.94 |
| 0.01 | 1.101 | 45.14 |
| 0.05 | 1.133 | 45.20 |
| 0.20 | 1.140 | 46.44 |

结论限定在这次短程微调。三档正系数都提高了学生 LDS，没有一档优于本轮零系数的 FID。系数为 0.01 时 FID 比零系数组高 0.20，单种子差值不足以判断退化是否稳定。

**高 LDS 有多依赖当前图像**

**Figure 3**　绘制固定输入的层曲线、原始与打乱后的 LDS、扣除平均位置模板后的残差 LDS。打乱时保持每个网格坐标不变，独立更换该坐标的图像来源。直接 LDS 组的分数仅损失约 0.24%，REPA 约损失 74.6%，iREPA 约损失 84.9%。这支持直接优化可以强化跨图共享的位置模式。减去模板后，直接 LDS 组仍有 0.246 的残差，Vanilla 为 0.119，不能断言模型只学到了位置编码。Vanilla 和直接 LDS 组是 101k，发布的 REPA 与 iREPA 是 100k，均在 128 张固定图像上做诊断。

双中心化实验先去掉每个位置的跨图均值，再去掉每张图的空间均值。110k 时，四组 EMA FID-10K 为 37.24、37.15、38.02、37.70。零系数与最好结果相差约 0.09，尚无稳定收益的证据。这个复核提示，消除一种容易利用的统计规律，仍可能缺少与当前图像相关的目标。

**小结与过渡**　直接奖励学生 LDS 可以提高该指标，却没有在这组微调中改善 FID。下一步从教师一侧检验同一假设。保持教师 LDS 不变，只改变目标与输入的位置对应，结果会怎样？

数据来自 [固定输入和生成轨迹](../codebase/experiments/20261207_spatial_lds_without_repa/main/summary.json)、[101k 诊断](../codebase/experiments/20261207_sit_100k_lds_finetune/runs/20261207_100k_to_101k/summary.json)、[FID-50K](../codebase/experiments/20261208_sit_lds_fid50k/runs/20261208_fid50k/summary.json)、[打乱与残差](../codebase/experiments/20261208_spatial_shuffle_residual/runs/20261208_ab/six/summary.csv) 和 [双中心化](../codebase/experiments/20261208_double_centered_lds/runs/20261208_native256/summary.json)。

### 3.4 What Information Must the Target Preserve?

**保留教师的空间统计，改变目标位置**

先回到 Figure 1 的翻转实验。水平方向或竖直方向翻转保留同图 token 集合和曼哈顿距离分组。PFT-B 在第 4 层对齐，20k 时 DINO 翻转使 FID-10K 上升 4.38，冻结随机 MLP 翻转却下降 8.84。后者两组都落后于 Vanilla。错配效应随教师而变，也可能涉及任务难度与梯度幅度。

**拆开图像身份、空间位置和全局信息**

**Figure 4**　先画三种不同的打乱方式，避免将上一节的学生诊断与本节的训练干预混淆。再画第 12 层、20k 的目标替换实验。

| 对照 | 保留和破坏的内容 | PFT-B EMA FID-10K ↓ |
| --- | --- | ---: |
| 正常 DINO | 同一图像，同一位置 | 224.09 |
| 无对齐 | 本轮 Vanilla | 238.75 |
| 错图同位置 | 保持坐标，更换整张图 | 240.82 |
| 同图随机位置 | 保留整张图的 token 集合，破坏局部对应和网格结构 | 265.38 |
| 全图平均广播 | 保留图像均值，去掉局部差异 | 271.96 |

对齐目标在训练时被打乱会制造冲突监督，因此必须同时展示 Vanilla。打乱组落后于 Vanilla，说明错误约束本身也可能有害。翻转保留距离结构，任意排列会改变距离结构，这两种干预能回答的问题不同。第 4 层和第 12 层的效应大小也不宜直接相减。

**干净 VAE patch 能带来多大收益**

将 SiT 的六组结果独立成表。这里可以正面回答“是否一定需要额外视觉教师”。

| SiT-XL/2，100k | 监督内容 | EMA FID-50K ↓ |
| --- | --- | ---: |
| Vanilla | 无额外监督 | 41.79 |
| 冻结随机 CNN | 干净 RGB | 40.81 |
| 正交线性映射 | 16 维干净 VAE patch 映至 768 维 | 37.04 |
| 冻结随机 MLP | 相同 VAE patch 经非线性映射 | 36.52 |
| SRA 2 风格回归 | 直接预测 16 维干净 patch | 35.30 |
| DINOv2-B REPA | 同图同位置的预训练特征 | 19.09 |

可写成“在本轮统一评测中，干净 VAE 监督的结果处于 Vanilla 和 DINO REPA 之间”。不要把 35.30 与 36.52 的差值单独归因于维度，预测头和损失也变了。DINO 与 Vanilla 来自公开权重，其他四行来自项目训练。训练流并非全部匹配。PFT-B 的 20k MLP 与 SiT 100k MLP 走势不同，同时改变了模型、训练长度和设置，值得在讨论中保留。

**可训练目标的失败案例**　另一个 25k 对照中，冻结与可训练 CNN 的原始特征有效秩分别约为 21.68 和 1.01。可训练目标出现秩坍缩迹象，且缺少 100k 终点。将其作为目标稳定性的诊断，与上表的 100k 比较分开。

**浅层更容易重建，能否预测更好的生成**

利用冻结模型的分层探针回答。PFT-B 在同一第 4 层施加对齐，改变读取层。遮挡探针只使用隐藏特征和空类别条件。在噪声 0.5 下，遮挡恢复 MSE 的 DINO 减 MLP 差值在第 4 层为 +0.02926，第 12 层为 −0.00474。前者是预设对照，后者是探索性结果。浅层 MLP 恢复更准，但其 20k FID 更高。

另列使用真实类别、带噪输入与隐藏特征的联合读出。DINO 对齐系数从 0.5 增至 1.31 后，DINO 的第 8 层联合读出变差、第 12 层变好，FID 改善 4.47。把 MLP 系数从 0.5 降到 0.19，FID 也改善了 2.42。两组的实际梯度比例未完全匹配。

**小结与过渡**　DINO 目标中的图像与位置对应会影响结果，单看浅层重建误差却无法预测 FID 排名。前面的探针只改变读取层。接下来直接改变训练时施加对齐的层，检验这种分层差异是否也出现在生成质量上。

数据来自 [翻转实验](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/e0cd8bc5130186a2f3ca10851d8d603e05b39f5b/docs/experiments/spatial-flip/README.md)、[目标替换](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/e0cd8bc5130186a2f3ca10851d8d603e05b39f5b/docs/experiments/repa-schedule/targets/fid.json)、[信息探针](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/e0cd8bc5130186a2f3ca10851d8d603e05b39f5b/docs/experiments/information-probe/README.md)、[梯度校准](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/e0cd8bc5130186a2f3ca10851d8d603e05b39f5b/docs/experiments/gradient-calibration/README.md)、[公开权重重评](../codebase/experiments/20261210_sit_100k_vanilla_repa_fid50k)、[RGB CNN](../codebase/experiments/20261208_sit_clean_cnn/runs/20261208_frozen_b200_h200_from_zero/frozen/fid-100000/fid.json)、[VAE 映射](../codebase/experiments/20261209_sit_latent_expansion/runs) 和 [直接回归](../codebase/experiments/20261209_sit_sra2/fid-100000/fid.json)。

### 3.5 Where and When Should Alignment Be Applied?

**哪一层接受监督**

这里训练不同的模型，分别在第 4、8、12 层施加监督。20k 时 DINO 的 FID-10K 依次为 237.83、239.71、224.09，MLP 为 248.55、243.76、247.88。由第 4 层移到第 12 层，DINO 改善 13.74，MLP 改善 0.66。强调教师与深度的交互，保留第 8 层这个非单调结果。

**哪个噪声水平接受更大权重**

Low 将更多权重分给低噪声位置。20k 时相对 Uniform 低 6.28 FID，50k 反而高 0.37。预设 High 减 Uniform 在 50k 为 −0.79。区分预设比较和事后挑出的最佳曲线。各组按微批归一化，图像间监督分配也会变化。

**训练到什么时候仍值得对齐**

| 第 12 层日程 | 50k EMA FID-10K | 100k EMA FID-10K |
| --- | ---: | ---: |
| Vanilla | 113.41 | **78.84** |
| Fixed，持续对齐 | 113.60 | 82.98 |
| Stop20，20k 关闭对齐 | 108.97 | 79.17 |
| Fast30，20k 至 30k 余弦衰减 | **108.03** | 79.50 |
| Medium50，20k 至 50k 余弦衰减 | 109.11 | 80.10 |
| Fade80，20k 至 80k 余弦衰减 | 112.23 | 79.52 |
| Boost，20k 至 25k 提至 1.31 | 118.31 | 90.63 |

**Figure 5**　左图画教师 × 对齐深度，右图画各日程相对同期 Vanilla 的差值，横轴标明 20k、50k、100k。Stop20 停的是对齐损失，去噪训练继续。Low 未跑到 100k，不能将 Low、Fast30 和 Vanilla 的各阶段最好结果拼成一条训练曲线。没有实测 GPU 小时就不报告加速倍数。

**小结与过渡**　一个阶段的领先未必延续到更长训练。预设对照 Stop20 比 Vanilla 在 100k 高 0.33 FID。早停对齐相对持续对齐的好处，以及它能否超过无对齐模型，是两个独立比较。到这里，训练实验回答了什么时候能观察到生成收益。接下来固定模型权重，考察 FID 没有直接描述的行为，即输入发生小幅变化时模型如何响应。

数据来自 [实际对齐层实验](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/e0cd8bc5130186a2f3ca10851d8d603e05b39f5b/docs/experiments/repa-schedule/depth/fid.json)、[分阶段 FID](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/e0cd8bc5130186a2f3ca10851d8d603e05b39f5b/docs/experiments/repa-schedule/schedule-fid.csv) 和 [六项作业的预设比较](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/e0cd8bc5130186a2f3ca10851d8d603e05b39f5b/docs/experiments/repa-schedule/README.md)。

### 3.6 How Do VAE and RAE Models Respond to Latent Perturbations?

**探索性分析**　分别测量三个问题。模型在噪声下能否保留输入类别？端点附近的小扰动会被放大吗？沿一条猫狗插值路径，类别分数的变化集中在哪些位置？

**将解码器、扩散去噪和推理引导分开**

画出两条路径。对每对猫狗取 $z_\alpha=(1-\alpha)z_{\rm cat}+\alpha z_{\rm dog}$，在 9 个等距位置上直接解码，或先加噪再在空类别条件下续采样。另在每个端点向对端移动两端距离的 5%，与等长随机扰动配对。相同表示内共享前向噪声和采样随机增量。每对图像先平均两个种子，分别展示全部 4 对。1,352 条记录包含重复端点和相关路径点。

| 可以做的比较 | 固定项 | 改变项和解释范围 |
| --- | --- | --- |
| 直接解码与续采样 | 同一潜空间和解码器 | 通过扩散模型后，端点和路径如何变化 |
| SD-VAE + SiT-XL/2 Vanilla 与 REPA | 同一 SD-VAE、架构和 100k 步数 | 两份权重的差异，包括对齐训练、来源和训练精度 |
| RAE 与 RAEv2 | 输入图像和测量方式 | DINOv2-B + DiT-DH-XL 与 DINOv3-L K7 + DiTwDDTHeadIG 的系统差异 |
| RAEv2 内部引导关与开 | 同一 EMA、编码器、解码器、输入和噪声 | 只改变推理时完整预测和第 8 层预测的组合，两组都经过浅层监督 |

**Figure 6**　用第 0 对波斯猫与金毛、种子 0 做通栏的 9 列路径图。先看直接解码，再看两档加噪后续采样。两份 SiT 共用一行 VAE 直接解码，RAEv2 开关引导也共用一行直接解码。在对应列下方画独立 ResNet-50 的狗减猫分数曲线。两组类别分别取 log-mean-exp 后相减。并列展示中点猫狗总概率，以识别中点可能同时远离两个类别的情形。

**输入加噪后，还能区分猫端和狗端吗**

端点差为狗端分数减猫端分数。局部增益为续采样后的 latent 位移除以**加噪前**的输入位移。在噪声 0.55 时，实际送进模型的位移是原值的 45%。若改用这个位移为分母，应整列统一换算。

| 系统 | 直接解码端点差 | 噪声 0.55 端点差 | 朝对端增益 | 等长随机增益 |
| --- | ---: | ---: | ---: | ---: |
| SiT | 7.692 | 3.281 | 1.129 | 0.545 |
| SiT REPA | 7.692 | 4.381 | 1.226 | 0.608 |
| RAE | 7.725 | 7.733 | 0.328 | 0.110 |
| RAEv2 | 7.733 | 7.721 | 0.451 | 0.139 |
| RAEv2 + 内部引导 | 7.733 | 7.726 | 0.459 | 0.170 |

两种 RAE 系统在这批样本上保留了更大的端点差，对随机扰动的输出位移也更小。SiT 高噪声曲线较缓时，要同时展示猫端已偏离输入的例子。五种设置在两档噪声下、四对图像上都对朝向对端的编辑响应更大，Vanilla 也如此。单看这种方向差异无法辨认模型是否用了 REPA。

**端点相近时，中段转变和小扰动能否分开变化**

定义最大单步占比 $C=\max_j|\Delta q_j|/\sum_j|\Delta q_j|$，其中 $q_j$ 是第 $j$ 个插值点的狗减猫分数。用低噪声 0.25 做主要展示，避免高噪声时的端点丢失影响解释。

| 配对 | 端点差 | 最大单步占比 | 等长随机增益 |
| --- | --- | --- | --- |
| SiT Vanilla → REPA | 7.962 → 7.961 | 39.92% → 52.55%，4/4 对升高 | 0.641 → 0.626，4/4 对降低 |
| RAEv2 引导关 → 开 | 7.703 → 7.745 | 64.25% → 72.93%，3/4 对升高 | 0.343 → 0.373，4/4 对升高 |

**Figure 7**　左边画每对图像中最大单步占比的变化，右边画随机增益的变化，两个比较分别成行。SD-VAE 直接解码的占比为 60.99%，高于两份 SiT 去噪结果。相对 Vanilla，REPA 组在这条路径上保留了更多原有的集中趋势。两个比较的类别转变都更集中，局部随机扰动却朝相反方向变化。两者也都未稳定提升朝对端编辑相对随机编辑带来的额外目标类别分数。

**本节收束**　用一个可检验的假设连接第 3.3 节。对齐可能更多地改变两种类别都能解释输入时的去噪行为。现有实验没有沿路径追踪同一组中间层，无法确认第 8 层 LDS 是这一行为的原因。RAEv2 引导开关只检验推理组合，回答 RAE 中训练时对齐是否有用仍需要配对训练。

资料见 [模型与实验设计](../codebase/experiments/20261221_rae_vae_interpolation/README.md)、[结果解释](../codebase/experiments/20261221_rae_vae_interpolation/FINDINGS.md)、[逐对统计](../codebase/experiments/20261221_rae_vae_interpolation/results/by_pair.csv)、[均值表](../codebase/experiments/20261221_rae_vae_interpolation/results/summary.csv)、[分类轨迹](../codebase/experiments/20261221_rae_vae_interpolation/results/trajectories.png)、[方向敏感性](../codebase/experiments/20261221_rae_vae_interpolation/results/sensitivity.png) 和 [逐对差值](../codebase/experiments/20261221_rae_vae_interpolation/results/paired_effects.png)。本机可查看 [示例 PDF](../codebase/experiments/20261221_rae_vae_interpolation/private/example-p0-s0.pdf) 和 [离线图册](../codebase/experiments/20261221_rae_vae_interpolation/private/overview.html)。原图依赖本地数据，分享报告前另行检查图片使用权限。

### 3.7 Discussion and Limitations

用一张表串联第 3.2 至 3.6 节，然后用两段讨论可能的机制和证据局限。这里不再逐项复述数字。

**哪些解释与证据相符**

| 候选解释 | 最有辨别力的对照 | 可以写到什么程度 |
| --- | --- | --- |
| 难度高的位置更值得对齐 | Hard25% 对 Random25%，Hard-W 对 Random-W | 难度能定位高误差区域，额外监督的边际收益随覆盖方式和评估时点变化 |
| 局部空间相似性足以带来收益 | 学生直接优化、跨图打乱、教师翻转 | 高 LDS 可以大量来自共享位置模式。相同教师 LDS 也允许不同的训练结果 |
| 只要能重建干净输入就够了 | SiT 干净目标，PFT 遮挡恢复与 FID | 简单干净监督有潜力，浅层重建误差排名不足以预测 FID 排名 |
| 同一教师适用于所有层和训练阶段 | DINO 与 MLP 的深度对照、关停与持续对齐 | 在这轮 PFT-B 上，DINO 的早期收益对深度敏感，延长监督可能失去相对优势 |
| 中段分类转变更集中意味着随机扰动也被放大 | 两份 SiT 与 RAEv2 内部引导 | 低噪声 SiT 已给出这两种变化方向不同的例子。局部增益和跨类路径应分开测量 |

**建议解释**　同图同位置的干净目标可能在训练早期帮助模型利用上下文。随着网络自身的去噪能力提高，同一个辅助目标的边际收益可能下降。现有实验能检验该解释的若干预测，仍缺少对跨位置的信息传递或梯度冲突的直接测量。把这一段标为工作假设。

**哪些因素仍可能改变解释**

- **训练方差。** 大部分训练对照只有一个种子。图像配对区间说明固定模型在样本间的变化，无法证明换训练种子后排名相同。
- **目标与优化。** 翻转和错配会同时改变预测难度、梯度强度和方向。MLP 翻转的反向结果必须保留。公开 SiT 权重和本地训练存在剩余差异。
- **跨系统可比性。** SD-VAE、RAE、RAEv2 端点 latent 的 RMS 约为 0.79、1.16、1.00，相同加噪系数未匹配有效信噪比。朝对端编辑后的范数分别约为原来的 95.0%、96.5%、95.6%，等长随机编辑均接近 100%。方向差异还可能包含范数、姿态与背景的影响。
- **读出限制。** 分类器可能放大类别边界。9 点路径的最大单步占比依赖采样网格。4 对猫狗无法代表所有类别，分数变化也无法替代人眼对过渡和画质的判断。

**未来工作备选**

以下三项是待检验的设想。正文优先用第一项说明目前缺少哪一个关键对照，其余可作为后续研究计划。

1. **优先做同一 RAE 的训练消融。** 固定编码器、解码器、去噪骨干、预测目标、训练流与推理设置，只改变浅层干净特征监督。先关闭内部引导比较训练效应，再在有浅层预测头的同一模型上评估引导效应。由此直接回应 VAE 和 RAE 中 REPA 作用是否不同。
2. **复核推理几何。** 匹配有效信噪比与扰动后范数，加入同类不同实例、背景变化和独立读出器。若中段变化仍在，才进一步考察类别歧义。沿相同路径逐层测量去噪方向和表征变化。
3. **复核训练主张。** 用独立种子重复正常、翻转、同类错图及关闭对齐的关键对照。记录梯度方向、范数与实际 GPU 时间，检验位置对应、监督强度和训练预算各自的作用。

## 4. Conclusion

回到引言的问题，用三句话概括监督内容、作用条件及最值得验证的机制。这里不再引入新实验或表格。

> 在这组实验里，高去噪误差、高空间相似性和较低的浅层重建误差都不足以单独预测生成收益。对 DINO 对齐而言，监督提供哪张图、哪个位置的信息，以及在哪一层、哪个训练阶段提供，都会影响结果。跨潜空间的扰动实验还提示，端点附近的稳定性和类别之间的转变需要分别测量，二者与训练时对齐的联系仍待受控实验检验。

## Reproducibility Statement 与 References（不编号）

按 [ICLR 作者指南](https://iclr.cc/Conferences/2027/AuthorGuidelines) 和 [官方 LaTeX 模板](https://media.iclr.cc/Conferences/ICLR2027/iclr-2027-style-files.zip) 组织格式。正文末尾交代数据、代码、检查点、样本索引及配对统计所在附录。文献表以第 2 节论文为主，补充实际使用的 SiT、DINOv2、DINOv3、VAE 和 FID 等来源。论文引用与内部实验记录分开整理。

**来源署名**　这份规划将当前分支的 SiT、局部 PFT 试验和 RAE 推理，与团队的 PFT-B 对照综合讨论。团队的 100k 对照取自 `origin/main` 的 `49f916f`，后续诊断、深度和日程取自 `origin/codex/experiment-results-readme` 的 `e0cd8bc`。链接固定到对应提交。正式报告中按实际分工标注训练、复用与分析贡献。同一个权重被多个探针使用时，只算一次训练。文中的建议图号是撰写规划。

## Appendices（补充材料）

| 附录 | 推荐放入的材料 | 写作目的 |
| --- | --- | --- |
| A. Models and protocols | 每次实验的架构、起点、精度、batch、种子、训练数据、EMA、NFE、CFG、参考图集与检查点来源。[早期复现记录](../hpc/torch/reproduction/results/imagenet-results.json) | 给每张主表标注协议，保留早期复现与正式重评的区别 |
| B. Difficulty pilots | [早期 FID-1K](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/49f916f090bd055946e9c6b9345b423ef7483ac6/docs/experiments/results.csv)、[batch 16 探索](../codebase/experiments/20261207_pft_repa_20k_fork_wrong_bs/README.md)、[batch 256 的 50k 配对测量](../codebase/experiments/20261207_pft_repa_pf_matched/comparison-050000.json) 和 [暂停时 FID-20K](../codebase/experiments/20261207_pft_repa_pf_matched/fid-at-pause/comparison-20k.json) | 为第 3.2 节提供早期趋势、实际步数和采样协议 |
| C. Spatial diagnostics | [128 步 LDS 预实验](../codebase/experiments/20261207_sit_block8_lds/README.md)、[batch 测试](../codebase/experiments/20261208_sit_lds_batch256)、[各层曲线](../codebase/experiments/20261207_spatial_lds_without_repa/main/layer-model-lds.csv)、固定输入与自由轨迹、距离阈值、打乱方式和双中心化公式 | 检查空间分数是否依赖位置模板、模型层或测量轨迹 |
| D. Clean targets | [冻结 CNN](../codebase/experiments/20261208_sit_clean_cnn/runs/20261208_imagenet100k/frozen/target-025000.json) 和 [可训练 CNN](../codebase/experiments/20261208_sit_clean_cnn/runs/20261208_imagenet100k/trainable/target-025000.json) 的目标统计、投影头、归一化和损失差异 | 为第 3.4 节的有效秩对照提供原始测量和实现细节 |
| E. Probes and schedules | 分噪声、分层读出，图像级配对区间，Top-1、遮挡与速度恢复的完整结果。[分段梯度](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/e0cd8bc5130186a2f3ca10851d8d603e05b39f5b/docs/experiments/repa-schedule/schedule-gradients.csv) 与 [配对 MSE](https://github.com/GODAVID0819/Difficulty-aware_representation-alignment/blob/e0cd8bc5130186a2f3ca10851d8d603e05b39f5b/docs/experiments/repa-schedule/schedule-paired-mse.csv) | 区分训练对齐层和读出层，列明预设比较及事后观察 |
| F. Interpolation and local edits | [逐点路径](../codebase/experiments/20261221_rae_vae_interpolation/results/paths.csv)、[两份 SiT 的配对差](../codebase/experiments/20261221_rae_vae_interpolation/results/repa_minus_vanilla.csv)、[RAEv2 引导差](../codebase/experiments/20261221_rae_vae_interpolation/results/raev2_ig_minus_unguided.csv)、四对图像两个种子、中点重影及类别漂移案例 | 展示全部样本的个体差异，防止单个示例代替整体证据 |

**写作备忘 · 建议落笔顺序**

先写第 3.3、3.4 节，把 Figure 1 的两项关键对照讲透。接着写 3.2 和 3.5，分别交代监督分给谁、什么时候有效。写完 3.6 的推理观察后，用 3.7 归纳证据边界。最后回填 3.1 的共同设置，再定稿引言、相关工作、结论和摘要。
