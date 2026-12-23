# 猫狗插值如何经过解码器与扩散模型

首轮推理和监控均已完成。两项作业均正常退出，104 个分片和 1,352 条测量记录通过校验。可从[实验发现与局限](FINDINGS.md)和[离线图册](private/overview.html)开始查看。

[单页说明图（中文）](private/cat_dog_interpolation_zh.pdf) · [English figure](private/cat_dog_interpolation_en.pdf) 选用 t = 0.25。A、C 展示第 0 对图像、种子 0 的完整路径和分数，B、D 汇总全部 4 对。用安装了 PyMuPDF 和 Matplotlib 的 Python 在本目录运行 `python interpolation_figure.py` 可从原分片生成 PDF 和 PNG，无需 GPU。

## 在 Slurm 终端查看

在本实验目录运行以下命令。第一条直接显示第 0 对、种子 0 的示例和全组均值。第二条从已保存的 CSV 读取指定图像对和种子，只用 Python 标准库，无需 GPU、浏览器或图形界面。图像对可选 0 到 3，种子可选 0 和 1。

```bash
cat results/terminal.txt
python3 terminal_report.py --pair 1 --seed 0
```

本机已生成[三页 PDF](private/example-p0-s0.pdf)及可单独预览的 PNG，依次展示[固定比例改变噪声](private/example-p0-s0-1.png)、[从猫插值到狗](private/example-p0-s0-2.png)、[两个等长扰动](private/example-p0-s0-3.png)。如需为其他样本导出图片，可在本目录加载 `source environment.sh` 后运行 `"$PYTHON" terminal_report.py --pair 1 --seed 0 --export`。导出步骤复用本机的原始分片。

本实验比较四个生成模型，分别考察直接解码、加噪后去噪以及对齐训练可能带来的影响。RAEv2 还可以用同一份权重单独测量推理时内部引导的影响。只有对应计划下的所有分片通过校验后，报告才会写出结果。

| 组别 | 表示与尺寸 | 去噪器 | 权重 |
| --- | --- | --- | --- |
| `vanilla` | SD-VAE f8d4，4×32×32 | SiT-XL/2 | 100,000 步 EMA |
| `repa` | 同上 | SiT-XL/2，训练时做 DINOv2-B 对齐 | 100,000 步 EMA |
| `rae` | DINOv2-B with registers，768×16×16 | DiT-DH-XL | 作者发布的推理权重 |
| `raev2` | DINOv3-L K7，1024×16×16 | DiTwDDTHeadIG，取完整网络输出 | 100,080 步 EMA |

可选的 `raev2_ig` 复用第四组的 EMA、输入特征与噪声。用第 8 层的预测作内部引导，不另训练模型。

### 插值有多像像素叠加

本轮结束后，按用户的观察做了[事后核对](results/pixel_blend.txt)，未重新采样。在终端用 `cat results/pixel_blend.txt` 查看。也可看[低噪声对照 PNG](private/pixel_blend.png)和[所有条件 PDF](private/pixel_blend.pdf)。每个模型下左图是该路径两端输出的逐像素均值，右图是实际中点。两张图的 RGB 均方根差越小，实际中点越接近像素平均。色调、清晰度、位移都会影响这个差值，不能把它当成重影程度或语义匹配的直接测量。

记同一条路径的猫端、中点、狗端图像分别为 A、M、B，d 为 RGB 均方根距离。利用已有的浮点距离即可计算 `d(M,(A+B)/2)² = (d(M,A)² + d(M,B)²)/2 − d(A,B)²/4`。运行 `source environment.sh` 和 `"$PYTHON" pixel_blend.py --plot` 可复现表格、图例，并用 8 位 PNG 检查计算结果。直接解码两次重复的线性插值只统计一次。

## 2026 年 12 月 21 日首轮

本轮选择包含内部引导对照的方案二，参数保存在 [plan.json](plan.json)。使用一张 A100 80GB，模型前向使用 FP32 并允许 TF32。每次同时计算同一图像对的 9 个线性插值点和 4 个端点扰动，共 13 张图，上限 32。图像按需读入内存并缓存其表示，不启用数据加载进程或预取。首次提交的 Slurm 推理和监控作业分别为 `27490945` 和 `27490946`，后续尝试以 `jobs.tsv` 为准。

图像取自本地 ImageNet 验证集各类别的 `000.JPEG`，按中心裁剪后主体可见程度及构图选取，没有使用分类分数或生成结果筛选。编号从 0 开始。

| 图像对 | 猫类别 | 狗类别 | 选取依据 |
| --- | --- | --- | --- |
| 0 | 283 波斯猫 | 207 金毛寻回犬 | 正面、前爪靠近画面下缘 |
| 1 | 284 暹罗猫 | 225 马里努阿犬 | 深色面部、正面、项圈 |
| 2 | 281 虎斑猫 | 219 可卡犬 | 头部近景、侧卧 |
| 3 | 285 埃及猫 | 243 斗牛獒犬 | 头部靠近画面上缘，身体占比较大 |

每个图像对用种子 0、1，扰动长度为两端点距离的 5%。三种表示各直接解码一次，五种去噪设置各从 t = 0.25 和 t = 0.55 续采样，使用空类别、无额外 CFG、250 步 Euler–Maruyama，最后一次速度求值在 t = 0.04。总计 104 个分片、1,352 条记录，包含重复的直接解码端点和插值点。独立图像对仅 4 组。

## 已有研究与可检验的区别

- [RAE 原文，第 3 节](https://arxiv.org/html/2510.11690v1)使用冻结的视觉表征和可训练的解码器。高维 latent 影响噪声时间的选择，解码器也需要适应生成 latent。固定同一线性噪声系数能控制混合比例，但不保证两个空间里保留的语义信息一样多。
- [RAEv2，第 2.2 节](https://arxiv.org/html/2605.18324v2#S2.SS2)比较 27 个视觉编码器，发现 RAE 与 REPA 可以互补。加上 REPA 后，中间层空间相似结构改善，峰值线性分类准确率的变化很小。这为区分语义与空间效应提供了动机。编码器之间的相关性无法判定给同一图像一个小扰动会怎样。
- [LV-RAE，第 3.2 节](https://arxiv.org/html/2602.08620v1)讨论了高维解码器对偏离数据流形的扰动可能过度敏感。为此先测直接解码，再测扩散输出。高维等长高斯对照本身不能证明扰动与流形正交。
- [iFID](https://arxiv.org/abs/2603.05630)通过潜空间近邻插值后解码来预测生成质量。本研究沿指定跨类别方向观察连续变化，另设随机方向对照。少量图像上的结果不能估计 FID。
- [What Survives the Noise?](https://arxiv.org/abs/2612.03758)研究噪声下语义保留和生成质量的关系。这里让每个插值点共享随机路径，以便把特征差异和采样本身的随机性分开。

## 对照与边界

| 对照 | 能回答的问题 | 限制 |
| --- | --- | --- |
| 同一图像对，VAE、RAE 和 RAEv2 分别直接解码 | 三种表示及解码链路对跨类别位移、随机位移的响应有何差异 | 不能区分是编码器还是解码器造成差异 |
| 固定 VAE、配对噪声，比较 SiT Vanilla 和 SiT REPA | 两份 100k EMA 模型的去噪过程是否对特定方向表现不同 | 权重来自不同发布记录，训练精度等设置有差异，单次对照无法确立 REPA 的因果效应 |
| 原版 RAE、RAEv2 各自与直接解码比较，再与 VAE 两组比较 | 直接解码的差异在加噪续采样后是否保留 | 表示维度、网络结构、预测目标与训练预算一起变化 |
| RAEv2 开、关内部引导 | 加强完整网络与浅层预测之间的差异，会如何改变对扰动的响应 | 两组都保留了训练时的浅层监督，只能测量推理引导效应 |

[原版公开模型](https://huggingface.co/nyu-visionx/RAE-collections)包含 DINOv2-B with registers 和 DiT-DH-XL。[RAEv2 发布目录](https://huggingface.co/nyu-visionx/RAEv2-models/tree/main/stage2/imagenet)的扩散权重使用 DINOv3-L K7。将这两个系统直接相减，无法得到 REPA 在 RAE 上的独立效应。若能取得配对权重，下一步应比较两个空间内部 REPA 相对各自基线的变化量。

## 测量方法

对同一张 256×256 中心裁剪图像，VAE 使用后验均值和训练时的通道统计。RAE 按官方流程缩放到 224×224，取 DINOv2 的 patch 特征。RAEv2 的 [K7 编码器](https://github.com/nanovisionx/RAEv2/blob/8a0d238f8dc3b261aba98b217f6c79c0182e8e94/src/encoders/vision_encoder.py)在 256×256 上取 DINOv3 索引 11、13、15、17、19、21、23 的归一化 patch 特征，按层求平均后加上最后一层的空间均值。两种 RAE 都使用各自发布的统计量和解码器。

[RAEv2 第 2.3 节](https://arxiv.org/html/2605.18324v2#S2.SS3)将同表征空间的 REPA 重写为中间层预测干净特征。所用检查点的第 8 层有独立的浅层预测头，与 SiT REPA 使用的投影头实现不同。关引导时取完整输出 F，开引导时根据[官方配置](https://github.com/nanovisionx/RAEv2/blob/8a0d238f8dc3b261aba98b217f6c79c0182e8e94/configs/stage2/sampling/imagenet-dinov3l-k7.yaml)和[实现](https://github.com/nanovisionx/RAEv2/blob/8a0d238f8dc3b261aba98b217f6c79c0182e8e94/src/utils/guidance_utils.py)在 0.10 ≤ t ≤ 1 区间使用 B + 1.78(F − B)，B 为浅层预测，区间外仍取 F。若写成论文的 F + w(F − B)，则 w 为 0.78。按[官方转换](https://github.com/nanovisionx/RAEv2/blob/8a0d238f8dc3b261aba98b217f6c79c0182e8e94/src/stage2/transport/transport.py)将干净特征预测换成速度 (zₜ − x̂) / max(t, 0.05)，其余三组直接预测速度。

在各自空间取猫狗端点 a 和 b，线性路径为 (1−α)a+αb。额外的范数对照把每个中间点的范数校正为端点范数的线性插值。对两端各自计算朝对方移动和同长度高斯随机移动后的变化。沿猫狗连线也会改变背景、姿态与纹理，因此它是朝另一张图的位移，不能直接称为纯语义方向。

首先直接解码，随后可从 (1−t)z+tε 出发，用空类别嵌入续采样。每个图像对和随机种子共享 ε 和每步随机增量。同一 VAE 的 Vanilla 与 REPA 共享逐元素相同的噪声。跨空间维度不同，配对单位是图像对与随机种子。这里做图像条件的部分去噪，和从纯噪声生成的标准 FID 任务不同。

- 独立 ResNet-50 使用 ImageNet 类别 281–285 的家猫和 151–268 的家犬。狗减猫分数为两组 log-mean-exp logits 的差，修正类别数差异。同时展示两组未经条件化的概率总和以及全部类别中的第一名，避免把背景误当成猫狗过渡。
- 对两端分别计算朝对端的有向分数变化并取平均。再减去等长随机位移产生的有向变化。若 REPA 使该差值上升，且端点仍能识别，支持该模型对跨图方向有选择性。若两个方向都增加，应优先考虑普遍敏感性。
- 报告扰动前后 latent 距离之比、解码后 RGB 均方根差、插值点分数的最大单步变化占路径总变化的比例。高比值表示变化集中，需结合路径总幅度和端点识别一起解读。
- `latent_gain` 以干净特征上的原始位移为分母，`gain_from_noisy` 以送入去噪器时的位移为分母。因为两条路径共用噪声，后一个分母是前一个的 1−t 倍。若直接拿原始位移作分母，会把前向加噪引入的衰减也算进去。
- `excess_margin_minus_direct` 表示续采样后有向扰动与随机扰动的分数差，减去同一图像对、同一种表示直接解码时的对应差值。它同时包含前向加噪和后续去噪的影响，单看它还不能判断 REPA 的作用。
- 各种子先在同一图像对内平均，再对图像对等权汇总。插值点不是独立重复。对样本量很小的试跑仅作描述性分析。

## 文件与复核

- `fetch_assets.py` 固定上游源码与权重版本，校验 SHA-256。大文件保存在本目录的 `assets/`，不进入 Git。VAE 和 SiT 复用已有 iREPA 环境与检查点。
- `adapters.py` 处理权重与输入输出单位。`paths.py` 定义扰动与配对 SDE。`study.py` 仅执行推理。
- `records.py` 从选定的 `plan.json` 和代码计算签名。每个模型、图像对、种子和起始噪声组成一个独立分片。先原子保存图片，再原子保存含校验值的 JSON。重启校验完成的分片，仅补缺失或无效部分。
- `queue.sh` 在同一目录注册 worker 与 afterany 监控任务，编号写入 `jobs.tsv`。登记锁、运行锁和 Slurm 查询防止重复执行。超时、抢占或节点中断后从有效分片恢复。程序错误和显存不足保留日志供诊断。
- `report.py` 输出 `results/paths.csv`、`results/by_pair.csv`、`results/summary.csv`。存在配对模型时还会生成 `results/repa_minus_vanilla.csv` 或 `results/raev2_ig_minus_unguided.csv`。本地 `private/gallery.html` 按图像对和种子查看分数曲线、全部插值图和等长扰动对照，不同加噪程度的曲线图共用纵轴范围。查看时需要保留同目录树下的 `shards/`。原图和生成图均不自动推送。
- `figures.py` 只读取校验通过的分片。它生成 `results/trajectories.png`、`results/sensitivity.png`、`results/paired_effects.png` 和各图像对的 `private/comparison-p*-s*.png`。也会生成可独立离线打开的 `private/overview.html`，包含所有图像对、种子、插值和扰动的压缩预览。图中数据来自模型原始输出，预览压缩不参与计算。

要从已完成的推理结果复现汇总和对照图，在实验目录中运行以下命令。

```bash
source environment.sh
"$PYTHON" records.py check
"$PYTHON" report.py
"$PYTHON" figures.py
```

## 权重来源

### 插值时的扩散模型训练量

首轮只做推理。两份 SiT 的检查点都记录了 100,000 步、全局批量 256、梯度累积 1 步，分别处理 2,560 万个图像样本，约为 ImageNet 的 20 轮。Vanilla 使用 FP16，REPA 使用 BF16。[RAEv2 的训练配置](https://github.com/nanovisionx/RAEv2/blob/main/configs/stage2/training/imagenet-dinov3l-k7.yaml)给出全局批量 1,024，检查点记录 80 轮、100,080 步。因此 RAEv2 和 SiT 的更新次数相近，RAEv2 处理的图像样本约为 SiT 的 4 倍。

原版 RAE 的训练量**推测为 800 轮**。文件没有步数或轮数。作者的[无引导配置](https://github.com/bytetriper/RAE/blob/main/configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml)与 [AutoGuidance 配置](https://github.com/bytetriper/RAE/blob/main/configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B_AG.yaml)共用本实验加载的 DiT-DH-XL 主权重。后者的引导强度 1.42 和第 14 轮小模型对应[论文附录 I](https://arxiv.org/html/2510.11690v1#A9)的 800 轮主模型。本次没有使用该引导。论文也报告了 80 轮的实验，不能仅凭模型名称确定训练量。

以上轮数不含自编码器训练。按 [SD-VAE ft-MSE 模型卡](https://huggingface.co/stabilityai/sd-vae-ft-mse#decoder-finetuning)，基础模型训练了 246,803 步，之后仅对解码器微调 313,198 步和 280,000 步。[RAE](https://arxiv.org/html/2510.11690v1#A3) 和 [RAEv2](https://arxiv.org/html/2605.18324v2#A1) 使用冻结的预训练视觉编码器，各自的解码器在 ImageNet 上训练 16 轮。

### 采样权重

SiT 直接读取两个训练检查点中的 `ema` 字段。[RAE 论文附录](https://arxiv.org/html/2510.11690v1)说明作者只报告 EMA 结果，[官方 ImageNet-256 配置](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml)指定了发布的 `stage2_model.pt`。该文件头是单独的模型参数字典，没有区分在线权重和 EMA 的字段。因此可以核对文件是否与发布版一致，不能仅凭文件头独立验证 EMA 来源。原版 RAE 的参考采样为 ODE Euler 50 步，统一到项目的 SDE 采样后不能直接对照论文的 FID。

[RAEv2 发布权重](https://huggingface.co/nyu-visionx/RAEv2-models/tree/main/stage2/imagenet/dinov3l-k7)中读取 `ema`，记录为第 80 个 epoch、第 100,080 步。官方采样使用 100 步 ODE 和内部引导。统一 SDE 只是本实验的采样对照，不能用它复现原论文数值。

在此目录运行以下检查。测试只使用合成张量、临时文件和模拟的 Slurm 命令。

```bash
source environment.sh
"$PYTHON" -m unittest discover -v
```
