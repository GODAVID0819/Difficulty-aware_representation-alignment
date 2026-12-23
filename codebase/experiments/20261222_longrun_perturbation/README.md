# RQ1 长训模型的配对扰动实验

比较两套长训系统对圆盘改动、整图平移和等长随机扰动的响应。只做推理，最终报告使用 `sit_release` 与 `rae`，不纳入整图加绿或 100k 早期权重。完整采样分片仍保留原始探针的所有条件。

## 模型与证据

| 系统 | 权重和训练量依据 | 变换 |
| --- | --- | --- |
| VAE + SiT-XL/2 | [NYU 发布文件](https://huggingface.co/nyu-visionx/SiT-collections/blob/9a43ddf08f80ac7f3525208ce72943e98fe98343/SiT-XL-2-256.pt) 的归档目录为 `DiT-XL-7005600`。[论文](https://arxiv.org/html/2401.08740v2) 报告 ImageNet-256 训练 7M 步。文件没有独立的 step 字段。 | SD-VAE-ft-MSE f8d4，使用后验均值及[官方缩放 0.18215](https://github.com/willisma/SiT/blob/cbde832a40b153ccc79603412409da9c9b0c568c/sample.py)。 |
| RAE + DiT-DH-XL | [官方 README](https://github.com/bytetriper/RAE#provided-configs) 说明发布的是最佳模型，[官方配置](https://github.com/bytetriper/RAE/blob/a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041/configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml) 指向本实验的 ImageNet-256 权重。[论文表 8 及附录 D](https://arxiv.org/html/2510.11690v1) 的最佳模型为 800 epochs，batch 1024，约 1M 次更新。文件没有记录步数。 | DINOv2-B with registers，官方统计量和 ViT-XL 解码器。 |

两篇论文均以 EMA 报告结果。两份公开推理文件都只有一份参数，文件内没有可分别验证的在线权重和 EMA 标记。长训模型能减少早期训练的影响，单个发布点无法证明损失已达到平台期。两个系统仍有架构、训练预算、预训练、维度和优化配方的差别。100k 版本的统计文件中四个通道都是零偏置、0.18215 缩放，和 7M 的数值相同。两次训练来自不同配方，不能将差别全归给训练时长。

[官方 SiT 线性路径](https://github.com/willisma/SiT/blob/cbde832a40b153ccc79603412409da9c9b0c568c/transport/path.py) 中的时间 s 从噪声走向干净数据。旧探针的 t 从干净数据走向噪声，适配器使用 s = 1 − t 并翻转预测速度符号。保留官方输出头，恢复空间布局后取前 4 个通道。权重按 SHA-256 检查并严格加载。在相同测试输入上对照官方前向结果，见 [audit.json](audit.json)。

## 配对与复用

- [plan.json](plan.json) 保持 RQ1 的 8 张照片、2 个场景、2 个种子、3 档噪声、空类别、250 步 SDE Euler–Maruyama。每批 11 个输入 × 2 个起始时间，一张 GPU，22 个样本。优先生成金毛的两个种子，随后跳过已完成分片。
- 主分析按原图 latent 的理论信噪比匹配。设 r 是原图 latent 的 RMS，t 是参考时间，实际时间为 r / (r + (1−t)/t)。同一个模型的改动组与原图组保持相同时间和随机数。跨空间只匹配基准信噪比，无法匹配原始信息量或逐元素噪声。固定 t 是补充对照。
- 旧 RQ1 里 96 份原版 RAE 结果由完全相同的探针和权重生成。导入前核对原始运行签名、图片、每个分片的指标及 PNG 校验值。导入记录在 `cache/rae-import.json`。新结果与旧目录隔离，不需要重复跑 RAE。没有引入旧 RQ2 的短训模型。
- 首个工作作业 27682992，监控 27682993。历史在 `jobs.tsv`。监控在重启前检查 Slurm 状态，超时或抢占后从校验通过的分片续跑。所有分片完成后停止，程序错误或明确取消会暂停。

## 复核

在本目录执行以下命令。权重下载脚本会核对原始 RAE 和 VAE 依赖，需保留仓库已有的冻结实验目录。

```bash
source environment.sh
"$PYTHON" weights.py
"$PYTHON" test_release.py
"$PYTHON" test_ledger.py
"$PYTHON" ledger.py status
```

`compare.py` 在金毛两份分片完成后生成 `results/dog.pdf`、PNG 和逐种子 CSV。全量表格由工作作业生成，优先查看 `results/summary_matched_snr.csv` 和 `results/deltas_matched_snr.csv`。输出差值取 RAE 减去长训 SiT。每张图先对种子平均，避免把重复采样视为独立图片。

## 从现有分片生成图表

在本目录内运行。脚本只读取已保存的结果和原图，不启动采样或训练。

```bash
source environment.sh
"$PYTHON" compare.py
"$PYTHON" setup_plot.py
"$PYTHON" summary_plot.py
```

- [英文实验步骤图](results/setup.png) 用金毛例子说明两个实验的输入、对照和读数。另有 [PDF 版本](results/setup.pdf)。
- [最终 PDF](results/longrun.pdf) 和 [单页摘要](results/overview.png) 只展示圆盘实验与整图平移、随机方向的对照。第 2 至 3 页展示局部改动，第 4 至 5 页比较整图平移与等长随机方向，第 6 页比较多档噪声和固定时间，第 7 至 8 页列出全部 8 张照片的两次采样。
- [逐项对照](results/paired.csv) 中的 `rae_higher` 统计 RAE 的数值高于 7M 的照片数，数值高的含义随指标而变。[每张图的编辑响应](results/by_image.csv) 包含全部原始条件。指标来自量化前的浮点输出，热图根据保存的 8 位 RGB 生成。
- 总体随机与平移的像素差之比采用先平均再取比值。逐图统计在两个种子取平均后计算每张图的比例，低于 1 表示该图的随机方向引起的像素变化更小。图像变化的大小和保留目标平移方向是不同的读数。
- 设输入变化为 d，两次配对的输出差为 y。方向投影为 y 与 d 的内积除以 d 的平方范数，读数 1 意味着在 d 方向保留与原目标相同的分量。相对误差是 y 减 d 的长度除以 d 的长度。二者结合能区分正确方向上的响应和额外变化。像素 RMSE 衡量配对输出之间的总差异。
- 真实平移或加绿在编码之前实施。先在同一模型的潜空间计算真实改动，再打乱改动的空间位置或替换为高斯随机方向。`*_matched` 还匹配了改后潜变量的长度。局部圆盘内外分别匹配。所有方向比较均在模型内匹配扰动长度，跨模型的相对扰动大小可能不同。
- 仅编解码直接读取原始编码的解码结果。首次预测是对同一次加噪输入估计干净潜变量并解码。最终输出经过完整 250 步。原图及改动图在同模型同种子下共享起始时间、初始高斯噪声和每步随机数。

