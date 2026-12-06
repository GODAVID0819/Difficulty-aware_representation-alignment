# 原始 REPA 与 Patch Forcing 四组实验

## 当前状态

本轮实现独立原始 REPA 对照、hard 权重消融、四组训练入口及生成报告。
这份代码准备的是新实验；已有五万步结果没有被改名为新对照组结果。
已按最新要求准备前三组十万步/一万张评估、第四组五万步/一千张评估；提交与GPU验收状态见 results/burst-fourway-100k/submission.json。

| 数组下标 | 方法 | 骨干与训练 | 对齐损失 |
| --- | --- | --- | --- |
| 0 | 原始 Patch Forcing | PFT-B，原有 patchwise flow 与 uncertainty loss | 无 |
| 1 | 原始 REPA | 官方 SiT-B/2、官方 SILoss，整张图共用一个随机时间 | 全部 patch，系数 0.5 |
| 2 | Hard 25% | PFT-B + 现有 hard 选择 | `0.5 × Σ选中损失 / 64` |
| 3 | Hard 25% 不放大局部权重 | 与第 2 组相同的模型、选择器和训练配置 | `0.5 × Σ选中损失 / 256` |

最后一组每个选中位置的直接 REPA 系数与全量对齐一致，整体平均对齐项约为原
hard 的四分之一；它不是保持整体对齐强度不变的实验。选中数、mask 规则、
基础去噪损失均不变。两种 hard 在最初 1000 更新使用相同的全量对齐 warmup，
之后才切换到各自的选中损失。训练日志记录完整网格归一化标志和有效系数
（原 hard 为 0.5，不放大组为 0.125），结果收集器会检查它们。

## 官方代码的边界

官方仓库：<https://github.com/sihyun-yu/REPA>

独立克隆目录：`repa-original/`。锁定提交：
`67f714503e3892f993844aab088ffc5791c92613`。
`repa_upstream.json` 记录官方所有跟踪文件的 SHA256；运行及打包时校验。
官方模型、损失、采样器和 encoder loader 均未修改。适配入口位于
`hpc/burst/repa_original.py`，不导入 PFT 模型、trainer、flow 或 uncertainty loss。
仅共享纯验证清单选择函数，使评估图像一致。

为了在现有单卡预算下比较，本轮采用 SiT-B/2，而不是论文标题结果使用的 XL
模型和数百万次更新。SiT-B 与 PFT-B 均为 12 层、宽度 768 的 B 级骨干；
参数总数会由实际运行记录，不假定完全相等。保留原始 REPA 的 uniform image
timestep、linear path、velocity objective、对齐第 8 层、DINOv2-B、系数 0.5。
现有 PFT hard 对齐第 4 层，且有不同的时间采样与 uncertainty loss。
因此这是两种完整方法的比较；不能单靠它归因某一层或某个组件。

单卡适配还修复了官方训练循环中依赖 `model.module` 的 checkpoint 写法，
按完整 optimizer update 而不是 microbatch 记录保存、EMA 和训练进度。
数据从 Burst ImageNet overlays 读取并在线编码，不要求另做全量 latent 数据集。
共享 VAE `stabilityai/sd-vae-ft-ema`、输入裁剪、有效 batch64、学习率 1e-4、
EMA0.9999、BF16 和 seed2025。这些是控制预算的适配，不应称为逐项复现论文配置。
原始 REPA 保留官方 DINOv2 的 normalize 后 resize 预处理，与当前 PFT teacher
的 resize 后 normalize 不完全相同；此差异保留并在解释结果时披露。

## 训练预算与验收

按最新要求：前三组从头训练 **100000 次 optimizer update**，第四组从头训练 **50000 次**；每 10000 次保存和验证。前三组使用相同的10000张验证清单，第四组使用历史1000张清单。训练均使用完整的1281167张ImageNet训练集，并逐文件名/标签校验inventory hash一致。
不把旧 hard 权重用于不放大组，也不混合旧续训轨迹与新的从头对照。
单个任务申请 1 张 A100、12 CPU、24 小时，最多并行 4 组；
需要在实际提交前查看当前分区的时间上限。按旧 PFT 测速，十万步是每组十余小时
量级，原始 SiT 的实际速度尚未实测，24 小时是申请上限而不是收敛保证。

每个数组任务先运行 GPU 验收：PFT 各 1002 更新（跨过选择器 warmup），
原始 REPA 2 更新；均做完整 current/EMA FP32 FID-1000 和 checkpoint 导出。
只有验收通过才启动该组的长训。主训练重新初始化，不继承验收权重。
任一组验收失败不会启动该组主训练，其他组的通过不代表整轮通过。

```bash
# 本地/有网络的环境准备官方克隆；已有且版本正确的目录不会被覆盖。
bash hpc/burst/setup_repa.sh

# 仅打印四组真实命令及预算，不占 GPU，不提交 Slurm。
python hpc/burst/fourway.py --run-id fourway-review

# 在 Burst 门户提供的 shell 中，从已上传的新 checkout 提交。
# 仅使用课程 account 与 c12m85-a100-1，不经过 Torch 集群。
mkdir -p hpc/logs
export PFT_PROJECT_ROOT="$PWD"
sbatch --export=ALL,PFT_PROJECT_ROOT hpc/burst/fourway.sbatch
```

新 checkout 需要包含源码包中的 `repa-original/` 和 pin 清单。
无需复制其嵌套 `.git`；源码快照会显式打包被父仓库忽略的官方文件。
已有 `/scratch/<netid>/envs/cv-repa` 环境用于两种方法，不自动重装 PyTorch，
也不启动 notebook。原始 REPA 的 DINOv2 torch.hub 权重可能需要首次下载；
GPU 验收会暴露缓存、依赖或网络问题。

## 输出与比较

每个方法保存完整日志、源码快照、训练配置/参数、验证清单、checkpoint、
TensorBoard、各阶段 EMA 图像，以及最终 current/EMA 图像。
每组固定保存前 64 张验证样本的网格；标签顺序和每批初始 Gaussian noise
在四组间相同，采样均为 50 步 Euler、CFG1。
原始 REPA 的 ODE 时间方向为噪声 1→数据 0，PFT 使用其原有流方向。
图像不能只挑选好看的样本。

Inception/FID 独立使用 FP32，生成器仍是 BF16。前三组以FID-10000比较，第四组只与历史五万步FID-1000比较，不跨样本数排名；
更大评估和多个种子仍是形成可靠结论所必需的步骤。

```bash
python hpc/burst/compare_fourway.py \
  --root results/burst --run-id fourway-<实际数组ID> \
  --output results/burst/fourway-<实际数组ID>-final
```

收集器要求四组全部成功，前三组训练步数和验证清单hash相同，第四组为五万步且清单hash与历史一致，全部训练集inventory hash相同，最终 current/EMA
FP32 指标完整、hard 归一化设置正确，并且实际图像文件存在；随后输出 JSON、
CSV 和离线 HTML 并列样本报告。未完成时不生成排名。
大 checkpoint 单独归档；`results.tar.gz` 只包含便于下载的报告和日志。

原始 REPA 的恢复入口可恢复模型、EMA、Adam 和主进程 RNG，但不恢复 worker
数据位置；任何此类续训必须标注数据顺序重启。默认本轮方案均从头训练，
不依赖该恢复入口。

## 保留权重与后续续训

每10000更新保留完整checkpoint，不删除较早阶段的权重。PFT包含模型、EMA、Adam、
scheduler、selector计数和主进程RNG；原始REPA包含模型、EMA、Adam、步数和RNG。
保存采用临时文件写完后再替换，避免中断留下半个权重文件。
PFT导出checkpoint_inventory.json，记录所有阶段权重在远端日志目录的位置；
结果包另保留最终完整checkpoint。原始REPA的checkpoints目录保存全部阶段。

第四组五万步完成后，可以从其完整状态接着到十万步，目标步数是总步数：

```bash
bash hpc/burst/run_comparison.sh \
  --experiments imnet-pft-b-repa-hard-unscaled \
  --resume-run results/burst/fourway-<数组ID>-main-3/imnet-pft-b-repa-hard-unscaled \
  --steps 100000 --validation-every 10000 --checkpoint-every 10000 \
  --samples-per-class 1 --compare-current-ema --run-id unscaled-50k-to-100k
```

保持相同方法、训练设置和验证清单。连续多次续训也受支持，不再要求源实验必须
从随机初始化开始。旧检查点没有RNG时会明确标记重启；新检查点恢复主进程RNG。
worker数据位置目前不恢复，续训会重启数据顺序，不能称为逐位无缝续训。
这些保留和恢复能力不自动提交额外训练。
