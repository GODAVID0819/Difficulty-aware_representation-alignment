# 全量 ImageNet 上的 patch 对齐对照

在 NYU Torch 上从头训练三个 PFT-B。数组下标 0 为 Hard25%，1 为 Random25%，2 为 Uniform。三组都用冻结的 DINOv2-B，对齐第 4 层，权重 0.5；前 1,000 次更新做全量对齐，随后分别对最难的 64 个、随机的 64 个、全部 256 个位置取平均。Hard 与 Random 可用于检验位置选择，Uniform 同时改变了单个选中位置的权重。

每组训练 100,000 次更新，使用 1,281,167 张 ImageNet-1K 训练图、256×256 分辨率、seed 2025、microbatch 16 × 累积 4、BF16。每 10,000 步保存完整 checkpoint 并评估 EMA。最后额外评估 Current。验证集每类固定 10 张，共 10,000 张，采样 50 步，Inception 使用 FP32。比较入口同时核对训练清单、验证清单及终点指标。

## Torch 环境

如果使用随本分支提供的 Git bundle，把 `torch-imagenet-alignment.bundle` 传到自己的 scratch 后，可建立独立的运行目录。

```bash
cd /scratch/hm2991
git clone -b codex/torch-imagenet-alignment torch-imagenet-alignment.bundle torch-imagenet-alignment
cd torch-imagenet-alignment
```

从 Torch 登录节点上的项目根目录运行。项目和环境放在 `/scratch/hm2991` 下。默认环境为 `/scratch/hm2991/conda/envs/cv-repa`，训练通过 Singularity 挂载 Torch 的 ImageNet SquashFS。运行账号为 `torch_pr_111_tandon_advanced`。每个训练任务申请单张 H200、16 CPU、160 GB 内存和 24 小时。可在提交时用 `--time` 匹配本账号时限。

```bash
mkdir -p hpc/logs
bash hpc/torch/alignment.sbatch --plan
ls -lh /projects/work/public/ml-datasets/imagenet/imagenet-{train,val}.sqf
```

已有环境可以直接做下面的 GPU 验收。如果需要重建，请在当前 shell 指定独立环境路径，并在提交后续作业时保留此变量。安装使用仓库的 Python 3.12、PyTorch 2.8.0 / CUDA 12.8 和 torchvision 0.23.0 配置，预先缓存 DINOv2-B、VAE 和 Inception 权重。

```bash
export PFT_ENV_DIR=/scratch/hm2991/conda/envs/cv-repa-alignment
sbatch hpc/torch/alignment_setup.sbatch
```

## GPU 验收与正式训练

若提交过安装作业，先等它成功结束。以下验收对三个分支分别执行 2 次优化更新，立刻启用选择器，用每类 1 张验证图、2 步采样走通 Current/EMA、FP32 FID、保存与结果导出。验收数值只用于检查训练链路。Slurm 的 `afterok` 让正式数组在三组验收成功后启动。正式训练重新初始化。

```bash
smoke=$(sbatch --parsable --time=02:00:00 hpc/torch/alignment.sbatch smoke)
smoke=${smoke%%;*}
sbatch --dependency="afterok:$smoke" hpc/torch/alignment.sbatch train
```

如果单次时限不足，可在提交正式数组时改用两段各五万步。三组采用相同的续训方式。后一段从前一段的模型、EMA、优化器、调度器和选择器继续，主进程 RNG 从 checkpoint 恢复，数据顺序重新开始。

```bash
first=$(sbatch --parsable --dependency="afterok:$smoke" hpc/torch/alignment.sbatch first-half)
first=${first%%;*}
sbatch --dependency="afterok:$first" hpc/torch/alignment.sbatch second-half "$first"
```

## 汇总结果

记录正式数组 ID，并把下方的 12345 换成该 ID。两段模式使用后半段数组 ID，并加 `--stage second-half`。三组全部导出后运行。脚本将同一训练清单、同一验证清单、相同步数的三组 EMA 和 Current FID 写到标准输出。

```bash
python hpc/torch/compare_alignment.py 12345
```

每组导出在 `results/torch/alignment-<array>-<stage>-<experiment>/`，包含运行参数、训练与验证清单、日志、样图、指标与终点 checkpoint。中途的 checkpoint 在 `patch-forcing/logs/nyu-torch/` 下。这里的 PFT 三组只需要本仓库的模型和选择器实现。
