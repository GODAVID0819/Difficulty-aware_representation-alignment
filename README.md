# Difficulty-aware representation alignment

This project asks whether hard-to-denoise image patches benefit more from
alignment to a frozen vision encoder than easy patches. The starting code in
[`patch-forcing/`](patch-forcing/) comes from [Patch Forcing](https://github.com/CompVis/patch-forcing).
The first controlled comparison uses the same Patch Forcing B backbone and
ImageNet-256 training setup with either no alignment or uniform REPA-style
alignment to clean-image DINOv2-B patch features.

The supported Python package, training and evaluation commands, and dated experiments live in [codebase/](codebase/README.md). The original Patch Forcing setup below documents the earlier reproduction workflow.

## Original implementation

| Run | Config | Alignment |
| --- | --- | --- |
| Patch Forcing B baseline | `imnet-pft-b` | None |
| Uniform REPA | `imnet-pft-b-repa` | Negative patchwise cosine similarity, weight 0.5 |

The uniform REPA model projects features after transformer block 4 to the
768-dimensional DINOv2-B token space. A frozen DINOv2 teacher sees the whole
clean 256-pixel crop resized to 224 pixels, yielding a 16-by-16 patch grid that
matches the model's latent tokens. The teacher is used only during training.
The baseline and REPA trainers also log the within-image Pearson correlation
between predicted patch uncertainty and patch velocity error at noise levels
0.25, 0.50, and 0.75 during validation.

## Running the first comparison on NYU Torch

The Torch runner uses NYU's read-only ImageNet SquashFS overlays through
Singularity and loads `/imagenet/train` and `/imagenet/val` as class folders.
It uses a frozen Diffusers VAE and a cached frozen DINOv2-B teacher for the
alignment run. See [`hpc/torch/README.md`](hpc/torch/README.md) for environment,
upload, and Slurm instructions. All project writes stay under `/scratch/hm2991`.

The paired synthetic and real-ImageNet smoke jobs passed on one H200. A paired
100-update job also passed at batch size 64 with BF16, compilation, checkpointing,
and the configured 40-batch validation. These checks establish that the data,
model, teacher, sampling, metrics, and checkpoint paths work. They are too short
to establish generation quality or validate the difficulty-guided hypothesis.
This repository contains no ImageNet images or trained project checkpoints.

## Research TODO

1. [x] Wire a matched no-alignment baseline and uniform REPA training run.
   [ ] Train both and establish FID and diversity results.
2. [x] Use Patch Forcing's uncertainty head as a patch difficulty estimate and
   log its correlation with local denoising error at several noise levels.
   [ ] Validate the correlation on held-out ImageNet images.
3. [ ] Add difficult-patch, easy-patch, and random-patch alignment with equal
   selected-patch budgets; compare each with uniform alignment.
4. [ ] Run loss-weight and alignment-layer ablations, visualize selected
   patches, and prepare the report.

The design follows [REPA](https://arxiv.org/abs/2410.06940) for clean-image
representation alignment and [Patch Forcing](https://arxiv.org/abs/2604.19141)
for patchwise denoising and uncertainty prediction.
