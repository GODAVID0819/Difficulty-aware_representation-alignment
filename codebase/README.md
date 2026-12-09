# Diffusion alignment

The installable package in `src/diffusion_alignment/` owns the class-conditional diffusion backbones and standard Patch Forcing training code. New experiments import this package. A dated experiment directory owns the proposed method, configuration, Slurm worker and monitor, checkpoints, and results. Move a method into the shared package when it becomes a supported baseline, together with a compatibility test.

| Location | Contents |
| --- | --- |
| `src/diffusion_alignment/models/` | DiT, Patch Forcing with optional REPA projection, and SiT. Model parameter names match the corresponding upstream models. |
| `flow.py`, `repa.py`, `difficulty.py` in the package | LTG patch times, flow matching and uncertainty losses, frozen DINOv2 patch targets, cosine alignment, and within-image difficulty correlation |
| `data.py`, `vae.py`, `training.py` in the package | ImageNet class folders, frozen SD VAE, and single-device gradient accumulation |
| `experiments/YYYYMMDD_short_name/` | Study-specific code. The batch-16 PFT archive owns its selective weighting and paired evaluation. The block-8 SiT experiment owns its differentiable LDS loss. |
| `tests/` | Offline CPU tests for model, objective, checkpoint and effective-batch behavior |

## Run from the repository root

Use the existing Patch Forcing environment or install the package with the training extra.

```bash
python -m pip install -e './codebase[training]'
python -m diffusion_alignment.train --help
python -m diffusion_alignment.evaluate --help
```

For an existing environment, `export PYTHONPATH="$PWD/codebase/src${PYTHONPATH:+:$PYTHONPATH}"` also works. The shared package can run without adding the historical research or experiment folders to the import path.

The following command illustrates a standard uniform REPA run on one GPU. Set `EXPERIMENT_DIR` to the dated experiment directory and supply the mounted ImageNet splits and a Diffusers VAE. For offline DINOv2 weights, add `--teacher-repo` and `--teacher-weights` with the local torch.hub source directory and ViT-B/14 checkpoint.

```bash
python -m diffusion_alignment.train \
  --train-dir /imagenet/train --vae "$SD_VAE_DIR" --alignment uniform \
  --global-batch-size 256 --microbatch-size 16 --steps 100000 \
  --run-dir "$EXPERIMENT_DIR"
python -m diffusion_alignment.evaluate \
  --checkpoint "$EXPERIMENT_DIR/last.pt" --val-dir /imagenet/val
```

The training entry point supports plain PFT-B/2 (`--alignment none`) and uniform REPA. Both batch sizes are explicit. With 256/16 it accumulates 16 microbatch means, clips gradients once and advances AdamW and the schedule once per 256 images. Step counts refer to optimizer updates. The PFT time convention runs from noise at 0 to clean at 1. The standalone SiT model takes one time per image; its experiment supplies the SiT flow convention.

The trainer writes online weights, optimizer and scheduler state, completed step and configuration atomically to `last.pt`. Repeat the command with `--resume` to continue. The data order and training random draws are keyed to the seed and completed step. Evaluation reports velocity MSE and mean within-image difficulty Pearson on one validation image per class at three fixed times. Use the archived experiment's evaluation for historical paired LDS and FID comparisons. Historical model state dicts load strictly into matching architectures; their original runners handle their optimizer/checkpoint formats.

## Attribution

The PFT and DiT implementation was originally developed by CompVis at LMU Munich. Based on Johannes Schusterbauer, Ming Gui, Yusong Li, Pingchuan Ma, Felix Krause, and Björn Ommer, *Denoising, Fast and Slow: Difficulty-Aware Adaptive Sampling for Image Generation*, CVPR 2026. The SiT implementation is adapted from the repository's iREPA LDM reference. The package includes the upstream license texts. [Patch Forcing paper](https://arxiv.org/abs/2604.19141) · [Patch Forcing license](src/diffusion_alignment/licenses/Patch-Forcing.txt) · [iREPA license](src/diffusion_alignment/licenses/iREPA.txt)
