# Probing clean latents and spatial correspondence

Use the same Torch environment, offline teacher and VAE cache, ImageNet overlay and CUDA keeper as the training study. The original upload used this archive layout.

```bash
cd /scratch/$USER
tar -xzf repa-torch.tar.gz
cd repa-torch
bash hpc/torch/mechanism/submit.sh both
```

For manual submission, create the log directory first.

```bash
mkdir -p hpc/logs
sbatch hpc/torch/mechanism/probe.sbatch
sbatch hpc/torch/mechanism/flip.sbatch
```

## Readout

The probe uses the three 100k EMA weights from array 25881870. It evaluates the same fixed latent samples, labels and noise at clean times 0.25, 0.5 and 0.75. Each ridge fit predicts a 16-component clean patch. The primary contrast is Hard25 minus Uniform using the noisy patch and block 4 at clean time 0.5.

## Spatial control

Train Vanilla and four block-4 alignment arms for 20k updates with matched inputs. The DINO teacher uses the clean RGB crop. The random bias-free MLP maps a clean 16-dimensional patch through a 1024-unit GELU layer to 768 outputs. A random horizontal or vertical reflection is shared by the two flipped teachers per image. It preserves grid distances, LDS and the token set. Compare FID within teacher type. Gradient measurements use the first microbatch at logging steps.

## Tracking and restart

```bash
squeue -u "$USER"
cat hpc/logs/mechanism-jobs.tsv
bash hpc/torch/mechanism/submit.sh flip --run-id 12345
bash hpc/torch/mechanism/submit.sh probe --run-id 12346
```

Use the initial job ID in place of 12345 only after the original job exits. Keep the large model states on Torch and retrieve the review archives.
