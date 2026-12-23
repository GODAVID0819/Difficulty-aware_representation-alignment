# What changes when we move a disk or perturb a latent?

[Visual setup](results/setup.png) · [Full report in Chinese](results/longrun.pdf) · [Per-image comparison](results/by_image.png) · [Paired measurements](results/paired.csv)

## An equal-length change can produce a very different output

For each photo and each model, shift the image 16 pixels right, fill the exposed strip with the channel means, then encode. In a separate branch, add a random vector to the original latent. Match the length of the edit and the norm of the resulting latent to the true shift. This fixes the component along the original latent while randomizing the perpendicular direction.

Compare each edited output with the same model's output from the unedited image. The table uses RGB root mean square differences on a 0 to 1 scale. It reports the mean over the two seeds for each image, then the mean over eight images.

| At baseline SNR 0.669 | VAE + SiT-XL/2 | RAE + DiT-DH-XL |
| --- | ---: | ---: |
| Whole-photo shift | 0.1650 | 0.2026 |
| Matched random direction | 0.2152 | 0.0638 |
| Random / shift, ratio of means | **1.304** | **0.315** |
| Photos with a larger response to the random direction | 8 of 8 | 0 of 8 |
| Random / shift with direct decoding only | 1.478 | 0.552 |

See [seed 0](results/directions_seed0.png) and [seed 1](results/directions_seed1.png). The ordering holds for both seeds of every image at the middle SNR. The ratio of means also stays above 1 for VAE and below 1 for RAE at SNR 9 and 0.111 and at a fixed time of 0.55. At SNR 0.111, two of the eight VAE image averages fall below 1. See the [noise comparison](results/paired.png).

Direct decoding already shows the difference, so a mechanism that acts only during diffusion cannot explain all of it. Denoising further reduces RAE's random response relative to its shift response. The two systems see different relative perturbation sizes. The mean edit length divided by original latent length is 1.00 for VAE and 0.73 for RAE. These are large edits. The experiment leaves sensitivity to infinitesimal or equally scaled cross-model edits open.

## Moving one disk also changes the surrounding image

Place a red disk of radius 32 pixels on a grayscale version of each photo. Move only the disk 16 pixels right. Compare the red intensity centroid and the paired RGB difference excluding the union of both disk positions. A separate control changes the disk from red to green without moving it.

| At baseline SNR 0.669 | VAE + SiT-XL/2 | RAE + DiT-DH-XL |
| --- | ---: | ---: |
| Horizontal displacement of red centroid | 15.34 px | 13.56 px |
| Change outside the disk area | 0.0287 | 0.0490 |
| Change outside with direct decoding only | 0.0122 | 0.0363 |

RAE showed greater changes outside the disk on all eight backgrounds at the middle SNR. The average ordering reversed under the strongest noise. The [heatmap](results/outside.png) shows where the changes occurred. The red centroid can also respond to newly generated red pixels elsewhere in the scene.

## Pairing and interpretation

Both models receive the same 256 × 256 crops. For a latent z, the noisy input is (1 − t)z + tε, with standard Gaussian noise. The target baseline SNR is ((1 − t) RMS(z) / t)² for the unedited latent. At SNR 0.669 the photo start times ranged from 0.481 to 0.541 for VAE and 0.582 to 0.587 for RAE. Each model reuses its start time, initial noise, and per-step random draws across edits. The two latent spaces have different dimensions, so the noise cannot be paired element by element across models. Both use null class 1000 and 250 Euler–Maruyama steps.

The two public releases differ in training, representation, decoder and denoiser. These comparisons show how the full systems respond to these interventions. They do not establish a causal effect of REPA, convergence, or semantic quality. See the [checkpoint notes and reproduction instructions](README.md).

Slurm worker 27682992 completed in 41 minutes 27 seconds. Monitor 27682993 stopped on completion. All 96 new SiT batches and 96 verified RAE batches from the original run passed the [integrity checks](results/coverage.json).
