# Reflecting the teacher grid

Torch job 26782987 trains matched PFT-B arms for 20k updates with batch 64, projection at block 4 and coefficient 0.5. The teachers are frozen DINOv2-B and a random bias-free MLP on clean latent patches. Both reflected arms share the axis per image. Reflection preserves the teacher tokens, distance groups and LDS but changes their assigned locations.

| Arm | EMA FID-10K | Block 4 MSE | Block 12 MSE |
|---|---:|---:|---:|
| [Vanilla](vanilla.png) | 238.75 | 0.24190 | 0.22393 |
| [DINO](dino.png) | 237.83 | 0.25024 | 0.22144 |
| [Reflected DINO](dino_flip.png) | 242.21 | 0.25405 | 0.22285 |
| [MLP](mlp.png) | 248.55 | 0.23202 | 0.22459 |
| [Reflected MLP](mlp_flip.png) | 239.71 | 0.23752 | 0.22380 |

Reflection changes FID by +4.38 for DINO and -8.84 for the MLP. Neither MLP beats Vanilla. Predictability and gradient strength may change with correspondence. Probes use the [joint readout](../clean-latent-probe/README.md) at clean time 0.5. FID uses 50 Euler steps with CFG 1 and EMA decay 0.9999.

![Position controls](summary.png)

[Plan](plan.json) · [FID](fid.json) · [Readouts](probe.csv) · [Workflow](../../../hpc/torch/mechanism/README.md)
