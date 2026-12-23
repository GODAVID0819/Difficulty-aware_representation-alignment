# PFT-B target, depth and duration experiments

The best strategy changes with the budget. Under single-layer block-12 supervision, Low leads at 20k, the 30k taper leads at 50k, and Vanilla leads at 100k. These observations refer to different training policies. The [two-layer comparison](../paired/README.md) has its own matched controls.

![EMA FID by budget](schedule-summary.png)

| Study | Torch job | Design and main observation |
|---|---:|---|
| [Stronger teacher](strong/) | 26997679 | Reuse the five 20k calibration checkpoints. At clean time 0.5 and readout layer 8, DINO 1.31 versus 0.5 changes top-1 by 0.00 points and masked MSE by +0.00870. |
| [Depth](depth/fid.json) | 26997680 | Align block 4, 8 or 12 for 20k. Moving from 4 to 12 improves FID by 13.74 for DINO and 0.66 for the frozen MLP. |
| [Targets](targets/fid.json) | 27083725 | At block 12 and 20k, shuffling within images costs 41.29 FID. Repeating the global mean costs 47.87, swapping images costs 16.73. |
| [Long](long/fid.json) | 27083726 | Continue the depth checkpoints. At 100k the 80k fade beats continuous DINO by 3.46 points but trails Vanilla by 0.67. |
| [Noise](noise/fid.json) | 27194838 | Train from scratch. High minus Uniform at 50k is -0.79. Low minus Uniform goes from -6.28 at 20k to +0.37 at 50k. |
| [Early](early/fid.json) | 27194839 | Fork the 20k DINO model. Stop20 minus Vanilla is +0.33 at 100k. Fast30 beats Vanilla by 5.38 at 50k and trails by 0.66 at 100k. |

## Protocol

All training comparisons use PFT-B, ImageNet-256, effective batch 64, EMA 0.9999, 50 Euler steps and 10,000 fixed validation images with ten per class. The shared 50k controls in Noise and Long agree. Earlier block-4 experiments use separate protocols.

PFT time t measures clean signal. Low uses t, Mid uses 4t(1-t), High uses 1-t and High Only selects t below 0.5. Each microbatch normalizes the weights to mean one, so image weights can also change. The noise variants end at 50k. Uniform keeps block-12 DINO at 0.5. Stop20 turns off the teacher immediately at 20k. Fast30, Medium50 and Fade80 follow a cosine from 20k to their respective endpoints. Boost increases to 1.31 by 25k. Denoising continues after alignment ends. Teacher use alone does not determine GPU hours.

[FID scores](schedule-fid.csv) · [Gradient measurements](schedule-gradients.csv) · [Paired MSE](schedule-paired-mse.csv) · [Two-head ablations](../ablation/README.md)

Run `python docs/experiments/repa-schedule/verify.py` from the project root to verify plans, code hashes, cohorts, probe means and FID. [Depth workflow](../../../hpc/torch/depth/README.md) · [Target and long runs](../../../hpc/torch/extend/README.md) · [Noise and duration](../../../hpc/torch/schedule/README.md)

The archived plans retain the original source hashes. The public versions of the continuation scripts and reference JSON use portable scratch paths. The verifier maps the two affected historical hashes to their published equivalents and checks the current files against them.
