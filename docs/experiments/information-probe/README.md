# Six-layer probes and masked recovery

Job 26820304 freezes the five 20k EMA models from the [reflection study](../spatial-flip/README.md). Read blocks 2 through 12 in steps of two at clean times 0.25, 0.5 and 0.75. Null class labels and hidden-only probes prevent label leakage. These differ from joint readouts that also use the noisy input.

| Block 4 at clean time 0.5 | Clean MSE | Masked MSE | Top-1 | DINO cosine |
|---|---:|---:|---:|---:|
| Vanilla | 0.24218 | 0.38106 | 4.85% | 0.3500 |
| DINO | 0.24973 | 0.39605 | 7.25% | 0.3770 |
| Reflected DINO | 0.25336 | 0.40695 | 6.40% | 0.3669 |
| MLP | 0.23240 | 0.36679 | 6.45% | 0.3629 |
| Reflected MLP | 0.23777 | 0.37719 | 5.65% | 0.3567 |

DINO minus MLP has masked MSE +0.02926 with paired 95% interval [0.02801, 0.03050]. The top-1 gap is +0.80 percentage points [-0.18, 1.78]. The masked MSE differences at block 12 are -0.00169, -0.00474 and -0.00598 in order of increasing clean time. Only the readout depth changes. Training always aligned block 4.

![Paired contrasts](summary.png)

[Plan](plan.json) · [Readouts](information.csv) · [Paired contrasts](paired.csv) · [Workflow](../../../hpc/torch/followup/README.md)
