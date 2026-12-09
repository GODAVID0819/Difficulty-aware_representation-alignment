# Experiments A and B: image dependence of spatial features

Forward-only comparison on the same 128 ImageNet validation images used in the 100K-to-101K LDS pilot. Six rows: final DINOv2-B/14 and PE-Core-G patch features from the clean crops, block-8 online SiT features at noise time 0.5 for vanilla and directly LDS-supervised (lambda 0.01) at 101K, and released DINOv2-B REPA and iREPA at 100K. Use the teacher-specific preprocessing of the existing 256-crop evaluation. All features use a 16×16 patch grid. DINOv3 is omitted by request.

**A.** Reuse the pilot's 128 class IDs, noise, groups of eight and per-position permutations. LDS is mean cosine similarity at Manhattan distance 1 minus mean cosine similarity at distances of at least 6. Drop = original LDS minus shuffled LDS. Shuffling independently per position breaks most within-image correspondence and retains location-specific distributions. The random permutations can include fixed points, as in the original pilot.

**B.** Average the input patch vectors at each position across all 128 images. Compute LDS of the original features, the single mean feature map, and each image after subtracting the map. For each metric apply cosine normalization after forming its input. These scores do not form an additive decomposition. The template can capture centered objects, composition and other shared image statistics as well as positional encoding. Subtracting the mean does not remove every source of position dependence. Read the residual difference between the two matched 101K SiTs to test whether LDS supervision increased spatial organization beyond this template.

Run `bash submit.sh six <account> <partitions>`. Per-model paired image scores, aggregate CSV and completion summary are saved under `runs/20261208_ab/six/`.

## Experiment C: proposed design only

Test whether the REPA target must belong to the current training image. A randomization in C reassigns a whole clean-image DINOv2-B/14 patch map; all 256 patches retain their spatial layout. The image, class label, Gaussian noise and velocity target of the SiT stay paired.

| Training arm | Target for image b |
|---|---|
| Vanilla SiT | Velocity target only |
| Direct LDS (lambda 0.01) | Velocity plus block-8 LDS |
| Normal REPA | DINO map of b |
| REPA, random other image | Intact DINO map of a different training image sampled independently of class |
| REPA, same-class other image | Intact DINO map of a different training image with b's class |
| REPA, shared position template | One fixed per-position mean DINO map computed from training images only |

Proposed first budget: start from the same vanilla SiT-XL/2 100K online/EMA/AdamW state and fine-tune for 1,000 updates. Use the existing no-teacher and LDS controls when the data and optimizer streams match. Otherwise rerun matched controls. For all REPA arms use the same block-8 projector and initialization, ordinary patchwise cosine REPA (coefficient 0.5), frozen teacher, clean 256-pixel ImageNet crops, global batch 256 and identical exposure to anchor images. Use a donor RNG independent of the anchor/noise/dropout streams. Pair donors from the training split without self-matches; use a class-indexed donor pool independent of the anchor batch so same-class matching never changes the anchor distribution. Resample donors across exposures. Use the same feature and normalization convention for all targets; average raw teacher maps before the patchwise cosine normalization for the fixed-template arm. Precompute that template once on a specified class-balanced training subset, disjoint from validation. Donor selection never changes the denoising labels. Use measured gradient norms and alignment loss to diagnose differences in target difficulty.

Primary comparison: endpoint FID-50K between normal REPA and same-class other-image REPA. Evaluate all arms with the same EMA, SDE Euler–Maruyama 250, CFG=1, batch 256 per GPU, paired labels/noise streams and a single documented ImageNet reference. Previously reported online-weight Euler-50 FIDs are a separate protocol. Also compare matched-time validation MSE and the A/B diagnostics. Normal REPA improving on vanilla while same-class wrong targets lose that benefit would support a role for image-specific correspondence within class. A difference only between same-class and unrestricted donors is compatible with a class-level benefit. Wrong-image targets can themselves produce conflicting gradients, so these contrasts alone cannot establish a unique mechanism. Replicate promising differences across training seeds.
