# Preregistered trainable-backbone extension

This protocol was fixed before inspecting any from-scratch test result. It complements rather than replaces the frozen-ViT case study. Negative, null, divergent, and mixed results remain in the public outputs.

## Question

When the visual encoder is randomly initialized and trained end to end, do hyperbolic prototype objectives shape a better remote-sensing representation than cosine or the correct clipped flat-distance limit?

This is not presented as a fully hyperbolic convolutional network. It follows the hybrid architecture used by most ECCV tutorial image experiments: a Euclidean image encoder learns jointly with a geometry-specific embedding and prototype head. A fully Möbius MLP is not used as a primary vision model because flattening images discards spatial structure and would not be architecture-matched to a CNN.

## Shared model and training protocol

- Dataset: the existing read-only NWPU-RESISC45 directory and the exact cached 60/20/20 row split.
- Input: 64×64 RGB.
- Training augmentation: random resized crop with scale 0.7–1.0, horizontal flip, vertical flip, and a random 0/90/180/270 degree rotation. Validation, test, and retrieval gallery use deterministic resize only.
- Normalization: ImageNet channel mean and standard deviation for all models; no pretrained weights are loaded.
- Encoder: four `Conv(3×3) → BatchNorm → ReLU → MaxPool` blocks with widths 16, 32, 64, 128, followed by global average pooling.
- Head dimension: 128; 45 trainable leaf prototypes.
- Optimizer: AdamW, learning rate 3e-4, weight decay 1e-4; cosine schedule; batch size 512; 30 epochs.
- Model selection: highest validation top-1, ties resolved by earliest epoch. Test data are never used for epoch or hyperparameter selection.
- Seeds: 0, 1, and 2. Within each seed, encoder, projection, and prototype initialization and data-order/augmentation generators are matched across geometries.
- All heads include the same learned positive inverse-temperature scalar initialized at 1, removing a fixed-logit-scale advantage.

## Three matched heads

1. `cosine`: affine projection, L2-normalized embeddings/prototypes, cosine logits.
2. `flat`: affine projection, tangent clipping at radius 4, logits `-2 ||z-p||_2`.
3. `hyperbolic`: the same clipping, `exp_0^c`, and negative Poincaré distance with `c=0.01`.

The flat and hyperbolic settings are transferred unchanged from the validation-selected frozen-feature ablation. There is no new scratch-specific curvature or radius sweep.

## Ordered conditions

### 1. Balanced full training set

Use all 420 training images per class. This tests ordinary end-to-end classification and retrieval.

### 2. Low-shot training

Use the existing nested subset of 42 images per class, selected with seed 2026. This condition was chosen before this experiment because it gave the largest hyperbolic-versus-cosine difference in the frozen-feature study.

### 3. Long-tailed training

Keep validation/test balanced and use the existing exponential imbalance-ratio-50 schedule with maximum 420 images/class and class-frequency order seed 2026.

## Outputs and diagnostics

For every condition and seed, report:

- leaf top-1, coarse accuracy, hierarchical precision/recall/F1, and tree distance;
- exact-class Recall/Hit@1,5,10, mean tree distance@k, and parent precision@k;
- validation-selected epoch, learned logit scale, clipping fractions, embedding radius, boundary utilization, wall time/epoch, peak GPU memory, and failure/divergence status;
- many/medium/few accuracy for the long-tail condition; and
- training curves and paired per-seed differences.

Store tables in `results/scratch/`, figures in `figures/scratch/`, and checkpoints in ignored `runs/scratch/`. A results-only notebook must never launch training.

## Interpretation rules

- `hyperbolic > flat > cosine`: evidence for a residual curvature benefit plus a broader distance-head benefit.
- `hyperbolic ≈ flat > cosine`: benefit is attributable to metric/normalization/optimization, not negative curvature.
- `flat ≥ hyperbolic`: negative curvature is not helpful in that condition.
- `all similar`: geometry does not materially affect the learned encoder under this budget.
- Divergence or slower convergence is a result, not a reason for post-hoc tuning.

Three optimization seeds on one fixed split support descriptive, not inferential, claims. The published hierarchy remains provisional pending human verification.

## Pre-result feasibility amendment

A training-only smoke benchmark on 1,024 images showed that the initial 96×96, 32/64/128/256, batch-256, 50-epoch design would require several hours for 27 runs. Before inspecting any validation or test result, the protocol was reduced to the 64×64, 16/32/64/128, batch-512, 30-epoch design written above. Conditions, heads, seeds, selection, metrics, and interpretation rules did not change. The smoke benchmark was not retained as a scientific run.
