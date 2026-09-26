# End-to-end from-scratch experiment report

**Execution date:** 2026-09-19

**Status:** complete: 27/27 training runs and 27/27 held-out evaluations; zero divergences.
**Purpose:** test whether the frozen-feature conclusions survive when a small visual encoder is learned jointly with the geometry-specific head.

## Executive conclusion

Training the encoder from random initialization changes the answer substantially.

- On balanced full-data NWPU, both distance heads clearly beat cosine: **52.22 ± 0.57% flat** and **52.34 ± 0.58% hyperbolic**, versus **44.80 ± 0.43% cosine**.
- Hyperbolic adds almost nothing over its proper flat control: **+0.12 percentage points**.
- At 42 images/class, cosine is best: **28.11 ± 0.53%**, versus **25.67 ± 1.08% flat** and **25.80 ± 0.91% hyperbolic**.
- At imbalance ratio 50, cosine is again best: **18.78 ± 0.37%**, versus **17.60 ± 0.30% flat** and **17.65 ± 0.27% hyperbolic**.
- Therefore, from-scratch training supports a distance-head benefit on balanced data, but it does **not** support a general hyperbolic advantage in low-shot or long-tail remote-sensing training under this small-model budget.

This is a useful negative result. The positive low-shot and long-tail effects from the frozen-ViT experiment do not automatically survive when the representation must be learned from sparse supervision.

## 1. Relationship to the ECCV tutorial

The ECCV tutorial is a valuable teaching reference: [Image Classification with Euclidean and Hyperbolic Neural Network](https://hyperbolic-representation-learning.readthedocs.io/en/latest/notebooks/1_Simple_NN_in_Euclidean_and_Hyperbolic_space.html). Its first notebook demonstrates Euclidean linear layers versus Möbius linear layers in a small MNIST network. The later image-embedding and clipping notebooks use a Euclidean CNN/ResNet encoder with a hyperbolic output space or prototype objective.

This study follows the latter hybrid structure rather than claiming to be a fully Möbius convolutional network. The encoder is a small Euclidean Conv-4 trained end to end; only the projection, clipping, similarity, prototypes, and loss differ across heads. A flattened-image Möbius MLP would discard spatial structure and would not be an architecture-matched remote-sensing baseline.

The tutorial code is pedagogical, not a protocol to copy unchanged. In the pasted MNIST example, `testset_small` is sampled from `main_trainset`, and the Euclidean and hyperbolic models use different optimizers. Those choices are not used here.

## 2. Preregistered and amended protocol

The complete protocol is in [SCRATCH_EXPERIMENT_PLAN.md](SCRATCH_EXPERIMENT_PLAN.md). Before any validation or test result was inspected, a training-only benchmark showed that the initial 96×96/50-epoch design would take several hours. The feasibility amendment reduced it to a genuinely small tutorial network:

- 64×64 RGB inputs;
- four Conv–BatchNorm–ReLU–MaxPool blocks with widths 16, 32, 64, 128;
- global average pooling and a 128-dimensional head;
- AdamW, learning rate 3×10⁻⁴, weight decay 10⁻⁴;
- batch size 512, cosine learning-rate schedule, 30 epochs;
- same ImageNet normalization and spatial augmentation for every head;
- random resized crop, horizontal/vertical flips, and random 0/90/180/270° rotation during training;
- deterministic resize only for validation, test, and retrieval gallery;
- three optimization seeds: 0, 1, 2.

The feasibility smoke run was not used as a scientific result.

## 3. Matched heads

All models use the same randomly initialized encoder and the same learned positive inverse-temperature scalar, initialized at 1.

1. **Cosine:** normalized projected embeddings and prototypes with cosine logits.
2. **Flat distance:** tangent clipping at radius 4 and logits \(-2\lVert z-p\rVert_2\).
3. **Hyperbolic:** the same clipping and \(\exp_0^c\), with \(c=0.01\), followed by negative Poincaré distance.

The flat and hyperbolic settings are transferred from the frozen-feature validation-selected ablation. No scratch-specific curvature or radius sweep was performed.

The inverse-temperature parameter is shared across all heads so a fixed logit-scale advantage cannot explain the comparison. The learned scale remains close to one in every condition.

## 4. Data and evaluation

The raw NWPU-RESISC45 directory is read-only. The fixed cached index supplies the same 60/20/20 per-class split as the frozen study: 18,900 training, 6,300 validation, and 6,300 test images.

The three conditions are:

- **balanced:** all 420 training images per class;
- **lowshot42:** the existing nested 42-image-per-class subset, sampling seed 2026;
- **longtail50:** the existing exponential imbalance-ratio-50 training schedule, with balanced validation/test and frequency-order seed 2026.

Epoch selection uses highest validation top-1 with earliest-epoch tie breaking. Test and retrieval are evaluated only after every model in that condition has finished training. Retrieval queries are test images and the gallery is the corresponding training subset. Relevance and hierarchical metrics follow the definitions in `EXTENDED_EXPERIMENT_REPORT.md`.

The hierarchy remains the provisional author-defined 11-coarse/45-leaf grouping from Li et al. (2022), pending human verification.

## 5. Results: balanced full-data training

| Metric | Cosine | Flat distance | Hyperbolic | H − F |
| --- | ---: | ---: | ---: | ---: |
| Top-1 | 44.80 ± 0.43% | 52.22 ± 0.57% | **52.34 ± 0.58%** | +0.12 pp |
| Coarse level-1 accuracy | 60.75 ± 0.40% | 65.53 ± 0.57% | **65.73 ± 0.60%** | +0.20 pp |
| Hierarchical F1 | 52.78 ± 0.41% | 58.88 ± 0.55% | **59.04 ± 0.55%** | +0.16 pp |
| Mean tree distance | 1.8890 ± 0.0163 | 1.6449 ± 0.0218 | **1.6385 ± 0.0219** | −0.0063 |
| Hit@10 | 82.75 ± 0.32% | **87.44 ± 0.17%** | **87.45 ± 0.11%** | +0.01 pp |
| Parent precision@10 | 57.91 ± 0.15% | **61.47 ± 0.30%** | 61.42 ± 0.33% | −0.05 pp |
| Test clipping fraction | 0% | 7.28 ± 0.39% | 9.16 ± 0.38% | — |
| Learned inverse temperature | 1.131 ± 0.001 | 1.153 ± 0.0004 | 1.153 ± 0.0003 | — |

The clear result is **distance-head versus cosine**, not hyperbolic versus flat. Hyperbolic is effectively tied with flat on every major metric.

## 6. Results: 42 images/class

| Metric | Cosine | Flat distance | Hyperbolic | H − F |
| --- | ---: | ---: | ---: | ---: |
| Top-1 | **28.11 ± 0.53%** | 25.67 ± 1.08% | 25.80 ± 0.91% | +0.14 pp |
| Coarse level-1 accuracy | **43.71 ± 1.00%** | 40.71 ± 2.60% | 40.82 ± 2.47% | +0.11 pp |
| Hierarchical F1 | **35.91 ± 0.73%** | 33.19 ± 1.78% | 33.31 ± 1.63% | +0.12 pp |
| Mean tree distance | **2.5636 ± 0.0292** | 2.6724 ± 0.0713 | 2.6675 ± 0.0651 | −0.0049 |
| Hit@10 | 70.72 ± 0.40% | **71.37 ± 0.76%** | **71.38 ± 0.66%** | +0.01 pp |
| Parent precision@10 | **38.64 ± 0.44%** | 38.51 ± 0.55% | 38.50 ± 0.51% | −0.01 pp |
| Test clipping fraction | 0% | 33.86 ± 0.92% | 34.22 ± 1.00% | — |

This is a negative scratch result for both distance heads. It contrasts directly with the frozen-feature 42-shot result, where hyperbolic exceeded cosine by 4.42 points. The likely explanation is that a 42-image-per-class subset is insufficient for this small randomly initialized encoder to learn a reliable visual representation under the fixed budget.

## 7. Results: imbalance ratio 50

| Metric | Cosine | Flat distance | Hyperbolic | H − F |
| --- | ---: | ---: | ---: | ---: |
| Overall top-1 | **18.78 ± 0.37%** | 17.60 ± 0.30% | 17.65 ± 0.27% | +0.04 pp |
| Many-class accuracy | **51.54 ± 0.89%** | 48.70 ± 0.93% | 48.78 ± 0.79% | +0.08 pp |
| Medium-class accuracy | **4.79 ± 0.21%** | 4.11 ± 0.60% | 4.16 ± 0.61% | +0.05 pp |
| Few-class accuracy | 0% | 0% | 0% | 0 pp |
| Coarse level-1 accuracy | **34.01 ± 0.14%** | 32.68 ± 0.21% | 32.76 ± 0.27% | +0.07 pp |
| Hierarchical F1 | **26.39 ± 0.12%** | 25.14 ± 0.21% | 25.20 ± 0.22% | +0.06 pp |
| Mean tree distance | **2.9443 ± 0.0049** | 2.9943 ± 0.0082 | 2.9920 ± 0.0088 | −0.0023 |
| Hit@10 | 62.87 ± 0.48% | 63.53 ± 0.36% | **63.58 ± 0.27%** | +0.05 pp |
| Parent precision@10 | 41.51 ± 0.40% | **42.30 ± 0.38%** | 42.27 ± 0.38% | −0.03 pp |
| Test clipping fraction | 0% | 23.93 ± 3.44% | 26.21 ± 3.47% | — |

All models fail completely on the rarest 15 classes under this budget. Hyperbolic is marginally above flat, but both are below cosine in top-1, coarse accuracy, hierarchy F1, and tree distance. This is not evidence that scratch hyperbolic learning solves long-tail recognition.

## 8. Training behavior and cost

- Every planned run completed: 3 conditions × 3 heads × 3 seeds = 27.
- No non-finite losses, non-finite gradients, or numerical divergence occurred.
- Balanced epochs took approximately 15–19 seconds on the L40S under the deterministic data pipeline; sparse conditions took approximately 2–7 seconds depending on class counts and worker startup.
- Hyperbolic epochs are slower than cosine/flat because of Poincaré distance calculations, but the learned inverse-temperature values are almost identical across heads.
- Clipping is moderate rather than saturated: 7–9% on balanced data, 34% in the 42-shot condition, and 24–26% under the long-tail condition.
- The increased clipping in sparse conditions is a useful optimization diagnostic: the randomly initialized encoder produces larger or less stable tangent norms when supervision is limited.

## 9. Interpretation

### What this supports

- A small end-to-end distance-prototype head can substantially outperform cosine on balanced training from scratch.
- Hyperbolic and flat-distance heads learn almost the same balanced representation under the selected low curvature.
- The frozen-backbone low-shot and long-tail gains are not guaranteed when the encoder is learned from scratch.
- Negative results in sparse conditions are important evidence about optimization and data requirements.

### What this does not support

- It does not show that hyperbolic geometry is generally better than Euclidean geometry.
- It does not show that a fully hyperbolic CNN is superior; this is a Euclidean encoder with a geometric head.
- It does not justify replacing the frozen-feature case study, because the scientific questions differ.
- Three seeds and one fixed split do not establish statistical significance.

## 10. Recommended paper wording

> We additionally trained a compact Conv-4 encoder from random initialization so that the geometry-specific objective could shape the visual representation. On balanced NWPU-RESISC45 training, clipped distance heads improved top-1 from 44.80% for cosine to 52.22% for flat distance and 52.34% for hyperbolic distance. The 0.12-point hyperbolic-over-flat difference indicates that the main gain was the distance-head formulation rather than curvature. Under 42-shot and 50:1 long-tail training, cosine was instead best (28.11% and 18.78%), while hyperbolic remained essentially tied with flat. Thus, end-to-end scratch training did not reproduce the frozen-feature hyperbolic advantage in sparse regimes.

## 11. Artifact map

| Artifact | Location |
| --- | --- |
| Protocol | `SCRATCH_EXPERIMENT_PLAN.md` |
| Runner | `src/scratch.py` |
| Unit tests | `tests/test_core.py` |
| Balanced CSVs | `results/scratch/balanced/` |
| 42-shot CSVs | `results/scratch/lowshot42/` |
| Long-tail CSVs | `results/scratch/longtail50/` |
| Learning curves | `results/scratch/learning_curves.csv` |
| PDF figures | `figures/scratch/` |
| Results-only notebook | `notebooks/03_trainable_backbone_scratch.ipynb` |

All means and standard deviations are computed from the saved per-seed CSVs. The hierarchy-aware values remain provisional until the taxonomy JSON is human-verified.
