# Extended experiments: where hyperbolic heads help, where they do not, and why

**Status:** computationally complete on 2026-09-19.

**Scope:** NWPU-RESISC45, one frozen ImageNet-pretrained ViT-B/16 feature cache, one fixed train/validation/test split, and three optimization seeds.

**Important taxonomy warning:** hierarchy-aware numbers are provisional until a human author verifies every mapping in `configs/nwpu_taxonomy.json` against the cited source.

## Executive finding

The experiments do produce positive results, but the strongest defensible conclusion is more specific than “hyperbolic is better.”

1. The original matched hyperbolic head gives a small full-data top-1 gain over cosine: **77.37 ± 0.12% versus 77.02 ± 0.09%**.
2. The fixed hyperbolic head is substantially better than cosine in the 21–105 image-per-class low-shot regimes. The largest difference is **+4.42 percentage points at 42 images per class**.
3. A curvature/radius sweep raises performance to about **88.2%**, but a proper clipped flat-distance control reaches **88.25 ± 0.10%**, slightly exceeding hyperbolic **88.22 ± 0.15%**. Therefore, most of that large gain comes from the distance head, radius, and effective score scale—not negative curvature itself.
4. Under long-tailed training, hyperbolic retains a small, consistent advantage over the validation-selected flat control: **+0.54 points** at imbalance ratio 10 and **+0.69 points** at ratio 50. The gain is concentrated in medium/few classes.
5. On a controlled balanced tree, Poincaré embeddings clearly represent the tree metric better: held-out stress is **0.0301 ± 0.0003** versus **0.0617 ± 0.0002**, with higher distance-rank correlation and sibling retrieval.
6. The joint coarse+leaf loss is a negative result. It harms both heads, although it harms cosine more. It should not be recommended in its present form.

The paper should therefore say that hyperbolic geometry is most compelling when the target structure is explicitly tree-like or the label distribution is strongly imbalanced. On balanced scene classification, a well-controlled flat-distance head explains nearly all of the apparent gain.

## 1. What was held fixed

The experiments preserve the tutorial’s hybrid-design thesis:

- The backbone is `vit_base_patch16_224.augreg_in1k` from `timm`, pretrained on ImageNet and frozen.
- Images are resized to 224×224 with no augmentation.
- Features are extracted once and reused from `cache/nwpu/features.npy`; no extension stage reads or re-encodes images.
- The immutable feature matrix contains 31,500 rows and 768 columns.
- The fixed stratified split contains 18,900 training, 6,300 validation, and 6,300 test images—420/140/140 per class.
- Projection width is 128 for all extension image experiments.
- Optimizer, learning rate, batch size, weight decay, epoch budget, and seeds are shared: AdamW, learning rate 0.001, batch size 512, weight decay 0, 30 epochs, seeds 0/1/2.
- Final-epoch validation top-1 is used for selection. The test split is evaluated only after selection.
- Test images are retrieval queries. The corresponding training subset is the gallery, so query and gallery rows are disjoint.
- Every completed and failed run is retained. In this execution, **all 138 image-head training runs completed and none diverged**. Six synthetic fits also completed.

The extension protocol was fixed in `EXTENDED_EXPERIMENT_PLAN.md` before the extension test results were inspected.

## 2. Heads and controls

### Cosine Euclidean head

The Euclidean baseline applies a learned affine projection, L2-normalizes the embedding and prototypes, and uses cosine similarity followed by cross-entropy.

### Hyperbolic head

The hyperbolic head applies the same-size affine projection, clips tangent vectors to radius \(r\), maps them from the origin into a Poincaré ball with curvature \(-c\), and uses negative geodesic distance to learned prototypes followed by cross-entropy.

### Flat-distance control

The ablation adds the correct small-curvature attribution control:

\[
z = \operatorname{clip}(Wx+b,r), \qquad
s(z,p) = -2\lVert z-p\rVert_2.
\]

The factor 2 matches the origin convention approached by the Poincaré metric as \(c\to0\). This control has the same projection, prototype parameterization, clipping radii, optimizer, schedule, epochs, and seeds as the hyperbolic head. It differs only by omitting the exponential map and using the limiting flat distance.

This control changes the interpretation of the case study. Cosine is a useful conventional baseline, but it is not the exact \(c\to0\) limit of the clipped distance head.

## 3. Published hierarchy and metric definitions

The hierarchy comes from Table 1 of Li et al., “Exploiting Hierarchical Label Information in an Attention-Embedding, Multi-Task, Multi-Grained Network for Scene Classification of Remote Sensing Imagery,” *Applied Sciences* 12(17):8705 (2022), DOI [10.3390/app12178705](https://doi.org/10.3390/app12178705).

It contains a root, 11 coarse groups, and 45 leaf classes. It is a later author-defined organization of NWPU-RESISC45, not an original or universal NWPU taxonomy. The source label `Iceberg` is mapped provisionally to the dataset directory `snowberg`. A human author must verify this normalization and all 45 entries before submission.

For a root-excluded path `[coarse, leaf]`:

- hierarchical precision/recall/F1 compare the node sets in the predicted and true paths;
- tree distance is the symmetric-difference size, hence 0 for a correct leaf, 2 for a wrong leaf in the same coarse group, and 4 across coarse groups;
- level-1 accuracy is coarse-group accuracy;
- level-2 accuracy equals leaf top-1;
- exact-class retrieval relevance means gallery label = query label;
- Recall@k is retrieved relevant items divided by all relevant gallery items;
- Hit@k is the fraction of queries with at least one exact-class result;
- parent precision@k is the fraction of the top-k results in the query’s coarse group; and
- mean tree distance@k averages query-to-result tree distance over the top k.

Because every leaf has the same depth, prototype-radius versus leaf-depth Spearman correlation is mathematically undefined. It must not be presented as a diagnostic result for this two-layer labeling.

## 4. Priority 1 — hierarchy-aware classification and retrieval

### 4.1 Leaf-only heads, rescored without retraining

| Metric | Cosine Euclidean | Hyperbolic c=0.1, r=1 | Direction |
| --- | ---: | ---: | --- |
| Leaf top-1 | 77.02 ± 0.09% | 77.37 ± 0.12% | Hyperbolic +0.34 pp |
| Coarse level-1 accuracy | 86.99 ± 0.16% | 86.82 ± 0.07% | Cosine +0.17 pp |
| Hierarchical F1 | 82.01 ± 0.12% | 82.09 ± 0.09% | Hyperbolic +0.08 pp |
| Mean tree distance | 0.7197 ± 0.0049 | 0.7163 ± 0.0035 | Hyperbolic lower |
| Recall@10 | 1.7326 ± 0.0004% | 1.7717 ± 0.0022% | Hyperbolic +0.039 pp |
| Hit@10 | 94.2169 ± 0.0399% | 94.1587 ± 0.0794% | Cosine +0.058 pp |
| Parent precision@10 | 84.46 ± 0.04% | 85.17 ± 0.04% | Hyperbolic +0.70 pp |
| Mean tree distance@10 | 0.8553 ± 0.0011 | 0.8085 ± 0.0026 | Hyperbolic lower |

This is a mixed result. Hyperbolic improves leaf accuracy and neighborhood structure, but does not improve coarse accuracy or Hit@10.

### 4.2 Joint leaf + 0.5×coarse cross-entropy

The joint heads share one projection and have separate trainable coarse and leaf prototype banks.

| Metric | Cosine | Hyperbolic c=0.1, r=1 |
| --- | ---: | ---: |
| Leaf top-1 | 62.13 ± 0.10% | 71.92 ± 0.08% |
| Coarse accuracy inferred from leaf prediction | 84.94 ± 0.06% | 86.58 ± 0.10% |
| Direct coarse-head accuracy | **82.93 ± 0.06%** | 81.58 ± 0.14% |
| Hierarchical F1 | 73.53 ± 0.08% | 79.25 ± 0.08% |
| Mean tree distance | 1.0586 ± 0.0032 | 0.8299 ± 0.0031 |
| Recall@10 | 1.4041 ± 0.0033% | 1.6539 ± 0.0034% |
| Hit@10 | 91.41 ± 0.06% | 93.28 ± 0.15% |
| Parent precision@10 | 83.04 ± 0.03% | 84.73 ± 0.03% |
| Seconds/epoch | 0.419 ± 0.003 | 1.054 ± 0.050 |

The joint loss is a negative result. Relative to leaf-only training, cosine loses 14.89 top-1 points and hyperbolic loses 5.44 points. The result may reflect gradient competition, an uncalibrated fixed loss weight, or incompatibility between one projected embedding and two prototype banks. Because the protocol fixed the weight at 0.5, no post-hoc tuning was performed.

Hyperbolic’s 9.79-point advantage over cosine under this failed objective shows robustness to that particular loss, not proof that the joint loss is good. The direct coarse head is actually 1.35 points better for cosine.

## 5. Priority 2 — nested low-shot experiment

Nested balanced training subsets use a fixed sampling seed (2026) and 4, 21, 42, or 105 examples per class. Optimization still uses seeds 0/1/2. These runs compare cosine with the preregistered hyperbolic setting \(c=0.1,r=1\); they do not include the later-selected flat control.

| Images/class | Head | Top-1 | Coarse acc. | Hier. F1 | Tree dist. | Hit@10 | Parent P@10 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | Cosine | 47.47 ± 0.49% | 63.19 ± 0.74% | 55.33 ± 0.59% | 1.7868 ± 0.0236 | 80.09 ± 0.33% | 44.48 ± 0.42% |
| 4 | Hyperbolic | 47.59 ± 0.09% | 63.20 ± 0.48% | 55.39 ± 0.26% | 1.7842 ± 0.0104 | 80.11 ± 0.22% | 44.58 ± 0.45% |
| 21 | Cosine | 66.62 ± 0.38% | 78.23 ± 0.53% | 72.43 ± 0.42% | 1.1030 ± 0.0169 | 89.51 ± 0.19% | 68.57 ± 0.31% |
| 21 | Hyperbolic | 68.23 ± 0.53% | 79.22 ± 0.47% | 73.72 ± 0.41% | 1.0511 ± 0.0165 | 89.83 ± 0.15% | 70.71 ± 0.44% |
| 42 | Cosine | 69.98 ± 0.30% | 80.96 ± 0.35% | 75.47 ± 0.32% | 0.9811 ± 0.0128 | 90.81 ± 0.21% | 75.20 ± 0.24% |
| 42 | Hyperbolic | **74.41 ± 0.24%** | **83.85 ± 0.28%** | **79.13 ± 0.24%** | **0.8349 ± 0.0095** | **91.78 ± 0.06%** | **78.79 ± 0.20%** |
| 105 | Cosine | 73.31 ± 0.20% | 83.65 ± 0.30% | 78.48 ± 0.23% | 0.8608 ± 0.0092 | 92.68 ± 0.12% | 80.12 ± 0.14% |
| 105 | Hyperbolic | **77.00 ± 0.03%** | **86.38 ± 0.06%** | **81.69 ± 0.03%** | **0.7324 ± 0.0011** | **93.29 ± 0.11%** | **83.11 ± 0.03%** |

Paired hyperbolic-minus-cosine top-1 differences across matched seeds are:

| Images/class | Mean difference | SD of paired differences |
| ---: | ---: | ---: |
| 4 | +0.12 pp | 0.40 pp |
| 21 | +1.60 pp | 0.84 pp |
| 42 | +4.42 pp | 0.45 pp |
| 105 | +3.69 pp | 0.22 pp |

The four-shot condition is essentially null. The strongest bundle-level gain occurs at 42 shots. However, the later flat-limit ablation shows that a low-curvature distance head can closely track hyperbolic performance, so these low-shot results cannot be attributed to curvature alone without repeating this study with the selected flat control.

Recall@10 is not compared across shot levels because its denominator is the number of same-class gallery images—4, 21, 42, or 105. The raw values remain in `results/extensions/02_lowshot/summary.csv`.

## 6. Priority 3 — clipping, curvature, and flat-limit attribution

The validation sweep contains 25 hyperbolic configurations (five curvatures × five radii) and five flat-distance configurations, all with three seeds. No setting failed or diverged.

### 6.1 Mean final-epoch validation top-1 (%)

| Geometry / curvature | r=0.25 | r=0.5 | r=1 | r=2 | r=4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat c→0 control | 60.15 ± 0.12 | 69.32 ± 0.29 | 77.58 ± 0.15 | 84.88 ± 0.11 | **88.46 ± 0.21** |
| Hyperbolic c=0.01 | 60.16 ± 0.12 | 69.31 ± 0.29 | 77.58 ± 0.17 | 84.82 ± 0.16 | **88.36 ± 0.31** |
| Hyperbolic c=0.03 | 60.17 ± 0.12 | 69.31 ± 0.29 | 77.52 ± 0.17 | 84.60 ± 0.12 | 88.02 ± 0.29 |
| Hyperbolic c=0.1 | 60.17 ± 0.13 | 69.25 ± 0.27 | 77.21 ± 0.17 | 83.92 ± 0.13 | 86.60 ± 0.11 |
| Hyperbolic c=0.3 | 60.22 ± 0.13 | 69.18 ± 0.23 | 76.32 ± 0.11 | 80.45 ± 0.14 | 81.39 ± 0.16 |
| Hyperbolic c=1.0 | 60.32 ± 0.13 | 68.46 ± 0.28 | 71.69 ± 0.16 | 70.95 ± 0.18 | 70.87 ± 0.09 |

Radius dominates at low curvature. At high curvature, large radii stop helping because points approach the Poincaré boundary. The original \(c=0.1,r=1\) setting was therefore strongly radius-limited.

Clipping remains extreme: the selected flat and hyperbolic heads clip about 99.8% of train/test projections at radius 4; all smaller-radius settings clip effectively 100%. Radius is acting as a learned-direction norm constraint and a score-scale control, not as an occasional numerical safeguard.

### 6.2 Held-out test after validation-only selection

Validation selects flat \(r=4\) and hyperbolic \(c=0.01,r=4\).

| Metric | Flat distance | Hyperbolic | Difference H−F |
| --- | ---: | ---: | ---: |
| Top-1 | **88.25 ± 0.10%** | 88.22 ± 0.15% | −0.03 pp |
| Coarse accuracy | **93.45 ± 0.15%** | 93.42 ± 0.15% | −0.03 pp |
| Hierarchical F1 | **90.85 ± 0.12%** | 90.82 ± 0.15% | −0.03 pp |
| Mean tree distance | **0.3660 ± 0.0047** | 0.3672 ± 0.0059 | +0.0012 |
| Recall@10 | **2.0228 ± 0.0021%** | 2.0198 ± 0.0015% | −0.0030 pp |
| Hit@10 | **96.57 ± 0.12%** | 96.55 ± 0.14% | −0.02 pp |
| Parent precision@10 | **91.44 ± 0.09%** | 91.36 ± 0.08% | −0.09 pp |

The result is a negative attribution result for curvature: the flat control is slightly better on every listed mean. It is simultaneously a strong positive result for replacing cosine with a clipped prototype-distance head. Relative to the original cosine baseline, flat improves top-1 by about 11.23 points, but that difference combines metric, normalization/clipping, and logit-scale effects.

At the selected settings, flat training takes about 0.304 seconds/epoch and hyperbolic about 0.629 seconds/epoch, a 2.07× implementation cost.

## 7. Priority 4 — long-tailed training

Validation and test sets remain balanced. Training counts follow an exponential schedule from at most 420 images/class down to approximately 420/IR, with one fixed random class-frequency order (seed 2026). “Few,” “medium,” and “many” are the bottom, middle, and top 15 classes by training count.

### 7.1 Imbalance ratio 10

| Metric | Cosine | Flat r=4 | Hyperbolic c=.01,r=4 |
| --- | ---: | ---: | ---: |
| Overall/macro top-1 | 58.92 ± 0.26% | 75.52 ± 0.19% | **76.06 ± 0.16%** |
| Many-class accuracy | 87.02 ± 0.10% | **92.19 ± 0.22%** | 92.03 ± 0.18% |
| Medium-class accuracy | 63.24 ± 0.31% | 78.38 ± 0.50% | **78.65 ± 0.55%** |
| Few-class accuracy | 26.51 ± 0.57% | 55.98 ± 0.57% | **57.49 ± 0.70%** |
| Coarse accuracy | 73.77 ± 0.19% | 85.16 ± 0.08% | **85.44 ± 0.06%** |
| Hierarchical F1 | 66.35 ± 0.23% | 80.34 ± 0.11% | **80.75 ± 0.11%** |
| Tree distance | 1.3461 ± 0.0090 | 0.7865 ± 0.0043 | **0.7699 ± 0.0042** |
| Hit@10 | 89.14 ± 0.12% | 91.22 ± 0.09% | **91.23 ± 0.12%** |
| Parent precision@10 | 77.64 ± 0.19% | 83.63 ± 0.01% | **83.65 ± 0.02%** |

Hyperbolic minus flat top-1 is **+0.54 ± 0.03 paired percentage points**. Hyperbolic helps few and medium classes, while flat is 0.16 points better on many classes.

### 7.2 Imbalance ratio 50

| Metric | Cosine | Flat r=4 | Hyperbolic c=.01,r=4 |
| --- | ---: | ---: | ---: |
| Overall/macro top-1 | 37.43 ± 0.24% | 50.48 ± 0.03% | **51.17 ± 0.08%** |
| Many-class accuracy | 82.83 ± 0.26% | 91.37 ± 0.54% | **91.40 ± 0.43%** |
| Medium-class accuracy | 28.22 ± 0.83% | 51.62 ± 0.30% | **52.79 ± 0.34%** |
| Few-class accuracy | 1.24 ± 0.13% | 8.46 ± 0.24% | **9.33 ± 0.21%** |
| Coarse accuracy | 55.57 ± 0.22% | 67.78 ± 0.10% | **68.32 ± 0.03%** |
| Hierarchical F1 | 46.50 ± 0.04% | 59.13 ± 0.05% | **59.75 ± 0.04%** |
| Tree distance | 2.1400 ± 0.0018 | 1.6348 ± 0.0019 | **1.6102 ± 0.0017** |
| Hit@10 | 77.57 ± 0.11% | 77.95 ± 0.19% | **77.98 ± 0.09%** |
| Parent precision@10 | 66.34 ± 0.18% | 71.01 ± 0.23% | **71.09 ± 0.25%** |

Hyperbolic minus flat top-1 is **+0.69 ± 0.08 paired percentage points**. Again, the added gain is concentrated outside the many class group. This is the strongest remote-sensing evidence in the study that curvature adds value beyond the distance control, although it is still one dataset, one split, and three optimization seeds.

The distance heads dramatically exceed cosine under imbalance, but most of that difference is not curvature-specific: flat minus cosine is +16.60 points at IR=10 and +13.05 points at IR=50.

## 8. Priority 5 — controlled tree mechanism

A balanced 3-ary tree of depth 5 contains 364 nodes. Exact shortest-path distances are computed for all node pairs. Eighty percent of unordered pairs, sampled with seed 2026, train 16-dimensional embeddings for 2,000 Adam steps; 20% are held out. The flat and Poincaré models use the same dimension, initialization seeds, optimizer, step budget, and clipping radius. This is a constructed mechanism test, not remote-sensing evidence.

| Held-out metric | Flat | Poincaré c=.1 | Direction |
| --- | ---: | ---: | --- |
| Relative stress | 0.06165 ± 0.00017 | **0.03006 ± 0.00028** | Poincaré 51.2% lower |
| Spearman distance correlation | 0.96239 ± 0.00042 | **0.97693 ± 0.00001** | Poincaré higher |
| Leaf parent precision@1 | 96.02 ± 1.04% | **99.18 ± 0.41%** | Poincaré +3.16 pp |
| Fit time/run | **12.37 ± 0.30 s** | 27.17 ± 0.86 s | Poincaré 2.20× slower |

The initially implemented auxiliary retrieval check incorrectly included internal-node queries. Because an internal node’s nearest tree neighbor is normally its parent or child—not a sibling—that diagnostic did not match the stated parent-subtree relevance rule. The final result uses leaf queries and a leaf gallery. The preliminary values are preserved only as an audit artifact in `results/extensions/05_synthetic/by_seed_internal_node_precheck.csv` and must not be reported as results.

## 9. Cost, failures, and numerical behavior

- New image-head training runs: 138 (6 joint hierarchy + 24 low-shot + 90 ablation + 18 long-tail).
- Existing checkpoints rescored: 6.
- Synthetic fits: 6.
- Failed or divergent image runs: 0.
- Failed or divergent synthetic runs: 0.
- Sum of recorded image-head run time: 2,173.0 seconds (36.2 minutes). This excludes separate retrieval evaluation, plotting, and reporting overhead.
- Sum of recorded synthetic fit time: about 118.6 seconds.
- Hyperbolic epochs are roughly 1.9–2.5× slower than their matched flat/cosine counterparts in this implementation, depending on the stage.
- The selected radius-4 distance heads still clip about 99.8–99.9% of projected samples. This should be discussed as a dominant modeling choice, not hidden as a stability detail.
- No test-driven retuning, seed deletion, or failed-run deletion was performed.

## 10. What the paper can and cannot claim

### Supported claims

- A frozen-backbone case study can isolate head geometry cheaply and reproducibly.
- Hyperbolic heads can outperform a conventional cosine prototype head in low-shot and long-tail regimes.
- Much of the apparent gain disappears against the correct flat-distance control.
- A small curvature-specific advantage remains under the tested long-tail protocols, especially for scarce classes.
- Poincaré space represents a controlled tree metric more faithfully at equal dimension and optimization budget.
- Curvature and clipping radius interact strongly; high curvature with a large tangent radius is harmful.
- Hyperbolic computation costs roughly twice as much per epoch here.

### Unsupported claims

- Hyperbolic geometry is generally superior for remote-sensing classification or retrieval.
- The 11-group labeling is the original or standard NWPU hierarchy.
- The three-seed differences are statistically significant or generalize across dataset splits.
- The large 88% versus 77% improvement is caused by curvature. The flat control slightly wins.
- The joint coarse+leaf loss is beneficial.
- The model has learned varying semantic depth; all labeled leaves have equal depth.

## 11. Suggested manuscript wording

> Using one frozen ViT-B/16 feature cache, we compared matched cosine, clipped flat-distance, and Poincaré prototype heads. The original Poincaré configuration produced a small balanced full-data gain over cosine (77.37% versus 77.02% top-1) and larger gains in selected low-shot conditions. However, a validation-selected clipped flat-distance control matched or slightly exceeded the best hyperbolic model on balanced data (88.25% versus 88.22%), showing that most of the improvement arose from the prototype-distance formulation and score scale rather than negative curvature. Curvature provided a smaller, consistent advantage under long-tailed training (+0.54 and +0.69 percentage points over flat distance at imbalance ratios 10 and 50), particularly for scarce classes. In a separate controlled tree-embedding test, Poincaré geometry reduced held-out metric stress by approximately half. These results support hyperbolic heads as a targeted choice for explicitly hierarchical or imbalanced regimes, not as a universally better replacement for Euclidean heads.

## 12. Artifact map

| Evidence | File |
| --- | --- |
| Preregistered protocol | `EXTENDED_EXPERIMENT_PLAN.md` |
| Provisional taxonomy and source | `configs/nwpu_taxonomy.json` |
| Hierarchy per-seed and summaries | `results/extensions/01_hierarchy/` |
| Low-shot per-seed and summaries | `results/extensions/02_lowshot/` |
| Full curvature/radius/flat validation grid and selected tests | `results/extensions/03_ablation/` |
| Long-tail counts, per-class values, per-seed values, summaries | `results/extensions/04_longtail/` |
| Synthetic per-seed values, summary, and protocol | `results/extensions/05_synthetic/` |
| PDF figures | `figures/extensions/` |
| Implementation | `src/extensions.py` |
| Artifact integrity check | `src/verify_extensions.py`, `results/extensions/verification.json` |

All percentages and differences in this document were computed from the listed CSVs. Means and “±” values are the mean and sample standard deviation across seeds 0, 1, and 2; they are not confidence intervals.
