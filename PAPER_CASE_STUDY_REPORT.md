# Frozen Euclidean features with Euclidean and hyperbolic heads: detailed case-study report

## Purpose and status

This report documents the completed **baseline** experiment implemented and executed in this repository. It is intended as a factual basis for writing the tutorial paper's methods, case study, results, discussion, and reproducibility material. Section 16 provides paragraphs that can be adapted directly into the manuscript. The remaining sections provide the detailed evidence behind those paragraphs. Preregistered follow-up experiments are tracked separately in [the extension plan](EXTENDED_EXPERIMENT_PLAN.md) and [experiment ledger](docs/EXPERIMENT_STATUS.md); their results are not silently folded into this baseline snapshot.

**Completed:** one-time frozen ViT feature extraction; Euclidean and hyperbolic prototype classifiers; a 72-run full sweep with three seeds per setting; a six-run quick protocol; scene-classification evaluation; exact image-to-image retrieval; an additional equal-width comparison; clipping, radius, sampled four-point, and cost diagnostics; an executed teaching notebook; and saved CSV/PDF artifacts.

**Not completed or claimed by this baseline report:** hierarchy-aware training/evaluation, cross-modal retrieval, AID transfer, end-to-end backbone training, or a proof that hyperbolic geometry is generally superior. A later extension encodes and evaluates the author-defined grouping in Li et al. (2022), Table 1, but that mapping remains explicitly provisional pending human verification and is reported outside this document.

All numerical tables below come from saved artifacts or explicitly described arithmetic on those artifacts. Report construction does not retrain a model, rerun feature extraction, or use test results to select settings. The per-class and paired-correctness appendices are additional descriptive analyses of saved predictions, not new experiments.

## 1. Main finding and recommended paper framing

At the same projection dimension of 128, the Euclidean classifier achieved **77.02 ± 0.09%** test top-1 accuracy, and the hyperbolic classifier with fixed curvature c = 0.1 achieved **77.37 ± 0.12%**. These are means ± sample standard deviations across seeds 0, 1, and 2 on one fixed split. The difference in means was **0.3439 percentage points** in favor of the hyperbolic head.

The retrieval result was mixed. Equal-width Recall@10 increased from **1.7326 ± 0.0004%** to **1.7717 ± 0.0022%**, whereas Hit@10 changed from **94.2169 ± 0.0399%** to **94.1587 ± 0.0794%**, a mean difference of **-0.0582 percentage points**. Hyperbolic training took approximately **1.993 times** the Euclidean training time per epoch at equal width.

The defensible takeaway is a **small, task- and setting-dependent benefit from changing the head on a shared frozen representation, at additional head-computation cost**. It is not evidence of learned radial hierarchy: the selected hyperbolic heads clipped every test feature, and this baseline did not use hierarchy-aware training or evaluation. The complete sweep also contains substantially worse hyperbolic settings, and the quick protocol had lower hyperbolic classification accuracy.

Use the equal-width comparison as the main controlled result. Report the independently validation-selected comparison separately because it uses dimension 128 for Euclidean and dimension 64 for hyperbolic. Neither comparison establishes statistical significance, a state-of-the-art result, or robustness to another split or dataset.

## 2. Research question and connection to the hybrid design

The operational question was: **given the same frozen image features, what changes when the small projection/prototype head uses a different geometry and similarity?**

The implemented pipeline was:

`image → frozen Euclidean ViT-B/16 → cached feature → linear projection → geometry-specific embedding → prototype scores → cross-entropy`

For retrieval, the last part became:

`test image embedding → similarity to training image embeddings → exact top-k retrieval`

The backbone was shared, frozen, and Euclidean in both cases. Classification used one trainable prototype per scene class. Retrieval reused the trained classification projection and embedding map without an additional retrieval loss or retrieval fine-tuning. There were no captions, language embeddings, or cross-modal pairs.

The common loss family was cross-entropy; its input scores differed. Thus, write that the **head parameterization, normalization/clipping, and similarity changed**, while the backbone, training schedule, and cross-entropy objective family were held fixed. Do not claim that a different loss family was tested.

A worked decision-procedure interpretation is:

| Decision | What was done | What it establishes |
| --- | --- | --- |
| Define tasks | Scene classification and image-to-image retrieval | Two evaluations from one feature cache |
| Check hierarchy evidence | Require a human-verified, cited taxonomy | Hierarchical claims remain gated |
| Choose the intervention | Replace the small head and similarity | No need to retrain the image encoder |
| Set controls | Common data, seeds, optimizer, epochs, and equal-width comparison | A more interpretable comparison than changing the backbone |
| Sweep geometry | Dimensions, fixed curvatures, and learnable curvature | Sensitivity rather than one favorable run |
| Diagnose behavior | Clipping, radius, sampled four-point values, runtime | Performance alone does not establish hierarchical organization |
| State the conclusion | Modest mixed gains with additional cost | A qualified practical example, not a universal recommendation |

This mapping follows the requested design vocabulary. It is not a claim that the unavailable paper sections were read or checked.

## 3. Data, splits, and scope

### 3.1 Dataset actually used

The experiment used the existing read-only dataset at `/home/sadia/datasets/NWPU-RESISC45`. The saved inventory contains 31,500 valid images across 45 classes, with 700 images per class. No unreadable images were recorded. Dataset image files were not modified, moved, or copied into the repository.

The intended reason for choosing NWPU over AID was the proposed paper's hierarchy-aware case study. The baseline protocol did not yet include a sourced hierarchy, and choosing NWPU did not itself verify one. A later, separately reported extension uses the author-defined labeling of Li et al. (2022).

`/home/sadia/datasets/AID` was not used for transfer or any reported experiment. `/home/sadia/datasets/RSSDIVCS` was not used. No caption dataset was downloaded.

### 3.2 Full and quick splits

Class directories and image paths were sorted to produce a stable index. A NumPy generator with split seed 2026 permuted images within each class. The first 60% were assigned to training, the next 20% to validation, and the remaining 20% to test.

| Protocol | Classes | Images | train total | train per class | val total | val per class | test total | test per class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | 45 | 31500 | 18900 | 420 | 6300 | 140 | 6300 | 140 |
| Quick | 45 | 4500 | 2700 | 60 | 900 | 20 | 900 | 20 |

Table data: [CSV](results/paper_report/splits.csv).

The quick protocol selected 100 images per class *within* those existing split assignments: 60 training, 20 validation, and 20 test images. Its images are therefore a subset of the corresponding full splits. The quick and full evaluations are not independent datasets.

Training fitted parameters. Validation selected configurations. Test labels were used for evaluation, not configuration selection. Three training seeds changed initialization and minibatch ordering; they did **not** resample the data split.

This 60/20/20 split was defined for this tutorial. The experiment did not establish it as a published benchmark protocol, so its accuracy should not be compared directly with numbers obtained under a different split, backbone, pretraining regime, or training budget. Exact image-row overlap was checked; geographic grouping, near-duplicate scene overlap, and overlap with pretraining data were not audited.

Evidence: [saved index](cache/nwpu/index.csv), [split counts](results/teaching/full_split_counts.csv), and [configuration](configs/experiment.json).

## 4. Stage 1: one-time frozen feature extraction

The encoder was timm **`vit_base_patch16_224.augreg_in1k`**, a ViT-B/16 ImageNet-1k pretrained checkpoint. The classification layer was removed by setting `num_classes=0`. The model was set to evaluation mode and all parameters had `requires_grad=False`. Extraction used `torch.inference_mode()`.

Preprocessing was explicitly:

1. Decode the image and convert it to RGB.
2. Resize directly to 224 × 224 using bicubic interpolation with antialiasing.
3. Convert to a tensor.
4. Normalize each channel with **mean [0.5, 0.5, 0.5] and standard deviation [0.5, 0.5, 0.5]**, as recorded for this checkpoint.

There was no random crop, flipping, color augmentation, or other stochastic image transform. Although the checkpoint metadata also describes a default crop policy, this experiment used the declared direct resize. Do not replace the recorded normalization with the different mean/std often used for other ImageNet models when describing this run.

Extraction used batches of 128 and four loader workers. The resulting float32 matrix has shape **31,500 × 768**, and the `.npy` file occupies **92.285 MiB** including its file header. The index stores row ID, absolute path, class name, integer label, file size, file modification time, split, and quick-subset membership. The manifest stores the model tag, preprocessing, versions, hashes, and extraction timing.

The measured extraction loop took **69.917 seconds** on an NVIDIA L40S. This is a one-time shared preprocessing measurement, not a three-seed training mean. Its timer includes image loading and forward passes but excludes model setup/download and subsequent index/manifest finalization. It should not be presented as total installation-to-results wall time.

Downstream scripts load the cache; they do not instantiate or train the ViT. A repeat extraction invocation verified the existing cache and exited without extracting again. Extracting all images before splitting did not fit a transformation to test data: the encoder and normalization were fixed independently of this dataset.

Evidence: [manifest](cache/nwpu/manifest.json), [extraction implementation](src/features.py), and [extraction table](results/teaching/extraction.csv).

## 5. Stage 2: model definitions

Let the cached feature be f in R^768, the head dimension be d, and the class count be K = 45. Both heads begin with the same type of trainable affine projection:

$$z = Wf+b,\qquad W\in\mathbb{R}^{d\times768},\quad b\in\mathbb{R}^{d}.$$

There is one trainable parameter vector p_j in R^d per class. The linear layer uses the PyTorch default initialization. Prototype parameters are initialized as `0.02 * torch.randn(K, d)`. The same seed gives matching initial projection and prototype parameters across the two geometries at the same dimension.

### 5.1 Euclidean classifier

Both projected features and prototypes are L2 normalized:

$$u = z/\|z\|_2,\qquad v_j=p_j/\|p_j\|_2.$$

The score is cosine similarity, and the loss is cross-entropy:

$$s_j=u^\top v_j,\qquad
\mathcal{L}=-\log\frac{\exp(s_y/T)}{\sum_{j=1}^{45}\exp(s_j/T)},\qquad T=1.$$

The implementation uses `torch.nn.functional.normalize`, which also handles small norms numerically. Prototypes are trainable parameters, not fixed class means.

### 5.2 Hyperbolic classifier

The Poincaré ball has curvature −c, where c > 0, and coordinate radius 1/√c. Before mapping into the ball, tangent vectors are clipped at norm r = 1:

$$\operatorname{clip}(z;r)=z\min\left(1,\frac{r}{\|z\|_2}\right).$$

This is **feature/tangent-vector clipping**, not gradient clipping. A small denominator floor makes the zero-vector case safe.

Under geoopt's convention, the origin exponential map is

$$\exp_0^c(v)=\frac{\tanh(\sqrt c\|v\|_2)}{\sqrt c\|v\|_2}v,$$

with continuous value zero at v = 0. Image and prototype points are

$$x=\exp_0^c(\operatorname{clip}(z;1)),\qquad
q_j=\exp_0^c(\operatorname{clip}(p_j;1)).$$

Scores are negative Poincaré distances, followed by the same cross-entropy family:

$$s_j=-d_c(x,q_j),\qquad T=1.$$

The pairwise metric is implemented using the equivalent expression

$$d_c(x,y)=\frac{2}{\sqrt c}\operatorname{asinh}
\left(\frac{\sqrt c\|x-y\|_2}
{\sqrt{(1-c\|x\|_2^2)(1-c\|y\|_2^2)}}\right).$$

The exponential map and distance from the origin use geoopt. Pairwise distance uses float64 inner products for numerical stability and returns the input dtype. It avoids a query × gallery × dimension intermediate tensor. Values and gradients were tested against geoopt's distance implementation at several curvatures.

Prototype parameters live in the tangent space and are mapped into the ball during the forward pass. Thus both heads use ordinary AdamW. This is **not** direct Riemannian optimization of ball-coordinate parameters, and it does not use ideal boundary prototypes or a Busemann loss.

### 5.3 Learnable curvature

The learnable variant parameterizes curvature as

$$c=0.01+9.99\,\sigma(a),$$

where a is one trainable scalar initialized so that c = 1. The scalar is optimized with the same optimizer and learning rate as the other head parameters. There is no separate curvature-learning-rate search.

### 5.4 Capacity and limits of the control

For fixed curvature, both heads have d(768 + 1 + 45) trainable parameters. Learnable curvature adds one scalar:

| Dimension | Fixed-c/Euclidean trainable parameters | Learnable-c trainable parameters |
| --- | --- | --- |
| 16 | 13024 | 13025 |
| 32 | 26048 | 26049 |
| 64 | 52096 | 52097 |
| 128 | 104192 | 104193 |

Table data: [CSV](results/paper_report/parameter_counts.csv).

The equal-width selected models each have 104,192 trainable parameters. The independently selected hyperbolic head at dimension 64 has 52,096. The latter is therefore a different-capacity comparison and is reported separately.

The intervention changes the geometry-related **bundle**: normalization versus clipping and exponential mapping, prototype mapping, metric, and effective score range. Although both temperatures are 1, cosine and negative distance have different score scales. There was no separate temperature or logit-scale ablation.

In particular, the cosine classifier is **not the exact c→0 limit** of this hyperbolic distance classifier. Under the implemented origin convention, distances between exponential-mapped tangent vectors approach twice their Euclidean distance, not cosine similarity. Do not describe these results as an exact flat-curvature-limit experiment. A separate Euclidean distance head would be needed for that claim.

Evidence: [geometry implementation](src/geometry.py) and [correctness tests](tests/test_core.py).

## 6. Training protocol, sweep, and selection

### 6.1 Shared optimization settings

| Item | Full protocol | Quick protocol |
| --- | --- | --- |
| Optimization seeds | 0, 1, 2 | 0, 1, 2 |
| Optimizer | AdamW | AdamW |
| Initial learning rate | 0.001 | 0.001 |
| Weight decay | 0 | 0 |
| Adam betas / epsilon | (0.9, 0.999) / 1e−8 | Same |
| Batch size | 512, retaining the final partial batch | Same |
| Epochs | 30 | 10 |
| Schedule | CosineAnnealingLR, T_max = 30, default minimum 0 | T_max = 10 |
| Scheduler step | Once after each epoch | Same |
| Checkpoint | Final epoch | Final epoch |
| Image augmentation / backbone updates | None / none | None / none |
| Score temperature | 1 | 1 |
| Tangent clipping threshold | 1 for hyperbolic features and prototypes | Same |

Each run resets Python, NumPy, and PyTorch seeds, including CUDA seeds. Minibatch order uses a dedicated seeded CPU generator, keeping permutations independent of the geometry implementation. Deterministic PyTorch algorithms are requested, cuDNN benchmarking and TF32 are disabled, and CPU computation is configured for four threads. These settings and the checks described later do not establish bitwise reproducibility across different hardware/software environments.

No early stopping, test-driven checkpoint selection, class weighting, or post-hoc retry with modified hyperparameters was used. Nonfinite losses or gradients cause a failed status with an error record. All reported full and final quick runs completed.

### 6.2 Grid size

The full grid used d in {16, 32, 64, 128}. At each dimension there was one Euclidean setting, four fixed hyperbolic curvatures c in {0.1, 0.3, 1, 3}, and one learnable-curvature setting initialized at 1. Each setting had three seeds:

$$4\times(1+4+1)\times3=72\text{ full training runs}.$$

This consists of 12 Euclidean and 60 hyperbolic runs. The Euclidean model was not redundantly repeated for every hyperbolic curvature. Its stored `curvature=1.0` field is a bookkeeping buffer and has no effect on Euclidean scores.

The quick protocol used d = 32, fixed c = 1 for hyperbolic, and three seeds per geometry: six runs. There are therefore 78 training runs in the final quick/full result sets. An earlier quick development run using geoopt's direct broadcast distance was archived under `runs/quick_initial_geoopt/` and excluded from these totals; the final equivalent implementation reproduced its classification and retrieval metrics.

### 6.3 Validation selection

Independent selection used mean **final-epoch validation top-1 across all three seeds**. A configuration with a failed seed was ineligible. Ties favor smaller dimension, then fixed rather than learned curvature, then smaller curvature. The selected final-epoch models were then evaluated on test images.

The equal-width comparison fixes dimension using the Euclidean validation winner and selects the hyperbolic curvature/learnability only among settings at that dimension. This rule was added before full test evaluation to address the width mismatch; it uses no test outcomes and requires no extra training.

| Selection | Geometry | Dimension | c | Validation top-1 (%), mean ± SD |
| --- | --- | --- | --- | --- |
| Independent | euclidean | 128 | — | 76.7989 ± 0.0642 |
| Independent | hyperbolic | 64 | 0.1 | 77.5450 ± 0.3180 |
| Equal width | euclidean | 128 | — | 76.7989 ± 0.0642 |
| Equal width | hyperbolic | 128 | 0.1 | 77.2063 ± 0.1657 |

Table data: [CSV](results/paper_report/selected_settings.csv).

The Euclidean model is the same checkpoint set in both test comparisons. Repeated evaluation of it is not an additional independent replication. Across the two full comparisons, nine unique trained checkpoints are evaluated: three Euclidean dimension-128, three hyperbolic dimension-64, and three hyperbolic dimension-128 checkpoints.

There are more hyperbolic candidates than Euclidean candidates. Equal width corrects the capacity mismatch; it does not equalize search budgets or isolate score-scale effects.

Evidence: [training implementation](src/experiment.py), [matched-width selection](src/matched.py), [full selection](results/full/selected.csv), and [matched selection](results/full/matched/selected.csv).

## 7. Metric definitions and statistical convention

### 7.1 Classification

Top-1 accuracy is the fraction of test images whose highest-scoring prototype has the true class label. The head is trained using flat class labels. There is no ancestor supervision, tree loss, internal-node prototype training, or hierarchy regularizer in this implementation.

### 7.2 Image-to-image retrieval

There are 6,300 full test queries and 18,900 full training gallery images. Query and gallery row IDs are disjoint. Each full query has 420 relevant gallery images because relevance means **the same exact class label**. The selected classification head embeds both sets. Euclidean scores are cosine similarities; hyperbolic scores are negative distances.

Search is exact, with query chunks of 128 and gallery chunks of 1,024. Running top-k candidates avoid storing the full query–gallery matrix. Stable sorting resolves exact score ties in gallery order. There is no approximate-nearest-neighbor index and no retrieval-specific training.

For query q, let R(q) be its relevant gallery set and Top_k(q) its first k retrieved images. Metrics are averaged over all queries:

$$\operatorname{Recall@k}=\frac{1}{|Q|}\sum_{q\in Q}
\frac{|\operatorname{Top}_k(q)\cap R(q)|}{|R(q)|},$$

$$\operatorname{Hit@k}=\frac{1}{|Q|}\sum_{q\in Q}
\mathbf{1}\big[|\operatorname{Top}_k(q)\cap R(q)|>0\big].$$

These are different metrics. Some literature uses the name Recall@k for the latter, so the manuscript must state the formula rather than rely on the name alone. Classification accuracy and retrieval Hit@1 also differ: one compares to class prototypes and the other to training images.

Recall@k cannot reach 100% for these k values because there are more relevant gallery images than retrieved positions:

| k | Relevant gallery images/query | Full Recall@k ceiling (%) | Quick Recall@k ceiling (%) |
| --- | --- | --- | --- |
| 1 | 420 | 0.238095 | 1.666667 |
| 5 | 420 | 1.190476 | 8.333333 |
| 10 | 420 | 2.380952 | 16.666667 |

Table data: [CSV](results/paper_report/recall_ceilings.csv).

Thus a Recall@10 near 1.7% is not a 1.7% probability of successful retrieval. In the equal-width comparison, it corresponds to **7.2770 ± 0.0016** relevant images in the top 10 for Euclidean and **7.4410 ± 0.0094** for hyperbolic, expressed as mean ± SD across seed-level averages. Hit@10 measures the separate event of finding at least one relevant image.

### 7.3 Means, standard deviations, and units

All headline model results use three seeds. Standard deviations are sample standard deviations with denominator n−1. Accuracy, recall, and hit rates in this report are percentages; differences between those percentages are **percentage points (pp)**. Saved original CSVs generally contain fractions in [0,1].

For equal-width comparisons, the difference column pairs runs by seed and reports the mean and sample SD of those three differences. It is a descriptive calculation, not a significance test. No p-values, confidence intervals, bootstrap claims, or independent-split error bars were computed. Per-seed appendices are audit detail, not substitutes for aggregate results.

Evidence: [metrics implementation](src/metrics.py) and the test/neighbor CSVs linked below.

## 8. Primary test results: equal-width comparison

Both heads use d = 128; hyperbolic curvature is fixed at c = 0.1. Higher is better for every performance metric in this table.

| Metric (%) | Euclidean mean ± SD | Hyperbolic mean ± SD | Paired Δ (H−E), pp, mean ± SD | Direction of mean |
| --- | --- | --- | --- | --- |
| top1 | 77.0212 ± 0.0874 | 77.3651 ± 0.1240 | 0.3439 ± 0.1233 | higher |
| recall@1 | 0.1787 ± 0.0005 | 0.1829 ± 0.0002 | 0.0042 ± 0.0004 | higher |
| recall@5 | 0.8767 ± 0.0011 | 0.8947 ± 0.0008 | 0.0180 ± 0.0019 | higher |
| recall@10 | 1.7326 ± 0.0004 | 1.7717 ± 0.0022 | 0.0390 ± 0.0024 | higher |
| hit@1 | 75.0741 ± 0.2041 | 76.8307 ± 0.0783 | 1.7566 ± 0.1590 | higher |
| hit@5 | 91.0106 ± 0.2155 | 91.1058 ± 0.1126 | 0.0952 ± 0.3127 | higher |
| hit@10 | 94.2169 ± 0.0399 | 94.1587 ± 0.0794 | -0.0582 ± 0.0642 | lower |

Table data: [CSV](results/paper_report/matched_metrics.csv).

The mean classification improvement is small. Recall improves at all three k values, and Hit@1 improves; Hit@10 is slightly lower for hyperbolic. These differences can coexist: retrieving more relevant neighbors for many queries does not guarantee that more queries have at least one relevant neighbor.

The saved predictions provide an additional check on the classification difference. The columns below count correctness outcomes for the same 6,300 test images:

| seed | both_correct | euclidean_only_correct | hyperbolic_only_correct | both_wrong | net_additional_correct |
| --- | --- | --- | --- | --- | --- |
| 0 | 4742 | 113 | 141 | 1304 | 28 |
| 1 | 4736 | 120 | 133 | 1311 | 13 |
| 2 | 4725 | 121 | 145 | 1309 | 24 |

Table data: [CSV](results/paper_report/paired_correctness.csv).

The average net change is **21.667 ± 7.767 additional correctly classified test images** across seed pairs. This is another representation of the top-1 difference, not independent evidence or a test of statistical significance.

Source: [matched per-seed metrics](results/full/matched/test_by_seed.csv), [matched summary](results/full/matched/test_summary.csv), and [matched protocol](results/full/matched/protocol.json). Suggested main-paper figure: [equal-width metrics](figures/full/matched_width_test_metrics.pdf).

## 9. Secondary test results: independently selected heads

Here Euclidean uses d = 128, and hyperbolic uses d = 64 with c = 0.1. This comparison asks what each geometry achieved after its own validation search, not what changed at exactly equal head width.

| Metric (%) | Euclidean mean ± SD | Hyperbolic mean ± SD | Paired Δ (H−E), pp, mean ± SD | Direction of mean |
| --- | --- | --- | --- | --- |
| top1 | 77.0212 ± 0.0874 | 77.4444 ± 0.1531 | 0.4233 ± 0.1542 | higher |
| recall@1 | 0.1787 ± 0.0005 | 0.1836 ± 0.0011 | 0.0048 ± 0.0016 | higher |
| recall@5 | 0.8767 ± 0.0011 | 0.8977 ± 0.0029 | 0.0210 ± 0.0035 | higher |
| recall@10 | 1.7326 ± 0.0004 | 1.7759 ± 0.0035 | 0.0433 ± 0.0034 | higher |
| hit@1 | 75.0741 ± 0.2041 | 77.1005 ± 0.4789 | 2.0265 ± 0.6828 | higher |
| hit@5 | 91.0106 ± 0.2155 | 91.4656 ± 0.0510 | 0.4550 ± 0.2662 | higher |
| hit@10 | 94.2169 ± 0.0399 | 94.4392 ± 0.0642 | 0.2222 ± 0.0840 | higher |

Table data: [CSV](results/paper_report/independent_metrics.csv).

The mean top-1 difference is **0.4233 pp** in favor of the independently selected hyperbolic head. Its mean retrieval metrics are also higher in this comparison. However, the widths and candidate search spaces differ. Keep this result separate from the primary equal-width claim.

Source: [independent per-seed metrics](results/full/test_by_seed.csv) and [summary](results/full/test_summary.csv). Figure: [independently selected metrics, with dimensions labeled](figures/full/test_metrics.pdf).

## 10. Full validation sweep and learning behavior

### 10.1 All 24 configurations

These are **validation**, not test, results. Every row aggregates three full training runs; no failed rows were omitted.

| Geometry | Dimension | Curvature | Validation top-1 (%), mean ± SD | Successful seeds | Failed seeds |
| --- | --- | --- | --- | --- | --- |
| euclidean | 16 | — | 76.0106 ± 0.4789 | 3 | 0 |
| euclidean | 32 | — | 76.5079 ± 0.0317 | 3 | 0 |
| euclidean | 64 | — | 76.6878 ± 0.1741 | 3 | 0 |
| euclidean | 128 | — | 76.7989 ± 0.0642 | 3 | 0 |
| hyperbolic | 16 | 0.1 | 76.3545 ± 0.3628 | 3 | 0 |
| hyperbolic | 16 | 0.3 | 75.7249 ± 0.4451 | 3 | 0 |
| hyperbolic | 16 | 1 | 72.4868 ± 0.0783 | 3 | 0 |
| hyperbolic | 16 | learned (initial 1) | 73.4233 ± 0.1542 | 3 | 0 |
| hyperbolic | 16 | 3 | 64.6455 ± 0.8412 | 3 | 0 |
| hyperbolic | 32 | 0.1 | 77.2593 ± 0.4228 | 3 | 0 |
| hyperbolic | 32 | 0.3 | 76.4868 ± 0.3621 | 3 | 0 |
| hyperbolic | 32 | 1 | 72.6508 ± 0.1672 | 3 | 0 |
| hyperbolic | 32 | learned (initial 1) | 74.0423 ± 0.2667 | 3 | 0 |
| hyperbolic | 32 | 3 | 63.2963 ± 0.3424 | 3 | 0 |
| hyperbolic | 64 | 0.1 | 77.5450 ± 0.3180 | 3 | 0 |
| hyperbolic | 64 | 0.3 | 76.8307 ± 0.2996 | 3 | 0 |
| hyperbolic | 64 | 1 | 72.4392 ± 0.2629 | 3 | 0 |
| hyperbolic | 64 | learned (initial 1) | 74.4392 ± 0.3104 | 3 | 0 |
| hyperbolic | 64 | 3 | 63.3968 ± 0.3041 | 3 | 0 |
| hyperbolic | 128 | 0.1 | 77.2063 ± 0.1657 | 3 | 0 |
| hyperbolic | 128 | 0.3 | 76.3228 ± 0.1115 | 3 | 0 |
| hyperbolic | 128 | 1 | 71.6931 ± 0.1629 | 3 | 0 |
| hyperbolic | 128 | learned (initial 1) | 74.0847 ± 0.2619 | 3 | 0 |
| hyperbolic | 128 | 3 | 61.8095 ± 0.1384 | 3 | 0 |

Table data: [CSV](results/paper_report/validation_sweep.csv).

The pattern is more informative than a single best run. Fixed c = 0.1 gives the highest hyperbolic validation mean at every tested dimension. Larger curvature is not automatically better: c = 1 and c = 3 perform substantially worse under this protocol. Increasing width does not monotonically improve the hyperbolic result either. The best hyperbolic validation setting is dimension 64, whereas the best Euclidean setting is dimension 128.

These statements are restricted to the declared learning rate, clipping threshold, temperature, initialization, feature extractor, epoch budget, and grid. Because 0.1 is the smallest fixed curvature tested, do not claim that an interior curvature optimum or a benefit over arbitrarily small curvature has been established. No lower-curvature or exact Euclidean-distance ablation was run.

Source: [validation sweep](results/full/validation_sweep.csv). Figure: [dimension/curvature sensitivity](figures/full/validation_sweep.pdf).

### 10.2 Learnable curvature

| Dimension | Final c, mean ± SD | Validation top-1 (%), mean ± SD | Final training clipped (%), mean ± SD |
| --- | --- | --- | --- |
| 16 | 0.692295 ± 0.003510 | 73.4233 ± 0.1542 | 99.998236 ± 0.003055 |
| 32 | 0.658300 ± 0.003179 | 74.0423 ± 0.2667 | 100.000000 ± 0.000000 |
| 64 | 0.641831 ± 0.001124 | 74.4392 ± 0.3104 | 100.000000 ± 0.000000 |
| 128 | 0.619404 ± 0.000497 | 74.0847 ± 0.2619 | 100.000000 ± 0.000000 |

Table data: [CSV](results/paper_report/learned_curvature.csv).

Learned curvature moved below its initialization of 1, but remained well above the best fixed value of 0.1 after 30 epochs. Learnable curvature did not win validation selection. This is evidence about this bounded parameterization and shared optimizer schedule, not evidence that curvature learning is intrinsically ineffective.

### 10.3 Selected equal-width learning milestones

| Geometry | Epoch | Training CE, mean ± SD | Validation top-1 (%), mean ± SD | Training clipped (%), mean ± SD |
| --- | --- | --- | --- | --- |
| euclidean | 1 | 3.3196 ± 0.0027 | 67.4868 ± 0.3896 | 0.0000 ± 0.0000 |
| euclidean | 10 | 3.0183 ± 0.0004 | 75.3598 ± 0.4131 | 0.0000 ± 0.0000 |
| euclidean | 20 | 3.0073 ± 0.0002 | 76.4286 ± 0.0966 | 0.0000 ± 0.0000 |
| euclidean | 30 | 3.0041 ± 0.0001 | 76.7989 ± 0.0642 | 0.0000 ± 0.0000 |
| hyperbolic | 1 | 3.4592 ± 0.0009 | 69.6931 ± 0.4680 | 100.0000 ± 0.0000 |
| hyperbolic | 10 | 2.2146 ± 0.0008 | 77.2063 ± 0.1514 | 100.0000 ± 0.0000 |
| hyperbolic | 20 | 2.1833 ± 0.0003 | 77.0794 ± 0.1375 | 100.0000 ± 0.0000 |
| hyperbolic | 30 | 2.1744 ± 0.0003 | 77.2063 ± 0.1657 | 100.0000 ± 0.0000 |

Table data: [CSV](results/paper_report/learning_milestones.csv).

Both methods used the fixed final epoch for selection. Cross-entropy values are shown as optimization diagnostics; their absolute values should not be read as directly comparable calibrated confidence because the score parameterizations differ. No extra epochs or temperature changes were introduced after inspecting these results.

## 11. Quick protocol: retained negative result

The quick run used 4,500 images in total, dimension 32, c = 1, and 10 epochs. It was a teaching/debugging protocol rather than the final paper comparison.

| Metric (%) | Euclidean mean ± SD | Hyperbolic mean ± SD | Paired Δ (H−E), pp, mean ± SD | Direction of mean |
| --- | --- | --- | --- | --- |
| top1 | 62.8148 ± 1.4459 | 61.9259 ± 0.5481 | -0.8889 ± 0.9876 | lower |
| recall@1 | 1.0037 ± 0.0148 | 1.0185 ± 0.0074 | 0.0148 ± 0.0074 | higher |
| recall@5 | 4.6549 ± 0.0451 | 4.7407 ± 0.0372 | 0.0858 ± 0.0242 | higher |
| recall@10 | 8.8278 ± 0.0358 | 8.9759 ± 0.0797 | 0.1481 ± 0.0455 | higher |
| hit@1 | 60.2222 ± 0.8889 | 61.1111 ± 0.4444 | 0.8889 ± 0.4444 | higher |
| hit@5 | 83.5926 ± 0.7883 | 83.5926 ± 1.7225 | 0.0000 ± 0.9623 | equal |
| hit@10 | 89.8148 ± 1.6679 | 89.8148 ± 1.5126 | 0.0000 ± 0.4444 | equal |

Table data: [CSV](results/paper_report/quick_metrics.csv).

Hyperbolic classification was worse in this quick setting; mean Recall@10 was higher and mean Hit@10 was equal. This result was retained. The full run differs in training-set size, optimizer-step budget, and selected settings, so quick-to-full changes cannot be attributed solely to more data or used as a controlled data-size ablation.

The raw Recall@k values across quick and full protocols also have different denominators: 60 relevant gallery images in quick versus 420 in full. A larger quick Recall@10 is not evidence of better full-gallery retrieval. Their test sets overlap, so they are not independent replications.

Source: [quick summary](results/quick/test_summary.csv), [quick validation settings](results/quick/validation_sweep.csv), and [quick conclusions](results/quick/conclusions.md).

## 12. Diagnostics and their interpretation

### 12.1 Clipping saturation

| Comparison | Geometry | Final training clipped (%), mean ± SD | Test clipped (%), mean ± SD |
| --- | --- | --- | --- |
| Equal width | euclidean | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Equal width | hyperbolic | 100.000000 ± 0.000000 | 100.000000 ± 0.000000 |
| Independent | euclidean | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Independent | hyperbolic | 100.000000 ± 0.000000 | 100.000000 ± 0.000000 |

Table data: [CSV](results/paper_report/clipping.csv).

The selected hyperbolic heads clipped every training feature in the final epoch and every evaluated test feature. Euclidean clipping values are zero because that operation is absent, not because Euclidean vectors were tested against the same threshold and passed.

This is a substantive limitation of a radial-hierarchy interpretation. If all tangent vectors are clipped to norm 1, their mapped points have a common coordinate norm for fixed c and geodesic distance 2 from the origin under the implemented convention:

$$\sqrt c\|x\|=\tanh(\sqrt c),\qquad d_c(0,x)=2.$$

Small residual variation in saved radii is numerical, not a spread of learned semantic depths. A fixed tangent threshold also changes the maximum dimensionless radius as curvature changes; the curvature sweep therefore changes both the metric and the permitted region of the ball.

### 12.2 Measured image and prototype radii

The following table uses the equal-width models. Each seed contributes its mean over all test images, or its mean over 45 prototypes; the table then reports the mean and SD of those seed means. These are not per-image standard deviations.

| Geometry | Mean image geodesic/Euclidean radius ± seed SD | Mean coordinate norm ± seed SD | Mean dimensionless ball radius ± seed SD | Mean prototype radius ± seed SD |
| --- | --- | --- | --- | --- |
| euclidean | 0.99999998 ± 0.00000000 | 0.99999998 ± 0.00000000 | N/A | 0.99999998 ± 0.00000000 |
| hyperbolic | 1.99999967 ± 0.00000000 | 0.96794807 ± 0.00000000 | 0.30609206 ± 0.00000000 | 1.99999967 ± 0.00000001 |

Table data: [CSV](results/paper_report/radial_diagnostics.csv).

Euclidean image and prototype radii are near 1 because they are normalized by design. Hyperbolic geodesic radius and coordinate norm are different quantities and have different units. A larger geodesic radius than the Euclidean norm does not itself mean a deeper class or a better representation.

At a common coordinate radius R, squared Euclidean separation is 2R²(1−cos θ), and the Poincaré-distance denominator is constant. Consequently, hyperbolic distance is monotonic in angular separation on that sphere. If query and gallery vectors all lie on that common-radius sphere, their hyperbolic ranking agrees with cosine ranking on those **same vectors**. The trained projections and prototype interactions can still differ. This is a mathematical interpretation of saturation, not an additional measured ablation of the saved gallery.

The stored selected-model fine-class radial summaries and plots remain available, but coarse-class grouping was not part of the baseline analysis. The existing standard radial PDFs use independently selected models; the equal-width radial values above were computed separately from `results/full/matched/radii_*.csv`.

Figures: [selected-model radial distributions](figures/full/radial_distributions.pdf) and [fine-class mean radii](figures/full/fine_class_radii.pdf).

### 12.3 Prototype radius versus taxonomy depth

The baseline Spearman statistic is unavailable because no taxonomy was loaded for that analysis; the stored status is `unavailable_taxonomy`. The later addition of a provisional mapping does not retroactively create a baseline measurement. There is a second structural issue: the model trains only leaf-class prototypes. Because all leaves in the encoded grouping have the same depth, depth has zero variance and Spearman correlation remains undefined. Parent prototypes were not invented or added to obtain a number.

Do not report this missing value as zero correlation, and do not claim a measured relationship between radius and taxonomy depth.

### 12.4 Sampled normalized four-point hyperbolicity

This diagnostic uses **frozen training features**, not learned head embeddings. Each feature is L2 normalized, and distances are ordinary Euclidean distances between those normalized features.

For each of seeds 0, 1, and 2, 10,000 quadruples are sampled uniformly from the 18,900 training images. Four distinct images are used within a quadruple; different quadruples are independent draws and may repeat images or combinations. This is 30,000 sampled quadruples, not an exhaustive enumeration.

For each quadruple (a,b,c,d), form the three four-point sums:

$$d(a,b)+d(c,d),\quad d(a,c)+d(b,d),\quad d(a,d)+d(b,c).$$

Let the sorted sums be S1 ≤ S2 ≤ S3. The reported quantity is

$$\delta=(S3-S2)/2,\qquad
\widehat\delta=\delta/\operatorname{diam}\{a,b,c,d\}.$$

The denominator is the largest of that quadruple's six distances. Zero-diameter cases are assigned zero by the implementation. This normalization is explicitly per quadruple, not the diameter of the entire dataset.

| Sampling seed | Mean δ/diameter | Within-sample SD | Median | Sampled maximum |
| --- | --- | --- | --- | --- |
| 0 | 0.02582751 | 0.02010407 | 0.02131827 | 0.13734120 |
| 1 | 0.02577801 | 0.02005162 | 0.02118155 | 0.12639531 |
| 2 | 0.02598797 | 0.02001361 | 0.02168427 | 0.12737876 |

Table data: [CSV](results/paper_report/hyperbolicity.csv).

Across the three sampling seeds, the mean normalized value was **0.02586450 ± 0.00010976**. The mean of the three sampled maxima was **0.13037176 ± 0.00605571**; the largest value observed in any sampled quadruple was **0.13734120**. The within-sample SD column describes quadruple variability, whereas the SD across seed means describes sampling variability; these must not be confused.

A small sampled value does not prove that the features encode the class taxonomy or that the dataset has a small global hyperbolicity constant. The maximum is sampled rather than exhaustive, there is no null-model comparison, and distance concentration can affect the diagnostic. It was not used to select heads or curvature.

Evidence: [protocol](results/full/hyperbolicity_protocol.json), [all sampled values and image IDs](results/full/quadruples.csv), [seed summaries](results/full/hyperbolicity_by_seed.csv), and [distribution figure](figures/full/sampled_hyperbolicity.pdf).

## 13. Computational cost and stability

### 13.1 Selected-model costs

| Comparison | Geometry | Dimension | Epoch s, mean ± SD | 30-epoch run s, mean ± SD | Retrieval s, mean ± SD | Peak allocated MiB, mean ± SD |
| --- | --- | --- | --- | --- | --- | --- |
| Equal width | euclidean | 128 | 0.3166 ± 0.0118 | 10.2579 ± 0.3962 | 0.4473 ± 0.0484 | 162.651 ± 0.000 |
| Equal width | hyperbolic | 128 | 0.6310 ± 0.0087 | 21.0892 ± 0.3922 | 1.1324 ± 0.1348 | 164.491 ± 0.000 |
| Independent | euclidean | 128 | 0.3166 ± 0.0118 | 10.2579 ± 0.3962 | 0.4142 ± 0.0848 | 162.651 ± 0.000 |
| Independent | hyperbolic | 64 | 0.6210 ± 0.0210 | 20.6915 ± 0.7068 | 1.1071 ± 0.1784 | 163.167 ± 0.000 |

Table data: [CSV](results/paper_report/costs.csv).

At equal width, the measured mean epoch times were **0.3166 ± 0.0118 s** for Euclidean and **0.6310 ± 0.0087 s** for hyperbolic, a ratio of mean times of **1.993×**. The ratio of mean retrieval-scoring times in the matched evaluation was **2.532×**. These ratios are computed from means, not reported as a mean ± SD of paired speedup ratios.

Timing definitions matter:

- **Epoch time:** synchronized training minibatches, loss/gradient checks, optimizer and scheduler updates; excludes validation and the subsequent CSV write.
- **Run time:** the recorded training/validation loop, per-epoch CSV writes, and checkpoint serialization; excludes initial feature-cache loading, head/optimizer construction before the run timer, and the final status-file write.
- **Retrieval time:** exact neighbor scoring/search after query/gallery embeddings have been computed; excludes embedding computation, metric aggregation, and most artifact writing.
- **Peak allocated GPU memory:** PyTorch's peak allocated bytes during the training run after resetting its counter. It includes live cached-feature tensors in that process. It is not total device memory, reserved memory, a pure-head memory requirement, or retrieval peak memory.

The Euclidean checkpoints are evaluated twice across the two comparison protocols, so their measured retrieval times differ although the predictions and rankings agree. The repeated timing is not another trained seed. Hyperbolic metric evaluation also uses float64 intermediate calculations, so the overhead includes this implementation's numerical safeguards.

### 13.2 Whole-experiment accounting

| Measured component | Recorded duration |
| --- | --- |
| Shared extraction loop | 69.917 s |
| 12 full Euclidean training/validation runs | 112.888 s |
| 60 full hyperbolic training/validation runs | 1305.530 s |
| All 72 full training/validation runs | 1418.418 s = 23.640 min |
| Six final quick training/validation runs | 9.559 s |
| Six independently selected full retrieval evaluations, scoring only | 4.564 s |
| Six matched-width retrieval evaluations, scoring only | 4.739 s |

The 72-run duration is the sum of recorded per-run intervals, not a single timer for installation, imports, loading, diagnostics, notebook execution, and reporting. Do not call it exact end-to-end wall time. The 12-versus-60 run totals are also not a fair per-model speed comparison because the hyperbolic grid contains more settings.

The work used NVIDIA L40S GPUs. Each training process used one GPU. Full training used GPU 0; the final quick experiment used another L40S, GPU 2, during part of that sweep. Timings include warm-up and shared-host effects, and hardware utilization was not controlled as in a dedicated benchmarking study.

### 13.3 Failures and implementation corrections

All 72 full runs and all six final quick runs completed without recorded training failures. The six independent and six matched full test evaluations also completed. Nonfinite-loss/gradient detection and failure logging exist, but observing no failures on this grid is not proof of unconditional numerical stability.

During development, a geoopt/TorchScript interaction with inference tensors failed a synthetic retrieval check. Evaluation was changed to `torch.no_grad()`. Pairwise distance was then implemented with its equivalent memory-efficient formula and tested against geoopt for values and gradients. These are implementation corrections, not hyperparameter changes made to improve test accuracy. The archived initial quick results were preserved.

Evidence: [run ledger](results/full/runs.csv), [matched costs](results/full/matched/cost_summary.csv), [epoch logs](results/full/epochs.csv), and [verification](results/full/verification.json).

## 14. Baseline hierarchy scope and later extension

The baseline results in Sections 1–13 were produced without hierarchy-aware supervision or selection. Their retrieval task uses exact leaf-class relevance. These numbers remain valid as a flat-label baseline and must not be retrospectively described as hierarchy-trained results.

The repository now contains a separate extension based on the 11-coarse/45-fine author-defined labeling in Table 1 of Li et al., *Applied Sciences* 12(17):8705 (2022), DOI 10.3390/app12178705. The complete mapping is stored in [configs/nwpu_taxonomy.json](configs/nwpu_taxonomy.json), and provisional hierarchy-aware results are stored under [results/extensions/01_hierarchy](results/extensions/01_hierarchy/). The extension includes both re-scoring of existing leaf-only checkpoints and newly trained joint leaf/coarse heads.

The mapping is marked `human_verified: false`. A human author must check every Table 1 entry and the documented source-label normalization from `Iceberg` to the NWPU directory name `snowberg` before paper submission. Until that gate is closed, extension results must be called **provisional hierarchy-aware evaluation**, and the grouping must not be called the original or universally standard NWPU taxonomy.

The implemented ancestor convention includes the leaf and excludes the universal root. Hierarchical precision, recall, and F1 are computed per image and averaged; level accuracy compares ancestors of predicted and true leaves. Retrieval parent precision uses the immediate parent of the query leaf. In this uniform-depth tree, closely related hierarchical metrics are correlated and should not be presented as independent discoveries.

This baseline report intentionally does not merge extension numbers into its primary tables. Their current completion state, descriptive observations, and claim boundaries are maintained in [docs/EXPERIMENT_STATUS.md](docs/EXPERIMENT_STATUS.md).

## 15. Limitations and claim boundaries

The report supports a narrow empirical finding about frozen ImageNet ViT features, this split, and these lightweight heads. The following qualifications should survive any shortening for the paper:

1. **One dataset, backbone, and split.** No AID transfer, alternative backbone, independent resplits, or out-of-distribution test was run.
2. **Three optimization seeds, not three datasets.** Seed SD is not a confidence interval or a significance test. Small gains should be described as observed mean differences.
3. **Taxonomy verification remains open.** A published author-defined grouping is now encoded and has provisional extension results, but a human has not yet verified every mapping. Neither those results nor the baseline radial diagnostics demonstrate recovery of a natural hierarchy.
4. **A geometry-related bundle changes.** Cosine normalization versus clipped distance scoring also changes effective logit scaling. Equal width does not isolate curvature from every modeling/numerical choice.
5. **Clipping is saturated for selected models.** Constant image radii weaken the proposed radial-hierarchy story and make angular explanations relevant.
6. **A limited, unequal search.** Hyperbolic has more settings. The smallest fixed tested curvature wins; smaller values and a true Euclidean-distance limit were not tested.
7. **A fixed optimization budget.** Thirty epochs, one learning rate, one clipping radius, and temperature 1 are tutorial defaults, not established optimal settings. No unclipped or clipping-threshold ablation was run.
8. **Retrieval is classification-derived.** The gallery uses known training classes and there is no dedicated retrieval loss, cross-modal task, unseen-class retrieval, or mean average precision evaluation.
9. **The four-point estimate is diagnostic.** It is normalized per quadruple, sampled, and lacks a null comparison; it cannot certify a latent taxonomy.
10. **Runtime is implementation- and hardware-specific.** Shared-host overhead, warm-up, timing exclusions, and float64 metric intermediates are part of the measurement.

Useful phrasing is “under this protocol,” “a small mean improvement,” “mixed retrieval behavior,” and “the tested head swap.” Avoid “hyperbolic geometry outperforms Euclidean geometry generally,” “the learned space recovers the NWPU hierarchy,” “statistically significant,” “exact c→0 control,” or “state of the art.”

## 16. Ready-to-adapt manuscript text

### 16.1 Experimental setup / methods

> We constructed a reproducible frozen-backbone case study on NWPU-RESISC45 using 31,500 images from 45 scene classes. A fixed stratified split assigned 60% of each class to training and 20% each to validation and testing (split seed 2026). An ImageNet-1k pretrained ViT-B/16 (`vit_base_patch16_224.augreg_in1k`, timm) was kept in evaluation mode with all parameters frozen. Images were converted to RGB, resized directly to 224 × 224 using bicubic interpolation, and normalized using the checkpoint's channel-wise mean and standard deviation of 0.5. The resulting 768-dimensional float32 features were extracted once and reused in all subsequent experiments.

> We compared an affine projection followed by L2-normalized cosine scoring against trainable class prototypes with an affine projection followed by tangent-norm clipping, a geoopt origin exponential map into the Poincaré ball, and negative hyperbolic-distance scoring against mapped trainable prototypes. Both used cross-entropy and AdamW with learning rate 0.001, zero weight decay, batch size 512, and a 30-epoch cosine schedule. The full sweep considered projection dimensions 16, 32, 64, and 128; fixed hyperbolic curvatures 0.1, 0.3, 1, and 3; and bounded learnable curvature initialized at 1. Each configuration was run with seeds 0, 1, and 2, giving 72 training runs. Configurations were selected using mean final-epoch validation accuracy. We additionally controlled head width by fixing it to the Euclidean validation winner and selecting the hyperbolic setting at that width.

### 16.2 Classification and retrieval results

> In the equal-width comparison at dimension 128, Euclidean and hyperbolic (c = 0.1) test top-1 accuracies were 77.02 ± 0.09% and 77.37 ± 0.12%, respectively, giving a mean improvement of 0.3439 percentage points. Results are means ± sample standard deviations across three optimization seeds on one fixed split, rather than confidence intervals over independently sampled datasets. Image-to-image retrieval used test images as queries and training images as the gallery, with exact-class relevance. Recall@10, defined as the fraction of all same-class gallery images retrieved, increased from 1.7326 ± 0.0004% to 1.7717 ± 0.0022%. However, Hit@10, the fraction of queries with at least one relevant retrieved image, changed from 94.2169 ± 0.0399% to 94.1587 ± 0.0794%. Thus, the observed retrieval benefit depended on the metric.

### 16.3 Cost and interpretation

> The one-time feature-extraction loop required 69.917 s on an NVIDIA L40S, excluding model setup and download. The 72 full training/validation runs accounted for 23.640 min of recorded run intervals. At equal width, mean training time per epoch was 0.3166 ± 0.0118 s for Euclidean and 0.6310 ± 0.0087 s for hyperbolic, corresponding to approximately 1.993× overhead for the latter. The result illustrates an inexpensive-to-explore hybrid design in which a frozen image representation is reused, but does not imply that changing geometry is computationally free or uniformly beneficial.

### 16.4 Required limitation statement

> The baseline experiments compare a cosine prototype head with a clipped hyperbolic-distance head, not an exact c→0 limit, and do not isolate geometry from all score-scale and normalization choices. The selected hyperbolic heads clipped all evaluated image embeddings, restricting their radii; therefore, the observed baseline performance differences should not be interpreted as evidence of learned radial hierarchy. This baseline section concerns flat scene classification and exact-class image-to-image retrieval. Separate hierarchy-aware extensions use the author-defined grouping of Li et al. (2022), which remains provisional pending human verification and must be reported as a distinct protocol.

These paragraphs keep the baseline and later hierarchy extension distinct. Insert and check the appropriate dataset, model, software, taxonomy, and method citations using the paper's bibliography. Pull extension measurements from their generated summary tables rather than editing baseline values by hand.

## 17. Suggested paper tables and figures

| Placement | Material | Suggested caption / use |
| --- | --- | --- |
| Main methods table | Sections 3–6 | Data splits, head definitions, common optimizer, grid, and selection rule |
| Main results table | Section 8 | Equal-width d = 128 test classification and exact-class retrieval; means ± sample SD over three optimization seeds; define Recall@k and Hit@k |
| Main figure | [Matched metrics PDF](figures/full/matched_width_test_metrics.pdf) | Same-width performance; c = 0.1 selected by validation; no hierarchy metrics |
| Sensitivity figure | [Validation sweep PDF](figures/full/validation_sweep.pdf) | Validation sensitivity to dimension and curvature; all 24 settings have three seeds |
| Cost/learning figure | [Learning and cost PDF](figures/full/learning_and_cost.pdf) | Independently selected settings; training-only epoch times and clipping fractions; dimensions may differ |
| Diagnostic figure | [Radial PDF](figures/full/radial_distributions.pdf) | Selected image radii are strongly constrained by normalization/clipping; units differ between geometries |
| Diagnostic figure | [Four-point PDF](figures/full/sampled_hyperbolicity.pdf) | Distribution of δ divided by quadruple diameter for 10,000 training-feature quadruples per sampling seed |
| Supplement | Sections 9–12 and Appendices A–C | Independent selection, negative quick result, all settings, seeds, and per-class behavior |

The same outcomes expressed as multiple correlated metrics or plots should not be counted as multiple independent pieces of evidence. In particular, balanced gallery relevance makes Recall@1 a constant multiple of Hit@1.

## 18. Reproducibility, verification, and artifact map

The tested environment used Python 3.10.20, PyTorch 2.10.0, torchvision 0.25.0, timm 1.0.25, geoopt 0.5.1, NumPy 2.2.6, pandas 2.3.3, matplotlib 3.10.8, and scikit-learn 1.7.2. Notebook dependencies are pinned separately in the same requirements file. See [direct requirements](requirements.txt) and [full environment lock](requirements-lock.txt).

The recorded full verification passed **13 synthetic correctness tests**, checked the saved artifact metrics, and confirmed **15 executed notebook code cells with no cell errors**. Coverage includes clipping, ball membership and gradients, equivalence to geoopt distances/gradients, initialization matching, hand-checkable taxonomy metrics, rejection of unverified taxonomy, Recall versus Hit, chunked retrieval and tie handling, deterministic nested splits, sampled quadruples, failed-seed selection, and equal-width selection.

The artifact audit recomputed accuracy from saved predictions and retrieval metrics from saved neighbor IDs. Six independently selected checkpoints were replayed twice on a fixed 64-image CPU batch and checked against saved predictions. Matched-width predictions/neighbors were also audited. These checks are not a rerun of every full training run on a second machine.

The source inventory fingerprint is `813b81a36349de62986624ae06590387e03d2b98d97f6cbf00b38cf5da54d8d2`; the persisted index fingerprint is `2dfa3cf6f29cb014e67d81c4d8fcd3105c92d280d5200e558e4819f5e66a7c8d`. The inventory fingerprint includes file paths, sizes, and modification times; it is not a checksum of every source image's pixel bytes. Run provenance also fingerprints configuration and relevant implementation files. The cache loader checks index alignment, feature shape/dtype/finiteness, model/split settings, and quick-subset counts; do not describe these checks as a cryptographic hash of every feature value.

From the repository root, with the environment active:

```bash
# One-time feature extraction; existing valid cache is verified and reused
python -m src.features --batch-size 128 --workers 4

# Small teaching/debugging protocol
python -m src.experiment --mode quick
python -m src.diagnostics --mode quick
python -m src.report --mode quick

# Full grid and validation-selected evaluation
python -m src.experiment --mode full
python -m src.matched --mode full
python -m src.diagnostics --mode full
python -m src.report --mode full

# Teaching notebook and artifact checks
python -m src.notebook --execute
python -m src.verify --mode full

# Rebuild this Markdown report and its derived tables without training
python -m src.paper_report
```

Completed compatible runs are reused; a provenance mismatch raises an error rather than silently combining protocols. Cache, checkpoints, and environment directories are Git-ignored. The source dataset remains external. Regenerating this report overwrites `PAPER_CASE_STUDY_REPORT.md`; edit a copy for manuscript drafting, or edit its template if maintaining the report itself.

| Artifact | Role |
| --- | --- |
| [Teaching notebook](notebooks/01_frozen_features_curved_heads.ipynb) | Executed explanations, examples, figures, and computed outcomes |
| [README](README.md) | Setup and usage |
| [Experiment configuration](configs/experiment.json) | Declared settings |
| [Provisional taxonomy mapping](configs/nwpu_taxonomy.json) | Published author-defined grouping; human verification still required |
| [Full run ledger](results/full/runs.csv) | All 72 statuses and costs |
| [Full validation grid](results/full/validation_sweep.csv) | All configuration means/SDs |
| [Matched test summary](results/full/matched/test_summary.csv) | Primary equal-width model results |
| [Independent test summary](results/full/test_summary.csv) | Secondary independently selected results |
| [Quick summary](results/quick/test_summary.csv) | Retained quick-protocol outcome |
| [Verification record](results/full/verification.json) | Executed checks and statuses |
| [Report tables](results/paper_report/) | Tables and descriptive analyses used in this document |
| [Report input hashes](results/paper_report/source_hashes.json) | Fingerprints of the input files read by this report builder |

The supplied [Hyperbolic Representation Learning tutorials](https://hyperbolic-representation-learning.readthedocs.io/en/latest/) served as conceptual/style references. The [clipped-classifier notebook](https://hyperbolic-representation-learning.readthedocs.io/en/latest/notebooks/4_Clipped_Hyperbolic_Classifiers_Are_Super_Hyperbolic_Classifiers.html) motivated the explanation of tangent clipping. This case study does not claim to reproduce those tutorials' datasets, end-to-end training results, ideal prototypes, or Busemann objective.

## Appendix A. Per-seed test metrics for every unique selected full model

All values are percentages. These seed-level values support the aggregate tables; they must not be promoted individually as the headline result. Euclidean dimension-128 checkpoints are listed once even though they occur in both comparison protocols.

| Geometry | Dimension | Seed | top1 (%) | recall@1 (%) | recall@5 (%) | recall@10 (%) | hit@1 (%) | hit@5 (%) | hit@10 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| euclidean | 128 | 0 | 77.063492 | 0.178193 | 0.876304 | 1.732653 | 74.841270 | 91.142857 | 94.222222 |
| euclidean | 128 | 1 | 77.079365 | 0.179101 | 0.877967 | 1.732993 | 75.222222 | 91.126984 | 94.174603 |
| euclidean | 128 | 2 | 76.920635 | 0.178949 | 0.875850 | 1.732237 | 75.158730 | 90.761905 | 94.253968 |
| hyperbolic | 64 | 0 | 77.619048 | 0.184883 | 0.900983 | 1.779894 | 77.650794 | 91.428571 | 94.507937 |
| hyperbolic | 64 | 1 | 77.333333 | 0.182804 | 0.895729 | 1.774187 | 76.777778 | 91.444444 | 94.428571 |
| hyperbolic | 64 | 2 | 77.380952 | 0.183031 | 0.896296 | 1.773621 | 76.873016 | 91.523810 | 94.380952 |
| hyperbolic | 128 | 0 | 77.507937 | 0.182804 | 0.895427 | 1.774112 | 76.777778 | 90.984127 | 94.238095 |
| hyperbolic | 128 | 1 | 77.285714 | 0.183144 | 0.893764 | 1.769690 | 76.920635 | 91.126984 | 94.079365 |
| hyperbolic | 128 | 2 | 77.301587 | 0.182842 | 0.894860 | 1.771202 | 76.793651 | 91.206349 | 94.158730 |

Table data: [CSV](results/paper_report/test_per_seed.csv).

## Appendix B. All 45 classes in the equal-width comparison

This is an exploratory description of the saved test predictions. Every class has 140 test images per seed. Entries report means ± sample SD across three seeds. Differences are paired by seed. These class-wise observations were not used to choose settings and have no multiple-comparison significance analysis.

Across classes, the unrounded mean hyperbolic-minus-Euclidean accuracy differences were **23 positive, 21 negative, and 1 tied**. The complete alphabetically ordered table is included to avoid presenting only favorable classes. Because class test counts are equal, the mean of class accuracies equals overall top-1 for each seed.

| Class | Test images per seed | Euclidean top-1 (%), mean ± SD | Hyperbolic top-1 (%), mean ± SD | Δ (H−E), pp, mean ± SD |
| --- | --- | --- | --- | --- |
| airplane | 140 | 84.524 ± 0.825 | 87.143 ± 0.714 | 2.619 ± 1.487 |
| airport | 140 | 75.952 ± 2.062 | 73.333 ± 1.091 | -2.619 ± 1.091 |
| baseball_diamond | 140 | 64.524 ± 0.412 | 62.381 ± 0.825 | -2.143 ± 0.714 |
| basketball_court | 140 | 52.381 ± 1.091 | 51.905 ± 0.825 | -0.476 ± 1.798 |
| beach | 140 | 86.429 ± 0.000 | 89.524 ± 1.091 | 3.095 ± 1.091 |
| bridge | 140 | 79.524 ± 0.825 | 74.286 ± 0.714 | -5.238 ± 1.091 |
| chaparral | 140 | 94.286 ± 0.714 | 95.000 ± 0.000 | 0.714 ± 0.714 |
| church | 140 | 43.333 ± 0.412 | 45.476 ± 1.091 | 2.143 ± 1.237 |
| circular_farmland | 140 | 91.905 ± 0.412 | 91.905 ± 0.412 | 0.000 ± 0.714 |
| cloud | 140 | 91.429 ± 0.000 | 90.952 ± 0.412 | -0.476 ± 0.412 |
| commercial_area | 140 | 67.381 ± 0.412 | 65.952 ± 1.487 | -1.429 ± 1.237 |
| dense_residential | 140 | 80.238 ± 1.091 | 81.429 ± 0.000 | 1.190 ± 1.091 |
| desert | 140 | 84.524 ± 0.825 | 85.714 ± 0.714 | 1.190 ± 1.091 |
| forest | 140 | 91.190 ± 0.412 | 90.714 ± 0.000 | -0.476 ± 0.412 |
| freeway | 140 | 64.524 ± 0.412 | 63.571 ± 0.714 | -0.952 ± 0.412 |
| golf_course | 140 | 86.429 ± 0.714 | 83.571 ± 0.000 | -2.857 ± 0.714 |
| ground_track_field | 140 | 65.476 ± 0.412 | 67.619 ± 1.487 | 2.143 ± 1.237 |
| harbor | 140 | 87.619 ± 1.798 | 89.762 ± 0.412 | 2.143 ± 1.429 |
| industrial_area | 140 | 68.571 ± 0.000 | 67.143 ± 0.714 | -1.429 ± 0.714 |
| intersection | 140 | 57.857 ± 0.714 | 55.238 ± 1.091 | -2.619 ± 1.091 |
| island | 140 | 86.429 ± 0.000 | 87.143 ± 0.000 | 0.714 ± 0.000 |
| lake | 140 | 72.857 ± 0.714 | 74.286 ± 0.714 | 1.429 ± 1.237 |
| meadow | 140 | 79.286 ± 0.714 | 81.429 ± 0.000 | 2.143 ± 0.714 |
| medium_residential | 140 | 70.000 ± 1.890 | 69.762 ± 0.412 | -0.238 ± 2.062 |
| mobile_home_park | 140 | 86.190 ± 0.412 | 86.667 ± 0.412 | 0.476 ± 0.412 |
| mountain | 140 | 89.524 ± 0.412 | 92.857 ± 0.714 | 3.333 ± 1.091 |
| overpass | 140 | 76.429 ± 1.237 | 79.524 ± 0.825 | 3.095 ± 0.412 |
| palace | 140 | 45.714 ± 0.000 | 44.048 ± 0.412 | -1.667 ± 0.412 |
| parking_lot | 140 | 87.381 ± 0.412 | 85.952 ± 0.412 | -1.429 ± 0.714 |
| railway | 140 | 58.095 ± 0.412 | 60.000 ± 0.714 | 1.905 ± 0.412 |
| railway_station | 140 | 67.619 ± 0.825 | 68.095 ± 2.887 | 0.476 ± 2.296 |
| rectangular_farmland | 140 | 87.143 ± 0.000 | 86.667 ± 0.412 | -0.476 ± 0.412 |
| river | 140 | 70.238 ± 0.412 | 71.667 ± 0.412 | 1.429 ± 0.000 |
| roundabout | 140 | 74.762 ± 0.412 | 74.048 ± 0.825 | -0.714 ± 1.237 |
| runway | 140 | 85.476 ± 0.412 | 86.905 ± 0.412 | 1.429 ± 0.714 |
| sea_ice | 140 | 93.571 ± 0.000 | 94.286 ± 0.000 | 0.714 ± 0.000 |
| ship | 140 | 89.286 ± 0.000 | 91.905 ± 0.825 | 2.619 ± 0.825 |
| snowberg | 140 | 94.286 ± 0.714 | 94.762 ± 1.091 | 0.476 ± 0.412 |
| sparse_residential | 140 | 82.143 ± 1.429 | 81.190 ± 1.487 | -0.952 ± 1.091 |
| stadium | 140 | 73.095 ± 0.412 | 79.524 ± 0.412 | 6.429 ± 0.714 |
| storage_tank | 140 | 85.000 ± 0.000 | 84.762 ± 0.412 | -0.238 ± 0.412 |
| tennis_court | 140 | 54.048 ± 1.487 | 52.857 ± 1.429 | -1.190 ± 2.296 |
| terrace | 140 | 84.286 ± 0.000 | 82.857 ± 0.000 | -1.429 ± 0.000 |
| thermal_power_station | 140 | 83.810 ± 0.412 | 83.333 ± 0.412 | -0.476 ± 0.412 |
| wetland | 140 | 71.190 ± 1.091 | 74.286 ± 0.714 | 3.095 ± 1.650 |

Table data: [CSV](results/paper_report/per_class_accuracy.csv).

## Appendix C. Full 72-run audit ledger

These are raw seed-level **validation** and timing records, not 72 test evaluations. Fixed-c and learned-c runs are distinguished in their IDs. Euclidean curvature is shown as “—” because its stored buffer is not used. Mean epoch time here is the average over the 30 epochs of that individual run; the main cost tables then aggregate run means across seeds.

| Run ID | Validation top-1 (%) | Final c | Final clipped (%) | Mean epoch s | Run s | Status |
| --- | --- | --- | --- | --- | --- | --- |
| euclidean_d16_c1.0_s0 | 76.3333 | — | 0.000000 | 0.3190 | 10.289 | complete |
| euclidean_d16_c1.0_s1 | 76.2381 | — | 0.000000 | 0.3083 | 10.027 | complete |
| euclidean_d16_c1.0_s2 | 75.4603 | — | 0.000000 | 0.2730 | 8.964 | complete |
| hyperbolic_d16_c0.1_s0 | 76.5873 | 0.100000 | 100.000000 | 0.6790 | 23.072 | complete |
| hyperbolic_d16_c0.1_s1 | 75.9365 | 0.100000 | 99.994709 | 0.6076 | 20.199 | complete |
| hyperbolic_d16_c0.1_s2 | 76.5397 | 0.100000 | 100.000000 | 0.6322 | 20.977 | complete |
| hyperbolic_d16_c0.3_s0 | 75.8254 | 0.300000 | 100.000000 | 0.5995 | 19.958 | complete |
| hyperbolic_d16_c0.3_s1 | 75.2381 | 0.300000 | 99.994709 | 0.5754 | 19.180 | complete |
| hyperbolic_d16_c0.3_s2 | 76.1111 | 0.300000 | 100.000000 | 0.5448 | 18.149 | complete |
| hyperbolic_d16_c1.0_s0 | 72.5397 | 1.000000 | 100.000000 | 0.5638 | 18.787 | complete |
| hyperbolic_d16_c1.0_s1 | 72.3968 | 1.000000 | 99.994709 | 0.6332 | 21.050 | complete |
| hyperbolic_d16_c1.0_s2 | 72.5238 | 1.000000 | 100.000000 | 0.6509 | 21.617 | complete |
| hyperbolic_d16_c3.0_s0 | 63.7460 | 3.000000 | 99.994709 | 0.6452 | 21.603 | complete |
| hyperbolic_d16_c3.0_s1 | 64.7778 | 3.000000 | 99.989418 | 0.5978 | 19.946 | complete |
| hyperbolic_d16_c3.0_s2 | 65.4127 | 3.000000 | 99.984127 | 0.5940 | 19.803 | complete |
| hyperbolic_d16_clearned_s0 | 73.5556 | 0.696191 | 100.000000 | 0.7376 | 24.279 | complete |
| hyperbolic_d16_clearned_s1 | 73.2540 | 0.689379 | 99.994709 | 0.7262 | 24.025 | complete |
| hyperbolic_d16_clearned_s2 | 73.4603 | 0.691314 | 100.000000 | 0.7439 | 24.539 | complete |
| euclidean_d32_c1.0_s0 | 76.4762 | — | 0.000000 | 0.3087 | 10.019 | complete |
| euclidean_d32_c1.0_s1 | 76.5079 | — | 0.000000 | 0.2694 | 8.724 | complete |
| euclidean_d32_c1.0_s2 | 76.5397 | — | 0.000000 | 0.2679 | 8.673 | complete |
| hyperbolic_d32_c0.1_s0 | 77.0476 | 0.100000 | 100.000000 | 0.6180 | 20.655 | complete |
| hyperbolic_d32_c0.1_s1 | 76.9841 | 0.100000 | 100.000000 | 0.6942 | 23.280 | complete |
| hyperbolic_d32_c0.1_s2 | 77.7460 | 0.100000 | 100.000000 | 0.7313 | 24.368 | complete |
| hyperbolic_d32_c0.3_s0 | 76.2857 | 0.300000 | 100.000000 | 0.6744 | 22.419 | complete |
| hyperbolic_d32_c0.3_s1 | 76.2698 | 0.300000 | 100.000000 | 0.6203 | 20.736 | complete |
| hyperbolic_d32_c0.3_s2 | 76.9048 | 0.300000 | 100.000000 | 0.6412 | 21.359 | complete |
| hyperbolic_d32_c1.0_s0 | 72.4762 | 1.000000 | 100.000000 | 0.6308 | 20.998 | complete |
| hyperbolic_d32_c1.0_s1 | 72.6667 | 1.000000 | 100.000000 | 0.5790 | 19.357 | complete |
| hyperbolic_d32_c1.0_s2 | 72.8095 | 1.000000 | 100.000000 | 0.6128 | 20.383 | complete |
| hyperbolic_d32_c3.0_s0 | 62.9048 | 3.000000 | 100.000000 | 0.6103 | 20.347 | complete |
| hyperbolic_d32_c3.0_s1 | 63.5397 | 3.000000 | 100.000000 | 0.6251 | 20.798 | complete |
| hyperbolic_d32_c3.0_s2 | 63.4444 | 3.000000 | 100.000000 | 0.6734 | 22.605 | complete |
| hyperbolic_d32_clearned_s0 | 73.8095 | 0.660444 | 100.000000 | 0.7439 | 24.666 | complete |
| hyperbolic_d32_clearned_s1 | 73.9841 | 0.659809 | 100.000000 | 0.7246 | 23.839 | complete |
| hyperbolic_d32_clearned_s2 | 74.3333 | 0.654647 | 100.000000 | 0.7071 | 23.366 | complete |
| euclidean_d64_c1.0_s0 | 76.8254 | — | 0.000000 | 0.2705 | 8.784 | complete |
| euclidean_d64_c1.0_s1 | 76.4921 | — | 0.000000 | 0.2678 | 8.667 | complete |
| euclidean_d64_c1.0_s2 | 76.7460 | — | 0.000000 | 0.2449 | 7.968 | complete |
| hyperbolic_d64_c0.1_s0 | 77.9048 | 0.100000 | 100.000000 | 0.6159 | 20.459 | complete |
| hyperbolic_d64_c0.1_s1 | 77.3016 | 0.100000 | 100.000000 | 0.6440 | 21.485 | complete |
| hyperbolic_d64_c0.1_s2 | 77.4286 | 0.100000 | 100.000000 | 0.6031 | 20.130 | complete |
| hyperbolic_d64_c0.3_s0 | 77.1587 | 0.300000 | 100.000000 | 0.6828 | 22.808 | complete |
| hyperbolic_d64_c0.3_s1 | 76.5714 | 0.300000 | 100.000000 | 0.7008 | 23.362 | complete |
| hyperbolic_d64_c0.3_s2 | 76.7619 | 0.300000 | 100.000000 | 0.6314 | 20.995 | complete |
| hyperbolic_d64_c1.0_s0 | 72.7143 | 1.000000 | 100.000000 | 0.6501 | 21.599 | complete |
| hyperbolic_d64_c1.0_s1 | 72.1905 | 1.000000 | 100.000000 | 0.7099 | 23.823 | complete |
| hyperbolic_d64_c1.0_s2 | 72.4127 | 1.000000 | 100.000000 | 0.7157 | 23.715 | complete |
| hyperbolic_d64_c3.0_s0 | 63.5397 | 3.000000 | 100.000000 | 0.6428 | 21.405 | complete |
| hyperbolic_d64_c3.0_s1 | 63.0476 | 3.000000 | 100.000000 | 0.6459 | 21.474 | complete |
| hyperbolic_d64_c3.0_s2 | 63.6032 | 3.000000 | 100.000000 | 0.6677 | 22.166 | complete |
| hyperbolic_d64_clearned_s0 | 74.7619 | 0.640737 | 100.000000 | 0.7589 | 25.022 | complete |
| hyperbolic_d64_clearned_s1 | 74.1429 | 0.641773 | 100.000000 | 0.7649 | 25.197 | complete |
| hyperbolic_d64_clearned_s2 | 74.4127 | 0.642983 | 100.000000 | 0.7508 | 24.849 | complete |
| euclidean_d128_c1.0_s0 | 76.8095 | — | 0.000000 | 0.3177 | 10.316 | complete |
| euclidean_d128_c1.0_s1 | 76.8571 | — | 0.000000 | 0.3278 | 10.622 | complete |
| euclidean_d128_c1.0_s2 | 76.7302 | — | 0.000000 | 0.3042 | 9.836 | complete |
| hyperbolic_d128_c0.1_s0 | 77.3175 | 0.100000 | 100.000000 | 0.6405 | 21.522 | complete |
| hyperbolic_d128_c0.1_s1 | 77.0159 | 0.100000 | 100.000000 | 0.6290 | 20.987 | complete |
| hyperbolic_d128_c0.1_s2 | 77.2857 | 0.100000 | 100.000000 | 0.6235 | 20.758 | complete |
| hyperbolic_d128_c0.3_s0 | 76.3333 | 0.300000 | 100.000000 | 0.6307 | 21.051 | complete |
| hyperbolic_d128_c0.3_s1 | 76.2063 | 0.300000 | 100.000000 | 0.6957 | 23.138 | complete |
| hyperbolic_d128_c0.3_s2 | 76.4286 | 0.300000 | 100.000000 | 0.6108 | 20.405 | complete |
| hyperbolic_d128_c1.0_s0 | 71.6508 | 1.000000 | 100.000000 | 0.6335 | 21.073 | complete |
| hyperbolic_d128_c1.0_s1 | 71.5556 | 1.000000 | 100.000000 | 0.6428 | 21.331 | complete |
| hyperbolic_d128_c1.0_s2 | 71.8730 | 1.000000 | 100.000000 | 0.6018 | 20.008 | complete |
| hyperbolic_d128_c3.0_s0 | 61.8730 | 3.000000 | 100.000000 | 0.5987 | 20.008 | complete |
| hyperbolic_d128_c3.0_s1 | 61.9048 | 3.000000 | 100.000000 | 0.6276 | 20.929 | complete |
| hyperbolic_d128_c3.0_s2 | 61.6508 | 3.000000 | 100.000000 | 0.5772 | 19.336 | complete |
| hyperbolic_d128_clearned_s0 | 73.7937 | 0.619949 | 100.000000 | 0.6940 | 23.123 | complete |
| hyperbolic_d128_clearned_s1 | 74.1587 | 0.619285 | 100.000000 | 0.7279 | 24.059 | complete |
| hyperbolic_d128_clearned_s2 | 74.3016 | 0.618977 | 100.000000 | 0.6971 | 22.954 | complete |

Table data: [CSV](results/paper_report/full_run_ledger.csv).
