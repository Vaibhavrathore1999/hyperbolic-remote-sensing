# Frozen Euclidean features with Euclidean and hyperbolic heads: detailed case-study report

## Purpose and status

This report documents the completed **baseline** experiment implemented and executed in this repository. It is intended as a factual basis for writing the tutorial paper's methods, case study, results, discussion, and reproducibility material. Section 16 provides paragraphs that can be adapted directly into the manuscript. The remaining sections provide the detailed evidence behind those paragraphs. Preregistered follow-up experiments are tracked separately in [the extension plan](EXTENDED_EXPERIMENT_PLAN.md) and [experiment ledger](docs/EXPERIMENT_STATUS.md); their results are not silently folded into this baseline snapshot.

**Completed:** one-time frozen ViT feature extraction; Euclidean and hyperbolic prototype classifiers; a 72-run full sweep with three seeds per setting; a six-run quick protocol; scene-classification evaluation; exact image-to-image retrieval; an additional equal-width comparison; clipping, radius, sampled four-point, and cost diagnostics; an executed teaching notebook; and saved CSV/PDF artifacts.

**Not completed or claimed by this baseline report:** hierarchy-aware training/evaluation, cross-modal retrieval, AID transfer, end-to-end backbone training, or a proof that hyperbolic geometry is generally superior. A later extension encodes and evaluates the author-defined grouping in Li et al. (2022), Table 1, but that mapping remains explicitly provisional pending human verification and is reported outside this document.

All numerical tables below come from saved artifacts or explicitly described arithmetic on those artifacts. Report construction does not retrain a model, rerun feature extraction, or use test results to select settings. The per-class and paired-correctness appendices are additional descriptive analyses of saved predictions, not new experiments.

## 1. Main finding and recommended paper framing

At the same projection dimension of 128, the Euclidean classifier achieved **{{E_TOP1}}%** test top-1 accuracy, and the hyperbolic classifier with fixed curvature c = 0.1 achieved **{{H_TOP1}}%**. These are means ± sample standard deviations across seeds 0, 1, and 2 on one fixed split. The difference in means was **{{PRIMARY_DELTA}} percentage points** in favor of the hyperbolic head.

The retrieval result was mixed. Equal-width Recall@10 increased from **{{E_RECALL10}}%** to **{{H_RECALL10}}%**, whereas Hit@10 changed from **{{E_HIT10}}%** to **{{H_HIT10}}%**, a mean difference of **{{HIT_DELTA}} percentage points**. Hyperbolic training took approximately **{{EPOCH_RATIO}} times** the Euclidean training time per epoch at equal width.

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

{{SPLITS}}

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

Extraction used batches of 128 and four loader workers. The resulting float32 matrix has shape **31,500 × 768**, and the `.npy` file occupies **{{FEATURE_MIB}} MiB** including its file header. The index stores row ID, absolute path, class name, integer label, file size, file modification time, split, and quick-subset membership. The manifest stores the model tag, preprocessing, versions, hashes, and extraction timing.

The measured extraction loop took **{{EXTRACTION_SECONDS}} seconds** on an NVIDIA L40S. This is a one-time shared preprocessing measurement, not a three-seed training mean. Its timer includes image loading and forward passes but excludes model setup/download and subsequent index/manifest finalization. It should not be presented as total installation-to-results wall time.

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

{{PARAMETERS}}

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

{{SELECTION}}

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

{{CEILINGS}}

Thus a Recall@10 near 1.7% is not a 1.7% probability of successful retrieval. In the equal-width comparison, it corresponds to **{{E_NEIGHBORS}}** relevant images in the top 10 for Euclidean and **{{H_NEIGHBORS}}** for hyperbolic, expressed as mean ± SD across seed-level averages. Hit@10 measures the separate event of finding at least one relevant image.

### 7.3 Means, standard deviations, and units

All headline model results use three seeds. Standard deviations are sample standard deviations with denominator n−1. Accuracy, recall, and hit rates in this report are percentages; differences between those percentages are **percentage points (pp)**. Saved original CSVs generally contain fractions in [0,1].

For equal-width comparisons, the difference column pairs runs by seed and reports the mean and sample SD of those three differences. It is a descriptive calculation, not a significance test. No p-values, confidence intervals, bootstrap claims, or independent-split error bars were computed. Per-seed appendices are audit detail, not substitutes for aggregate results.

Evidence: [metrics implementation](src/metrics.py) and the test/neighbor CSVs linked below.

## 8. Primary test results: equal-width comparison

Both heads use d = 128; hyperbolic curvature is fixed at c = 0.1. Higher is better for every performance metric in this table.

{{PRIMARY}}

The mean classification improvement is small. Recall improves at all three k values, and Hit@1 improves; Hit@10 is slightly lower for hyperbolic. These differences can coexist: retrieving more relevant neighbors for many queries does not guarantee that more queries have at least one relevant neighbor.

The saved predictions provide an additional check on the classification difference. The columns below count correctness outcomes for the same 6,300 test images:

{{DISAGREEMENTS}}

The average net change is **{{NET_CORRECT}} additional correctly classified test images** across seed pairs. This is another representation of the top-1 difference, not independent evidence or a test of statistical significance.

Source: [matched per-seed metrics](results/full/matched/test_by_seed.csv), [matched summary](results/full/matched/test_summary.csv), and [matched protocol](results/full/matched/protocol.json). Suggested main-paper figure: [equal-width metrics](figures/full/matched_width_test_metrics.pdf).

## 9. Secondary test results: independently selected heads

Here Euclidean uses d = 128, and hyperbolic uses d = 64 with c = 0.1. This comparison asks what each geometry achieved after its own validation search, not what changed at exactly equal head width.

{{INDEPENDENT}}

The mean top-1 difference is **{{INDEPENDENT_DELTA}} pp** in favor of the independently selected hyperbolic head. Its mean retrieval metrics are also higher in this comparison. However, the widths and candidate search spaces differ. Keep this result separate from the primary equal-width claim.

Source: [independent per-seed metrics](results/full/test_by_seed.csv) and [summary](results/full/test_summary.csv). Figure: [independently selected metrics, with dimensions labeled](figures/full/test_metrics.pdf).

## 10. Full validation sweep and learning behavior

### 10.1 All 24 configurations

These are **validation**, not test, results. Every row aggregates three full training runs; no failed rows were omitted.

{{SWEEP}}

The pattern is more informative than a single best run. Fixed c = 0.1 gives the highest hyperbolic validation mean at every tested dimension. Larger curvature is not automatically better: c = 1 and c = 3 perform substantially worse under this protocol. Increasing width does not monotonically improve the hyperbolic result either. The best hyperbolic validation setting is dimension 64, whereas the best Euclidean setting is dimension 128.

These statements are restricted to the declared learning rate, clipping threshold, temperature, initialization, feature extractor, epoch budget, and grid. Because 0.1 is the smallest fixed curvature tested, do not claim that an interior curvature optimum or a benefit over arbitrarily small curvature has been established. No lower-curvature or exact Euclidean-distance ablation was run.

Source: [validation sweep](results/full/validation_sweep.csv). Figure: [dimension/curvature sensitivity](figures/full/validation_sweep.pdf).

### 10.2 Learnable curvature

{{LEARNED}}

Learned curvature moved below its initialization of 1, but remained well above the best fixed value of 0.1 after 30 epochs. Learnable curvature did not win validation selection. This is evidence about this bounded parameterization and shared optimizer schedule, not evidence that curvature learning is intrinsically ineffective.

### 10.3 Selected equal-width learning milestones

{{LEARNING}}

Both methods used the fixed final epoch for selection. Cross-entropy values are shown as optimization diagnostics; their absolute values should not be read as directly comparable calibrated confidence because the score parameterizations differ. No extra epochs or temperature changes were introduced after inspecting these results.

## 11. Quick protocol: retained negative result

The quick run used 4,500 images in total, dimension 32, c = 1, and 10 epochs. It was a teaching/debugging protocol rather than the final paper comparison.

{{QUICK}}

Hyperbolic classification was worse in this quick setting; mean Recall@10 was higher and mean Hit@10 was equal. This result was retained. The full run differs in training-set size, optimizer-step budget, and selected settings, so quick-to-full changes cannot be attributed solely to more data or used as a controlled data-size ablation.

The raw Recall@k values across quick and full protocols also have different denominators: 60 relevant gallery images in quick versus 420 in full. A larger quick Recall@10 is not evidence of better full-gallery retrieval. Their test sets overlap, so they are not independent replications.

Source: [quick summary](results/quick/test_summary.csv), [quick validation settings](results/quick/validation_sweep.csv), and [quick conclusions](results/quick/conclusions.md).

## 12. Diagnostics and their interpretation

### 12.1 Clipping saturation

{{CLIPPING}}

The selected hyperbolic heads clipped every training feature in the final epoch and every evaluated test feature. Euclidean clipping values are zero because that operation is absent, not because Euclidean vectors were tested against the same threshold and passed.

This is a substantive limitation of a radial-hierarchy interpretation. If all tangent vectors are clipped to norm 1, their mapped points have a common coordinate norm for fixed c and geodesic distance 2 from the origin under the implemented convention:

$$\sqrt c\|x\|=\tanh(\sqrt c),\qquad d_c(0,x)=2.$$

Small residual variation in saved radii is numerical, not a spread of learned semantic depths. A fixed tangent threshold also changes the maximum dimensionless radius as curvature changes; the curvature sweep therefore changes both the metric and the permitted region of the ball.

### 12.2 Measured image and prototype radii

The following table uses the equal-width models. Each seed contributes its mean over all test images, or its mean over 45 prototypes; the table then reports the mean and SD of those seed means. These are not per-image standard deviations.

{{RADIAL}}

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

{{HYPERBOLICITY}}

Across the three sampling seeds, the mean normalized value was **{{DELTA_MEAN}}**. The mean of the three sampled maxima was **{{DELTA_MAX}}**; the largest value observed in any sampled quadruple was **{{DELTA_LARGEST}}**. The within-sample SD column describes quadruple variability, whereas the SD across seed means describes sampling variability; these must not be confused.

A small sampled value does not prove that the features encode the class taxonomy or that the dataset has a small global hyperbolicity constant. The maximum is sampled rather than exhaustive, there is no null-model comparison, and distance concentration can affect the diagnostic. It was not used to select heads or curvature.

Evidence: [protocol](results/full/hyperbolicity_protocol.json), [all sampled values and image IDs](results/full/quadruples.csv), [seed summaries](results/full/hyperbolicity_by_seed.csv), and [distribution figure](figures/full/sampled_hyperbolicity.pdf).

## 13. Computational cost and stability

### 13.1 Selected-model costs

{{COSTS}}

At equal width, the measured mean epoch times were **{{E_EPOCH}} s** for Euclidean and **{{H_EPOCH}} s** for hyperbolic, a ratio of mean times of **{{EPOCH_RATIO}}×**. The ratio of mean retrieval-scoring times in the matched evaluation was **{{SEARCH_RATIO}}×**. These ratios are computed from means, not reported as a mean ± SD of paired speedup ratios.

Timing definitions matter:

- **Epoch time:** synchronized training minibatches, loss/gradient checks, optimizer and scheduler updates; excludes validation and the subsequent CSV write.
- **Run time:** the recorded training/validation loop, per-epoch CSV writes, and checkpoint serialization; excludes initial feature-cache loading, head/optimizer construction before the run timer, and the final status-file write.
- **Retrieval time:** exact neighbor scoring/search after query/gallery embeddings have been computed; excludes embedding computation, metric aggregation, and most artifact writing.
- **Peak allocated GPU memory:** PyTorch's peak allocated bytes during the training run after resetting its counter. It includes live cached-feature tensors in that process. It is not total device memory, reserved memory, a pure-head memory requirement, or retrieval peak memory.

The Euclidean checkpoints are evaluated twice across the two comparison protocols, so their measured retrieval times differ although the predictions and rankings agree. The repeated timing is not another trained seed. Hyperbolic metric evaluation also uses float64 intermediate calculations, so the overhead includes this implementation's numerical safeguards.

### 13.2 Whole-experiment accounting

| Measured component | Recorded duration |
| --- | --- |
| Shared extraction loop | {{EXTRACTION_SECONDS}} s |
| 12 full Euclidean training/validation runs | {{E_GRID_SECONDS}} s |
| 60 full hyperbolic training/validation runs | {{H_GRID_SECONDS}} s |
| All 72 full training/validation runs | {{SWEEP_SECONDS}} s = {{SWEEP_MINUTES}} min |
| Six final quick training/validation runs | {{QUICK_SECONDS}} s |
| Six independently selected full retrieval evaluations, scoring only | {{INDEPENDENT_SEARCH_SECONDS}} s |
| Six matched-width retrieval evaluations, scoring only | {{MATCHED_SEARCH_SECONDS}} s |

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

> In the equal-width comparison at dimension 128, Euclidean and hyperbolic (c = 0.1) test top-1 accuracies were {{E_TOP1}}% and {{H_TOP1}}%, respectively, giving a mean improvement of {{PRIMARY_DELTA}} percentage points. Results are means ± sample standard deviations across three optimization seeds on one fixed split, rather than confidence intervals over independently sampled datasets. Image-to-image retrieval used test images as queries and training images as the gallery, with exact-class relevance. Recall@10, defined as the fraction of all same-class gallery images retrieved, increased from {{E_RECALL10}}% to {{H_RECALL10}}%. However, Hit@10, the fraction of queries with at least one relevant retrieved image, changed from {{E_HIT10}}% to {{H_HIT10}}%. Thus, the observed retrieval benefit depended on the metric.

### 16.3 Cost and interpretation

> The one-time feature-extraction loop required {{EXTRACTION_SECONDS}} s on an NVIDIA L40S, excluding model setup and download. The 72 full training/validation runs accounted for {{SWEEP_MINUTES}} min of recorded run intervals. At equal width, mean training time per epoch was {{E_EPOCH}} s for Euclidean and {{H_EPOCH}} s for hyperbolic, corresponding to approximately {{EPOCH_RATIO}}× overhead for the latter. The result illustrates an inexpensive-to-explore hybrid design in which a frozen image representation is reused, but does not imply that changing geometry is computationally free or uniformly beneficial.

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

The recorded full verification passed **{{TESTS}} synthetic correctness tests**, checked the saved artifact metrics, and confirmed **{{CELLS}} executed notebook code cells with no cell errors**. Coverage includes clipping, ball membership and gradients, equivalence to geoopt distances/gradients, initialization matching, hand-checkable taxonomy metrics, rejection of unverified taxonomy, Recall versus Hit, chunked retrieval and tie handling, deterministic nested splits, sampled quadruples, failed-seed selection, and equal-width selection.

The artifact audit recomputed accuracy from saved predictions and retrieval metrics from saved neighbor IDs. Six independently selected checkpoints were replayed twice on a fixed 64-image CPU batch and checked against saved predictions. Matched-width predictions/neighbors were also audited. These checks are not a rerun of every full training run on a second machine.

The source inventory fingerprint is `{{INVENTORY_HASH}}`; the persisted index fingerprint is `{{INDEX_HASH}}`. The inventory fingerprint includes file paths, sizes, and modification times; it is not a checksum of every source image's pixel bytes. Run provenance also fingerprints configuration and relevant implementation files. The cache loader checks index alignment, feature shape/dtype/finiteness, model/split settings, and quick-subset counts; do not describe these checks as a cryptographic hash of every feature value.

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

{{SEEDS}}

## Appendix B. All 45 classes in the equal-width comparison

This is an exploratory description of the saved test predictions. Every class has 140 test images per seed. Entries report means ± sample SD across three seeds. Differences are paired by seed. These class-wise observations were not used to choose settings and have no multiple-comparison significance analysis.

Across classes, the unrounded mean hyperbolic-minus-Euclidean accuracy differences were **{{CLASS_COUNTS}}**. The complete alphabetically ordered table is included to avoid presenting only favorable classes. Because class test counts are equal, the mean of class accuracies equals overall top-1 for each seed.

{{PER_CLASS}}

## Appendix C. Full 72-run audit ledger

These are raw seed-level **validation** and timing records, not 72 test evaluations. Fixed-c and learned-c runs are distinguished in their IDs. Euclidean curvature is shown as “—” because its stored buffer is not used. Mean epoch time here is the average over the 30 epochs of that individual run; the main cost tables then aggregate run means across seeds.

{{LEDGER}}
