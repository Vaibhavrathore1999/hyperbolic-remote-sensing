# Case Study Code: Hyperbolic Heads for Remote Sensing Scene Classification

> **Superseded interpretation.** This page describes the first set of NWPU-RESISC45 experiments, in which the frozen-feature cosine head uses a fixed score scale of 1. Later experiments show that tuning this scale removes most of its gap to the distance heads. Read these results together with [the tuned-scale experiments](../results/revision/README.md).

This repository contains the code, configurations, saved results and verification
scripts for the case study in our tutorial on hyperbolic geometry for remote
sensing. It covers the original NWPU-RESISC45 experiments.

The case study does not propose a new method. It tests, under controlled
conditions, whether a hyperbolic classification head improves on Euclidean
alternatives and, where it does, whether the improvement is attributable to
negative curvature.

**At a glance**

- **Dataset:** NWPU-RESISC45, 31,500 images in 45 classes (not redistributed here)
- **Backbones:** a frozen ImageNet-pretrained ViT-B/16, and a Conv-4 encoder trained from scratch
- **Heads:** cosine, flat distance (the matched $c \to 0$ control), and hyperbolic
- **Protocol:** seven conditions, three optimisation seeds each, selection on validation only
- **Runtime:** feature extraction takes about 70 s, and all frozen-backbone conditions about one hour of training on one NVIDIA L40S

---

## 1. Research questions

The case study is built around three questions:

1. Does a hyperbolic head improve over the conventional cosine classifier?
2. If so, is the improvement attributable to negative curvature, or to other
   changes the head introduces?
3. Does the answer change when the encoder is trained rather than frozen?

Question 2 is the reason for the flat-distance control. Comparing a hyperbolic
head only against cosine changes several things at once (normalisation,
similarity function and score scale), so a difference cannot be attributed to
curvature. The flat-distance head removes only the exponential map.

---

## 2. Conditions and where each result lives

| # | Condition | Paper location | Command | Output |
|---|---|---|---|---|
| 1 | Full data, cosine vs hyperbolic at $c=0.1$, $r=1$ | Results: Full data | `src.experiment`, `src.matched`, `src.extensions hierarchy` | `results/full/matched/`, `results/extensions/01_hierarchy/leaf_only_summary.csv` |
| 2 | Clipping radius × curvature grid, with flat control | Results: Clipping and curvature; Selected heads on test data | `src.extensions ablation` | `results/extensions/03_ablation/` |
| 3 | Long-tailed training, imbalance 10 and 50 | Results: Long-tailed training | `src.extensions longtail` | `results/extensions/04_longtail/` |
| 4 | Low-shot, 4 / 21 / 42 / 105 images per class | Results: Low-shot and joint loss | `src.extensions lowshot` | `results/extensions/02_lowshot/` |
| 5 | Joint leaf and coarse loss, weight 0.5 | Results: Low-shot and joint loss | `src.extensions hierarchy` | `results/extensions/01_hierarchy/joint_summary.csv` |
| 6 | Synthetic tree embedding | Results: Synthetic tree | `src.extensions synthetic` | `results/extensions/05_synthetic/` |
| 7 | Conv-4 encoder trained from scratch | Results: Trainable encoder | `src.scratch` | `results/scratch/` |

Conditions 1 to 6 use the frozen ViT-B/16 features. Condition 7 repeats the
balanced, 42-per-class and imbalance-50 settings with a trainable encoder.

---

## 3. Experimental setup

### 3.1 Dataset and split

- NWPU-RESISC45: 31,500 images, 256 × 256 pixels, 45 classes, 700 images per class.
- One stratified split, fixed with seed `2026`: 60% training, 20% validation,
  20% test, giving 420 / 140 / 140 images per class.
- The same split is used by every condition. Optimisation seeds do not resample it.

**Coarse labels.** Hierarchy-aware metrics use the eleven-group organisation of
Li et al., "Exploiting Hierarchical Label Information in an Attention-Embedding,
Multi-Task, Multi-Grained Network for Scene Classification of Remote Sensing
Imagery," *Applied Sciences* 12(17):8705, 2022,
[doi:10.3390/app12178705](https://doi.org/10.3390/app12178705). This grouping
is defined by Li et al.; it is not part of the original dataset. The full
45-to-11 mapping is in `configs/nwpu_taxonomy.json`. The source label `Iceberg`
is mapped to the dataset directory `snowberg`.

### 3.2 Backbones

**Frozen.** `vit_base_patch16_224.augreg_in1k` from `timm`, in evaluation mode
with all parameters frozen. Each image is converted to RGB, resized directly to
224 × 224 with bicubic interpolation, and normalised with channel mean and
standard deviation 0.5. No augmentation is applied. Features are
768-dimensional, extracted once and cached; every frozen condition reads the
cache.

**Trainable.** Four blocks of Conv, BatchNorm, ReLU, MaxPool, with widths 16,
32, 64 and 128, followed by global average pooling. Inputs are 64 × 64.
Training augmentation uses random resized crops, horizontal and vertical flips,
and rotations by 0, 90, 180 and 270 degrees. For each seed, all three heads
start from identical encoder weights.

### 3.3 Heads

Each head applies an affine projection $z = Wx + b$ to 128 dimensions and scores
$z$ against one trainable prototype $p_j$ per class. They differ only in geometry.

**Cosine.** Both $z$ and $p_j$ are $\ell_2$-normalised, and the score is their
inner product.

**Flat distance (the control).**

$$
z = \operatorname{clip}(Wx + b,\ r), \qquad s(z, p_j) = -2\,\lVert z - p_j \rVert_2 .
$$

This head shares the projection, clipping, prototype parameterisation and
optimiser with the hyperbolic head, and omits only the exponential map. The
factor of 2 matches the origin convention the Poincaré metric approaches as
$c \to 0$, so this head is the flat limit of the hyperbolic one. The cosine head
is **not** that limit.

**Hyperbolic.** The tangent vector is clipped to norm at most $r$, mapped into
the Poincaré ball of curvature $-c$ by $\exp_0^c$, and scored by negative
geodesic distance to prototypes mapped the same way. Prototypes are
parameterised in the tangent space, so ordinary optimisers apply. Manifold
operations use `geoopt`.

### 3.4 Training and selection

| Setting | Frozen backbone | Trainable encoder |
|---|---|---|
| Optimiser | AdamW | AdamW |
| Learning rate | $10^{-3}$ | $3 \times 10^{-4}$ |
| Weight decay | 0 | $10^{-4}$ |
| Batch size | 512 | 512 |
| Schedule | cosine, 30 epochs | cosine, 30 epochs |
| Checkpoint | final epoch | best validation epoch (earliest on ties) |
| Score scale | fixed, $T = 1$ | learned inverse temperature, shared by all heads |
| Seeds | 0, 1, 2 | 0, 1, 2 |

Configurations are selected on mean final-epoch validation top-1 across the
three seeds. **Test labels are never used for selection.**

The learned inverse temperature in the trainable setting prevents a fixed
difference in score scale from favouring one head.

### 3.5 Metrics

- **Top-1 accuracy** for classification.
- **Coarse accuracy**: accuracy of the coarse parent implied by the predicted leaf.
- **Hierarchical $F_1$**, computed over the root-excluded path [coarse, leaf].
- **Tree distance** between predicted and true leaves: 0 if correct, 2 for a
  wrong leaf in the same coarse group, 4 across groups.
- **Retrieval**: test images are queries and training images are the gallery.
  - **Recall@k** is the fraction of *all* same-class gallery images retrieved.
    With 420 relevant images per query, Recall@10 is capped at 2.38%.
  - **Hit@k** is the fraction of queries retrieving *at least one* same-class image.
  - **Parent precision@k** is the fraction of the top k in the query's coarse group.
- **Diagnostics**: fraction of features clipped, embedding radius, and time per epoch.

---

## 4. Installation

The recorded environment used Python 3.10.20 on an NVIDIA L40S.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` pins direct dependencies. `requirements-lock.txt` records the
full tested Linux environment. PyTorch and CUDA wheels may need adapting to
another platform.

Check the installation:

```bash
python -m unittest discover -s tests -v
```

The tests cover clipping, the exponential map, Poincaré distance against
`geoopt`, split disjointness, retrieval metrics, taxonomy metrics and
validation-only selection.

---

## 5. Reproducing the results

### Step 1: extract frozen features (once)

Download NWPU-RESISC45 separately, then:

```bash
python -m src.features --root /path/to/NWPU-RESISC45 --batch-size 128 --workers 4
```

The supplied root must contain exactly 45 immediate class directories, with
the images for each class directly inside its directory. Alternatively, place
the dataset at `data/NWPU-RESISC45`, the portable default in
`configs/experiment.json`. Dataset files are ignored by Git and are never
modified by the experiment code.

This writes the feature cache. Rerunning it verifies the existing cache instead
of extracting again.

### Step 2: run the conditions

```bash
# Condition 1: full data, cosine vs hyperbolic at c = 0.1, r = 1
python -m src.experiment --mode full
python -m src.matched --mode full

# Conditions 1 (hierarchy-aware rescoring) and 5 (joint loss)
python -m src.extensions hierarchy

# Condition 2: clipping x curvature grid with flat control
python -m src.extensions ablation

# Condition 3: long-tail (REQUIRES condition 2 first)
python -m src.extensions longtail

# Condition 4: low-shot
python -m src.extensions lowshot

# Condition 6: synthetic tree
python -m src.extensions synthetic

# Condition 7: trainable encoder
python -m src.scratch balanced   --phase all
python -m src.scratch lowshot42  --phase all
python -m src.scratch longtail50 --phase all
```

**Order dependency.** Condition 3 reads the validation-selected flat and
hyperbolic settings from `results/extensions/03_ablation/selected.csv`, so
`ablation` must finish before `longtail`.

### Step 3: figures and verification

```bash
python -m src.diagnostics --mode full
python -m src.report --mode full
python -m src.extensions figures      # needs lowshot, ablation and longtail
python -m src.scratch figures
python -m src.verify --mode full
python -m src.verify_extensions
python -m src.verify_scratch
```

The verification scripts recompute metrics from saved predictions and neighbour
lists and check them against the reported tables.

### Checking numbers without rerunning

All reported tables are saved as CSV under `results/full/`,
`results/extensions/` and `results/scratch/`. Every value is a mean and sample
standard deviation over seeds 0, 1 and 2, and each directory also holds
per-seed files.

---

## 6. Expected results

These are the values reported in the paper. Reproduced runs should match them
to within seed variation.

### Condition 1: full data (test top-1)

| Head | Top-1 |
|---|---|
| Cosine | 77.02 ± 0.09% |
| Hyperbolic, $c=0.1$, $r=1$ | 77.37 ± 0.12% |

The difference is +0.34 pp. In this configuration every projected feature is
clipped, and the mean embedding radius is 2.000 with no variation across seeds.

### Condition 2: clipping and curvature (validation top-1, mean of three seeds)

| Head | r = 0.25 | r = 0.5 | r = 1 | r = 2 | r = 4 |
|---|---|---|---|---|---|
| Flat control | 60.15 | 69.32 | 77.58 | 84.88 | **88.46** |
| Hyperbolic, c = 0.01 | 60.16 | 69.31 | 77.58 | 84.82 | 88.36 |
| Hyperbolic, c = 0.03 | 60.17 | 69.31 | 77.52 | 84.60 | 88.02 |
| Hyperbolic, c = 0.1 | 60.17 | 69.25 | 77.21 | 83.92 | 86.60 |
| Hyperbolic, c = 0.3 | 60.22 | 69.18 | 76.32 | 80.45 | 81.39 |
| Hyperbolic, c = 1.0 | 60.32 | 68.46 | 71.69 | 70.95 | 70.87 |

Validation selects $r = 4$ for both distance heads, and $c = 0.01$ for the
hyperbolic head. On test:

| Head | Top-1 |
|---|---|
| Flat distance, $r = 4$ | 88.25 ± 0.10% |
| Hyperbolic, $c = 0.01$, $r = 4$ | 88.22 ± 0.15% |

Both exceed cosine by about 11.2 pp. About 99.8% of features remain clipped at $r = 4$.

### Condition 3: long-tail (test top-1)

| Imbalance | Cosine | Flat, r = 4 | Hyperbolic | Hyperbolic − flat |
|---|---|---|---|---|
| 10 | 58.92 | 75.52 | 76.06 | +0.54 ± 0.03 pp |
| 50 | 37.43 | 50.48 | 51.17 | +0.69 ± 0.08 pp |

Few-class accuracy improves by 1.51 pp (ratio 10) and 0.87 pp (ratio 50).
"Many", "medium" and "few" are the top, middle and bottom fifteen classes by
training count.

### Condition 4: low-shot (test top-1)

| Images per class | Cosine | Hyperbolic, c = 0.1, r = 1 | Difference |
|---|---|---|---|
| 4 | 47.47 | 47.59 | +0.12 pp |
| 21 | 66.62 | 68.23 | +1.60 pp |
| 42 | 69.98 | 74.41 | +4.42 pp |
| 105 | 73.31 | 77.00 | +3.69 pp |

This condition was run before the flat control was selected and does **not**
include it, so these gains are not attributed to curvature.

### Condition 5: joint loss (test)

| Head | Leaf top-1 | Direct coarse-head accuracy |
|---|---|---|
| Cosine | 62.13 ± 0.10% | 82.93 ± 0.06% |
| Hyperbolic | 71.92 ± 0.08% | 81.58 ± 0.14% |

Compared with leaf-only training, the joint loss lowers top-1 by 14.9 pp for
cosine and 5.4 pp for hyperbolic.

### Condition 6: synthetic tree (held out)

| Metric | Flat | Poincaré |
|---|---|---|
| Relative stress | 0.0617 ± 0.0002 | 0.0301 ± 0.0003 |
| Spearman distance correlation | 0.962 | 0.977 |
| Leaf sibling retrieval | 96.0% | 99.2% |

The tree is balanced and 3-ary with depth five. Both models use 16 dimensions,
identical budgets and seeds. This is a mechanism check on a known tree, not
remote sensing evidence.

### Condition 7: trainable encoder (test top-1)

| Condition | Cosine | Flat, r = 4 | Hyperbolic |
|---|---|---|---|
| Balanced | 44.80 ± 0.43% | 52.22 ± 0.57% | 52.34 ± 0.58% |
| 42 per class | 28.11 ± 0.53% | 25.67 ± 1.08% | 25.80 ± 0.91% |
| Imbalance 50 | 18.78 ± 0.37% | 17.60 ± 0.30% | 17.65 ± 0.27% |

On balanced data 7 to 9% of embeddings are clipped. At imbalance 50 all three
heads score zero on the rarest fifteen classes. All 27 runs completed without
divergence. Absolute values are not comparable with the frozen-backbone tables.

---

## 7. Protocol and deviations

**Protocol.**

- The data split is fixed once with seed 2026.
- Every configuration runs with three optimisation seeds.
- Reported "±" values are sample standard deviations across seeds. They are not
  confidence intervals, and no significance test is performed.
- Selection uses validation data only.
- All runs are retained, including null, negative and mixed results.
- Artifacts record configuration and implementation fingerprints, and an
  incompatible cached artifact is refused rather than silently reused.

**Conditions 2 to 5 and 7** were preregistered before their test results were
inspected. The protocols are in `EXTENDED_EXPERIMENT_PLAN.md` and
`SCRATCH_EXPERIMENT_PLAN.md`.

**Deviations, stated in the paper:**

1. **Condition 7** was amended once, from 96 × 96 inputs and 50 epochs to
   64 × 64 and 30 epochs. The change was based on a training-only feasibility
   benchmark, before any validation or test result was read.
2. **Condition 7** transfers $c = 0.01$ and $r = 4$ from the condition 2
   selection rather than re-sweeping them.
3. **Condition 4** does not include the flat control.

---

## 8. Scope

The experiments cover scene classification and exact-class image-to-image
retrieval with prototype heads on one dataset and one split. Every head is
hybrid: the encoder is Euclidean, and the radial coordinate is never directly
supervised. The experiments do not evaluate segmentation, detection,
cross-modal retrieval or manifold-native architectures, and they do not
establish that hyperbolic geometry is generally better or worse for remote
sensing.

---

## 9. Repository layout

```text
configs/     experiment settings and the 45-to-11 coarse mapping
src/         feature extraction, heads and geometry, experiment runners,
             diagnostics, verification
tests/       unit tests for geometry, splits, metrics and selection
results/
  full/          condition 1
  extensions/    conditions 1 (hierarchy rescoring) to 6
  scratch/       condition 7
figures/     plots generated from the saved tables
notebooks/   executed notebooks that read saved results only
```

Raw images, feature caches and checkpoints are not tracked.

---

## 10. Licence and citation

The code is released under the [MIT License](../LICENSE).

If you use this code or its results, cite:

Sadia Hussain, Vaibhav Rathore, Ryan Faulkenberry, Biplab Banerjee, and Saurabh
Prasad, “Hyperbolic Geometry for Remote Sensing: From Hierarchical Scene
Embeddings to Open-World Earth Observation,” manuscript in preparation, 2026.
Machine-readable citation metadata are provided in [CITATION.cff](../CITATION.cff).