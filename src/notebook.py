"""Create and optionally execute the teaching notebook from readable cell sources."""
import argparse
import sys

import nbformat as nbf

from .common import ROOT


def build():
    cells = []
    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))
    def code(text):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md(r"""
# Frozen images, curved heads: a remote-sensing geometry tutorial

**Audience:** you know what a PyTorch classifier and cross-entropy loss are; hyperbolic geometry can be new to you.

**Question:** if we keep the image representation fixed, what changes when we replace a Euclidean classification head with a hyperbolic one?

We use NWPU-RESISC45 for two tasks: scene classification and image-to-image retrieval. The same feature cache powers both. The small run uses 100 images per class; the full run uses every valid image. Every experimental setting has three optimization seeds on the same data split.

This notebook is a worked decision procedure: establish the task and evidence → choose the components to change → specify controls → measure performance and stability → decide what the evidence supports. The paper's actual sections were not supplied, so exact alignment with `subsec:design-decision` is pending.

**Read the limitations first.** The repository now contains the published author-defined NWPU grouping from Li et al. (2022), but it remains explicitly provisional pending human verification. This baseline notebook does not opt into provisional hierarchy metrics; the companion extension notebook does. Flat classification and exact-class retrieval remain meaningful independently of that taxonomy.

Running this notebook reads existing artifacts and executes small teaching examples. It does **not** download weights, extract images, or train a sweep. Use the explicit commands below for those steps.
""")
    code("""
from pathlib import Path
import sys, json, warnings
ROOT = Path.cwd().resolve()
if not (ROOT / 'src').is_dir():
    ROOT = ROOT.parent
assert (ROOT / 'src').is_dir(), 'Start in the repository or notebooks directory'
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from src.common import seed_all
from src.features import load_cache
from src.geometry import GeometryHead, clip_tangent
from src.metrics import load_taxonomy
seed_all(2026)
MODE = 'full' if (ROOT / 'results/full/test_summary.csv').exists() else 'quick'
RESULTS = ROOT / 'results' / MODE
TEACHING = ROOT / 'results/teaching'
FIGURES = ROOT / 'figures/teaching'
TEACHING.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
print('Showing computed experiment:', MODE)
""")
    md(r"""
## 1. What makes this an inexpensive comparison?

An image backbone turns pixels into a feature vector. A projection head turns that vector into a smaller representation, and prototypes act as one learned reference point per class.

`image → frozen ViT → cached feature → projection → geometry → prototype scores → cross-entropy`

The expensive image computation is shared. Training gradients never enter the backbone. Only the projection and prototypes are updated, with one additional scalar for learnable curvature.

For retrieval, we reuse the trained projection and geometry but compare an image to gallery images rather than class prototypes. There is no caption dataset and no retrieval-specific training loss.

**Pause and predict:** if we changed the backbone between methods, could a difference in accuracy be attributed to geometry?
""")
    md(r"""
## 2. Begin with the metric, not a promise that curved space will win

The Poincaré ball has curvature $-c$, with $c>0$, and coordinate radius $1/\sqrt{c}$. Its distance grows sharply near the boundary. That can be useful for hierarchical structure, but a class taxonomy does not guarantee that frozen visual features form a tree.

At the origin, geoopt's convention is

$$\exp_0^c(v)=\tanh(\sqrt c\|v\|)\frac{v}{\sqrt c\|v\|}.$$

We use the continuous value zero when $v=0$. The distance from the origin is

$$d_c(0,x)=\frac{2}{\sqrt c}\operatorname{artanh}(\sqrt c\|x\|).$$

The next figure is an **analytic teaching example**, not an experimental result. Notice that the horizontal coordinate is normalized by the ball radius.
""")
    code("""
rho = np.linspace(0, .98, 200)
curves = pd.DataFrame({'dimensionless_radius': rho})
fig, ax = plt.subplots(figsize=(6, 4))
for c in [.1, 1., 3.]:
    distance = 2 / np.sqrt(c) * np.arctanh(rho)
    curves[f'c={c:g}'] = distance
    ax.plot(rho, distance, label=f'c={c:g}')
ax.set(xlabel='Dimensionless coordinate radius √c ||x||', ylabel='Distance from origin')
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / 'origin_distance.pdf')
plt.show()
curves.to_csv(TEACHING / 'origin_distance.csv', index=False)
""")
    md(r"""
## 3. Dataset, splits, and the taxonomy gate

NWPU is the primary dataset because the proposed paper study calls for its cited hierarchy. This repository has not independently verified that hierarchy. The smaller AID dataset is deferred; its class list alone is insufficient evidence for an invented hierarchy.

We use a fixed stratified 60/20/20 split. A quick subset contains 60 training, 20 validation, and 20 test images per class, selected within the full split. It is a learning and software check, not evidence that one method generalizes better. The full and quick tests overlap; they are not independent replications.

Training fits parameters. Validation chooses a configuration. Test data measure the selected configuration. Seeds 0, 1, and 2 change initialization and batch order, not the data split.

The taxonomy JSON stores its source and verification state as metadata because JSON does not support comments. It encodes the root/coarse/leaf organization in Table 1 of Li et al. (2022), with two non-root path levels. Only after the source and every leaf mapping—including `Iceberg` to `snowberg`—have been checked should `status` become `verified` and `human_verified` become `true`. The loader checks complete 45-class coverage, unique leaves, depth, connectivity, and cycles.
""")
    code("""
features, index, manifest = load_cache()
classes = index.sort_values('label').drop_duplicates('label').class_name.tolist()
taxonomy = load_taxonomy(ROOT / 'configs/nwpu_taxonomy.json', classes)
split_counts = index.groupby(['class_name', 'split']).size().unstack()
split_counts.to_csv(TEACHING / 'full_split_counts.csv')
display(split_counts)
print('Feature shape:', features.shape, 'dtype:', features.dtype)
print('Hierarchical metrics available:', taxonomy is not None)
print('Unreadable images:', manifest['unreadable'])
""")
    md(r"""
## 4. Extract once, then close the image loader

The encoder is `vit_base_patch16_224.augreg_in1k` from timm: a ViT-B/16 checkpoint pretrained on ImageNet-1k. We resize RGB images directly to 224×224 with bicubic interpolation and use its recorded normalization. There is no random crop or augmentation. Model parameters have `requires_grad=False` and extraction runs in evaluation mode.

Direct resizing is a declared preprocessing choice, not an unspecified use of the model's default center-crop transform. The cache manifest records the exact checkpoint tag, preprocessing, library versions, and source-file inventory fingerprint.

```bash
python -m src.features
```

The cache consists of `features.npy`, `index.csv`, and `manifest.json`. Row $i$ in the matrix belongs to row $i$ in the index. The source dataset stays in its original location. Running the extraction command again verifies the cache and exits. Downstream experiment commands do not call extraction.

This is a frozen-backbone study, not a comparison of end-to-end hyperbolic image encoders. It also does not establish transfer to AID.
""")
    code("""
extraction = pd.DataFrame([{
    'model': manifest['model'], 'images': manifest['shape'][0],
    'features_per_image': manifest['shape'][1],
    'extraction_seconds_excluding_model_setup': manifest['seconds'],
    'device': manifest['device'], 'gpu': manifest['gpu'],
    'unreadable': manifest['unreadable'],
}])
extraction.to_csv(TEACHING / 'extraction.csv', index=False)
display(extraction.T)
""")
    md(r"""
## 5. Read the two heads side by side

Write the cached feature as $f$, projection as $z=Wf+b$, and trainable prototype parameter for class $j$ as $p_j$.

| Component | Euclidean | Hyperbolic |
|---|---|---|
| Projection | $Wf+b$ | $Wf+b$ |
| Embedding | $z/\|z\|$ | $\exp_0^c(\operatorname{clip}(z))$ |
| Prototype | $p_j/\|p_j\|$ | $\exp_0^c(\operatorname{clip}(p_j))$ |
| Similarity/logit | cosine | negative $d_c$ |
| Loss | cross-entropy | cross-entropy |
| Retrieval score | cosine | negative $d_c$ |

Prototypes are ordinary trainable tangent parameters in the hyperbolic model. Mapping them through the exponential map keeps their points in the ball and allows the same AdamW optimizer in both models. This is not direct Riemannian optimization of ball coordinates.

Both heads use temperature 1. Their logit ranges nevertheless differ. Geometry, normalization, clipping, and score scaling are a **bundle of head choices**: the experiment compares that bundle, not a proof of curvature in isolation. Cross-entropy itself is unchanged.

**Important correction:** cosine classification is a practical Euclidean control, not the exact $c\to0$ limit of the hyperbolic distance head. Under geoopt's origin convention, tangent-vector distances tend to twice their Euclidean distance. They do not become cosine scores. A distance-based Euclidean ablation would be needed for that additional claim.
""")
    code("""
# Toy inputs only: this cell does not fit a model or use test labels.
seed_all(0)
euclidean = GeometryHead(8, 4, 3, 'euclidean')
seed_all(0)
hyperbolic = GeometryHead(8, 4, 3, 'hyperbolic', curvature=1.)
torch.testing.assert_close(euclidean.projection.weight, hyperbolic.projection.weight)
torch.testing.assert_close(euclidean.prototypes, hyperbolic.prototypes)
x = torch.randn(5, 8)
with torch.no_grad():
    a, _ = euclidean(x)
    b, clipped = hyperbolic(x)
toy_scores = pd.DataFrame({'euclidean_class0_logit': a[:, 0].numpy(),
                           'hyperbolic_class0_logit': b[:, 0].numpy()})
toy_scores.to_csv(TEACHING / 'toy_logits.csv', index=False)
display(toy_scores)
""")
    md(r"""
### Follow one optimization step

The example below uses five synthetic vectors and three arbitrary target labels. It demonstrates the training mechanics; it is **not** a dataset experiment or a performance comparison. Scores enter cross-entropy, gradients reach the projection and prototype parameters, and AdamW updates those parameters. The cached backbone is absent from this computation.
""")
    code("""
toy_labels = torch.tensor([0, 1, 2, 0, 1])
updates = []
for name, head in [('euclidean', euclidean), ('hyperbolic', hyperbolic)]:
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=0.)
    before = head.projection.weight.detach().clone()
    optimizer.zero_grad(set_to_none=True)
    logits, fraction = head(x)
    loss = torch.nn.functional.cross_entropy(logits, toy_labels)
    loss.backward()
    gradient_norm = float(head.projection.weight.grad.norm())
    optimizer.step()
    updates.append({'geometry': name, 'toy_loss_before_update': float(loss.detach()),
                    'projection_gradient_norm': gradient_norm,
                    'projection_update_norm': float((head.projection.weight.detach() - before).norm())})
toy_updates = pd.DataFrame(updates)
toy_updates.to_csv(TEACHING / 'toy_optimization.csv', index=False)
display(toy_updates)
""")
    md(r"""
## 6. What clipping does—and what it does not establish

We clip a tangent vector before mapping it:

$$\operatorname{clip}(z;r)=\min\{1,r/\|z\|\}z,\qquad r=1.$$

This limits how close mapped points get to the ball boundary. The fraction clipped tells us how often the safeguard actively changes a projected feature. It is not a success metric. A model can be stable and still classify poorly.

The fixed tangent threshold also interacts with curvature: the maximum dimensionless radius is $\tanh(\sqrt c r)$. A curvature sweep therefore changes both the metric and the region occupied under this clipping rule.

We follow the conceptual discussion in [Clipped Hyperbolic Classifiers Are Super-Hyperbolic Classifiers](https://hyperbolic-representation-learning.readthedocs.io/en/latest/notebooks/4_Clipped_Hyperbolic_Classifiers_Are_Super_Hyperbolic_Classifiers.html). Here the backbone is frozen, so its gradients are absent. We do not claim to reproduce that tutorial's end-to-end result or isolate clipping's benefit without an unclipped ablation.
""")
    code("""
toy = torch.tensor([[0., 0.], [.3, .4], [3., 4.]])
clipped_toy, fraction = clip_tangent(toy, radius=1.)
clip_table = pd.DataFrame({'before_norm': toy.norm(dim=1).numpy(),
                           'after_norm': clipped_toy.norm(dim=1).numpy()})
clip_table.to_csv(TEACHING / 'toy_clipping.csv', index=False)
display(clip_table)
print('Toy fraction clipped:', float(fraction))
""")
    md(r"""
## 7. Run the controlled comparison

The quick comparison uses dimension 32 and $c=1$, with 10 epochs and three seeds. The full sweep uses dimensions 16, 32, 64, 128 and fixed curvatures 0.1, 0.3, 1, 3, plus a learnable-curvature variant at each dimension. Learnable curvature starts at 1 and is smoothly bounded between 0.01 and 10. There are 72 full training runs; the Euclidean baseline is not redundantly repeated for every curvature.

Both use AdamW, learning rate 0.001, no weight decay, batch size 512, and cosine learning-rate decay. Full runs use 30 epochs. Initialization and batch order match across geometry for a given dimension and seed. We select using the final epoch, not different early-stopping rules.

```bash
python -m src.experiment --mode quick
python -m src.experiment --mode full
python -m src.matched --mode full
python -m src.diagnostics --mode full
python -m src.report --mode full
```

The validation winner in each geometry must have all three successful seeds. Ties favor smaller dimension, then fixed curvature, then smaller curvature. Test results are generated only after all planned configurations have been attempted. A failed configuration remains in the table; it is not silently retried with friendlier settings.

There are more candidate hyperbolic settings than Euclidean settings. Validation selection therefore has unequal search budgets, which limits strong causal claims. No test outcomes choose settings.

Independent selection can also choose different widths. We therefore add an **equal-width comparison**: lock the width to the Euclidean validation winner, then select the hyperbolic setting at that width using validation only. This evaluates already trained checkpoints and needs no extra training. The original independently selected comparison remains visible, with its differing-width limitation.
""")
    code("""
sweep = pd.read_csv(RESULTS / 'validation_sweep.csv')
selected = pd.read_csv(RESULTS / 'selected.csv')
display(sweep)
display(selected)
fig, ax = plt.subplots(figsize=(7, 4))
for (geometry, c, learned), group in sweep.groupby(['geometry', 'curvature', 'learnable']):
    label = geometry if geometry == 'euclidean' else ('hyperbolic learned c' if learned else f'hyperbolic c={c:g}')
    ax.errorbar(group.dim, group.val_top1_mean, yerr=group.val_top1_std, marker='o', capsize=3, label=label)
ax.set(xlabel='Projection dimension', ylabel='Validation top-1')
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
""")
    md(r"""
## 8. Task 1: scene classification

Top-1 asks whether the predicted leaf equals the true leaf. If a verified taxonomy is supplied, ancestor sets include each leaf and its ancestors but exclude the universal root. Hierarchical precision measures what fraction of the predicted ancestors are correct; recall measures what fraction of the true ancestors are recovered. Compute F1 for each image before averaging.

Tree distance counts edges between predicted and true leaves. Per-level accuracy compares their ancestors at each level; it is **derived from the predicted leaf**, not a separately trained coarse classifier. In a uniform-depth tree, hierarchical precision and recall coincide, and some metrics are mathematically redundant. They are different explanations of error severity, not independent evidence.

The following table shows only computed metrics. Missing hierarchical columns are an explicit consequence of the source gate.
""")
    code("""
summary = pd.read_csv(RESULTS / 'test_summary.csv')
classification_names = ['top1', 'hierarchical_precision', 'hierarchical_recall',
                        'hierarchical_f1', 'tree_distance',
                        'level_1_accuracy', 'level_2_accuracy', 'level_3_accuracy']
display(summary[summary.metric.isin(classification_names)])
matched_path = RESULTS / 'matched/test_summary.csv'
if matched_path.exists():
    print('Equal-width control:')
    matched_summary = pd.read_csv(matched_path)
    display(matched_summary[matched_summary.metric.isin(classification_names)])
print('SD is the sample SD across optimization seeds on one fixed split.')
""")
    md(r"""
## 9. Task 2: retrieve images, not captions

The test images are queries; training images form the gallery. Their image IDs are disjoint, preventing trivial self-matches. Search uses the selected classification heads without further fitting.

**Relevance rule:** a gallery image is relevant if its exact scene-class label equals the query's. At $k\in\{1,5,10\}$:

- **Recall@k:** number of relevant retrieved images divided by the total relevant gallery images, averaged over queries.
- **Hit@k:** fraction of queries with at least one relevant image among the first k.
- **Mean tree distance@k:** mean taxonomy distance from query label to each retrieved label.
- **Parent precision@k:** fraction retrieved within the query leaf's immediate parent subtree.

The last two need the verified hierarchy. Exact-class relevance is semantic evaluation, not a claim of duplicate-image matching. Recall@k can be numerically small when a gallery has hundreds of relevant images; do not confuse it with Hit@k, which some retrieval papers also call recall.

Search is exact and chunked. It stores top-k candidates rather than the full query–gallery matrix. Scores use the same metric as training. The optimized Poincaré formula is tested against geoopt for values and gradients.
""")
    code("""
retrieval = summary[summary.metric.str.contains('@', regex=False)]
display(retrieval)
if (RESULTS / 'matched/test_summary.csv').exists():
    print('Equal-width retrieval control:')
    matched_summary = pd.read_csv(RESULTS / 'matched/test_summary.csv')
    display(matched_summary[matched_summary.metric.str.contains('@', regex=False)])
gallery_count = index[index.split.eq('train')].groupby('label').size()
if MODE == 'quick':
    gallery_count = index[index.split.eq('train') & index.quick].groupby('label').size()
ceiling = pd.DataFrame({'relevant_gallery_images': gallery_count,
                        'maximum_possible_recall_at_10': np.minimum(10, gallery_count) / gallery_count})
ceiling.to_csv(TEACHING / f'{MODE}_recall_ceiling.csv')
display(ceiling.head())
""")
    md(r"""
## 10. Diagnostics: look for explanations, not decorations

**Radius.** Euclidean embeddings are normalized, so their radius is 1 by construction. Hyperbolic geodesic radius and coordinate radius are different quantities. Compare $\sqrt c\|x\|$ when discussing closeness to the ball boundary across curvatures. Grouping image radii by coarse labels does not turn images into coarse-node embeddings.

If every vector hits the same tangent clipping threshold, mapped image points lie on a common-radius sphere. On that sphere, $\|x-y\|^2=2R^2(1-\cos\theta)$ and the Poincaré distance denominator is constant. Hyperbolic distance is then monotonic in angle: retrieval rankings agree with cosine on those **same** mapped vectors. Different trained heads can still retrieve differently, but that is not evidence of radial hierarchy. This is a property of the metric, not an additional measured ablation.

**Depth correlation.** Our trainable prototypes represent leaf classes only. A three-level taxonomy puts all leaves at equal depth, so Spearman correlation of radius with depth is undefined. We record that limitation rather than manufacture a number by inventing parent prototypes.

**Four-point diagnostic.** Normalize frozen training features to unit L2 norm. For each of three seeds, sample 10,000 quadruples uniformly, with four distinct image IDs per quadruple and independent draws across quadruples. Compute all six Euclidean distances. Sort the sums $d(a,b)+d(c,d)$, $d(a,c)+d(b,d)$, and $d(a,d)+d(b,c)$. Half the largest-minus-second-largest sum is $\delta$. Divide it by that quadruple's diameter; report the distribution and sampled maximum. Zero-diameter quadruples receive zero.

A small sampled value is not proof of a hierarchy or the global hyperbolicity constant. Distance concentration can also influence this diagnostic. We make no model-selection decision from it and use training data only.
""")
    code("""
depth_status = pd.read_csv(RESULTS / 'test_by_seed.csv')
display(depth_status[['geometry', 'seed', 'prototype_radius_depth_spearman', 'prototype_radius_depth_status']])
diagnostic_path = RESULTS / 'hyperbolicity_by_seed.csv'
if diagnostic_path.exists():
    display(pd.read_csv(diagnostic_path))
    display(pd.read_csv(RESULTS / 'hyperbolicity_summary.csv'))
else:
    print('Hyperbolicity diagnostic was not computed.')
radial = pd.read_csv(RESULTS / 'fine_radius_summary.csv')
display(radial)
""")
    code("""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
radial_groups = {}
for geometry, group in depth_status[depth_status.evaluation_status.eq('complete')].groupby('geometry'):
    radial_groups[geometry] = pd.concat([pd.read_csv(RESULTS / f'radii_{name}.csv') for name in group.run_id], ignore_index=True)
radius_bins = np.linspace(0, max(1., max(float(frame.radius.max()) for frame in radial_groups.values())) * 1.05, 41)
for geometry, radii in radial_groups.items():
    axes[0].hist(radii.radius, bins=radius_bins, histtype='step', density=True, label=geometry)
axes[0].set(xlabel='Distance from origin (geometry-specific units)', ylabel='Density')
axes[0].legend()
if (RESULTS / 'quadruples.csv').exists():
    quadruples = pd.read_csv(RESULTS / 'quadruples.csv')
    for seed, group in quadruples.groupby('seed'):
        axes[1].hist(group.normalized_delta, bins=50, histtype='step', density=True, label=f'seed {seed}')
    axes[1].legend()
axes[1].set(xlabel='Sampled δ / quadruple diameter', ylabel='Density')
fig.tight_layout()
fig.savefig(FIGURES / f'{MODE}_radial_and_four_point.pdf')
plt.show()
if taxonomy is None:
    print('Coarse-label radial comparisons are unavailable without a verified taxonomy.')
""")
    md(r"""
## 11. What does the head swap cost?

Epoch timers synchronize CUDA and include training batches and optimizer updates, but exclude validation. Total run time also includes validation and checkpoint work. Retrieval scoring has a separate timer. Feature extraction excludes model loading/download. These definitions prevent an apparently cheap training number from hiding another expensive stage.

First-run compilation and kernel warm-up can affect timings; they are included and can inflate the standard deviation. Timings are observations on the recorded device, not portable speed guarantees. We report peak allocated GPU memory, which is not total system GPU usage.

The clipping fraction is measured before the feature exponential map. Euclidean clipping fractions are zero because that operation is absent. Failures remain recorded with their error messages. A comparison with fewer than three successful seeds is not promoted to a three-seed conclusion.
""")
    code("""
runs = pd.read_csv(RESULTS / 'runs.csv')
display(pd.read_csv(RESULTS / 'cost_summary.csv'))
if (RESULTS / 'matched/cost_summary.csv').exists():
    print('Equal-width costs:')
    display(pd.read_csv(RESULTS / 'matched/cost_summary.csv'))
display(runs[['run_id', 'status', 'error']])
learning = pd.read_csv(RESULTS / 'learning_curve_summary.csv')
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for geometry, group in learning.groupby('geometry'):
    axes[0].errorbar(group.epoch, group.clip_mean, yerr=group.clip_std, label=geometry)
    axes[1].errorbar(group.epoch, group.epoch_seconds_mean, yerr=group.epoch_seconds_std, label=geometry)
axes[0].set(xlabel='Epoch', ylabel='Training fraction clipped')
axes[1].set(xlabel='Epoch', ylabel='Training seconds per epoch')
for ax in axes:
    ax.legend()
fig.tight_layout()
plt.show()
""")
    md(r"""
## 12. Return to the decision procedure

We have held the feature extractor fixed, specified the head and similarity, used trainable prototypes with a declared loss, and evaluated retrieval using the same learned representation. Now read the measured outcome before deciding whether the hyperbolic head is useful here.

The conclusions below are generated from the CSVs. A higher mean with three seeds is a descriptive observation, not a significance test. Do not generalize it to another backbone, dataset, split, or end-to-end training method. The supplied taxonomy source and paper sections are still required before claiming a completed hierarchy-aware paper case study.
""")
    code("""
display(Markdown((RESULTS / 'conclusions.md').read_text()))
""")
    md(r"""
### Keep the quick run visible

The quick run is useful even if it gives a less attractive result. The table below retains its measured outcome alongside the full run when both exist. These are **different protocols**: data quantity, epoch budget, and configuration selection differ. This is not a controlled data-size ablation, and their test images overlap. Use it to see why a smoke test cannot settle a scientific question.
""")
    code("""
comparison_frames = []
for mode in ['quick', 'full']:
    path = ROOT / 'results' / mode / 'test_summary.csv'
    if path.exists():
        table = pd.read_csv(path)
        table = table[table.metric.isin(['top1', 'recall@10', 'hit@10'])].copy()
        table.insert(0, 'protocol', mode)
        comparison_frames.append(table)
protocol_comparison = pd.concat(comparison_frames, ignore_index=True)
protocol_comparison.to_csv(TEACHING / 'quick_and_full_protocols.csv', index=False)
display(protocol_comparison)
""")
    md(r"""
## References and next checks

Teaching references (conceptual guidance; prose and implementation here are original):

- [Hyperbolic Representation Learning tutorial](https://hyperbolic-representation-learning.readthedocs.io/en/latest/)
- [1. Simple neural networks](https://hyperbolic-representation-learning.readthedocs.io/en/latest/notebooks/1_Simple_NN_in_Euclidean_and_Hyperbolic_space.html)
- [2. Hyperbolic image embeddings](https://hyperbolic-representation-learning.readthedocs.io/en/latest/notebooks/2_Hyperbolic_Image_Embeddings.html)
- [3. Busemann learning and ideal prototypes](https://hyperbolic-representation-learning.readthedocs.io/en/latest/notebooks/3_Hyperbolic_Busemann_Learning_with_Ideal_prototypes.html)
- [4. Clipped hyperbolic classifiers](https://hyperbolic-representation-learning.readthedocs.io/en/latest/notebooks/4_Clipped_Hyperbolic_Classifiers_Are_Super_Hyperbolic_Classifiers.html)

This experiment does not use ideal prototypes or a Busemann loss. Its prototypes are finite trainable points. NWPU-RESISC45 dataset reference: G. Cheng, J. Han, and X. Lu, *Remote Sensing Image Scene Classification: Benchmark and State of the Art*, Proceedings of the IEEE, 2017. The separate hierarchy source is Li et al., *Applied Sciences* 12(17):8705 (2022); it is a later author-defined grouping rather than original NWPU ground truth.

Before using this in the paper: check the cited taxonomy source yourself and verify the JSON; then align the discussion with the paper's design subsection. The flat-distance attribution control, hierarchy, low-shot, long-tail, and synthetic-tree studies are complete in `notebooks/02_when_hyperbolic_helps.ipynb`; their expected values and claim boundaries are consolidated in `README.md`. A controlled temperature study, split resampling, and transfer to AID remain future work.
""")
    nb = nbf.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(display_name="Python 3 (tutorial)",language="python",name="python3"),language_info=dict(name="python",version="3.10")))
    nbf.validate(nb)
    return nb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute",action="store_true")
    args = parser.parse_args()
    nb = build()
    target = ROOT / "notebooks/01_frozen_features_curved_heads.ipynb"
    target.parent.mkdir(parents=True,exist_ok=True)
    nbf.write(nb,target)
    if args.execute:
        from nbclient import NotebookClient
        from jupyter_client import KernelManager
        manager = KernelManager(kernel_name="python3")
        manager.kernel_spec.argv[0] = sys.executable
        client = NotebookClient(nb,km=manager,timeout=600,resources={"metadata":{"path":str(ROOT)}})
        try:
            client.execute()
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
            nbf.write(nb,target)
    print(target)


if __name__ == "__main__":
    main()
