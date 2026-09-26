"""Build and execute the results-only extension teaching notebook."""
from pathlib import Path
import sys

import nbformat as nbf

from .common import ROOT


def md(text): return nbf.v4.new_markdown_cell(text.strip())
def code(text): return nbf.v4.new_code_cell(text.strip())


def build():
    nb=nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"]={"display_name":"Python 3","language":"python","name":"python3"}
    nb["metadata"]["language_info"]={"name":"python","version":"3.10"}
    nb["cells"]=[
        md(r"""
# When does a hyperbolic head actually help?

This companion notebook reads the **completed, preregistered** follow-up tables. It does not extract features or train models. Its purpose is to separate three questions that a simple Euclidean-versus-hyperbolic comparison can blur:

1. Does the hyperbolic head beat a conventional cosine head?
2. Does curvature beat the correct clipped flat-distance limit?
3. Are there regimes—hierarchy, low data, imbalance, or an explicit tree—where curvature is especially useful?

Every “±” value is a sample standard deviation over optimization seeds 0, 1, and 2 on one fixed split. It is not a confidence interval.
"""),
        code("""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

ROOT = Path.cwd()
if not (ROOT / 'results/extensions').exists():
    ROOT = ROOT.parent
EXT = ROOT / 'results/extensions'
pd.set_option('display.max_columns', 30)

def metric_table(path, metrics, index):
    frame = pd.read_csv(path)
    return frame[frame.metric.isin(metrics)].pivot_table(index=index, columns='metric', values=['mean','std'])
"""),
        md(r"""
## 1. First establish the hierarchy gate

The hierarchy is the 11-coarse/45-fine grouping published in Table 1 of Li et al. (2022), DOI 10.3390/app12178705. It is **author-defined**, not original NWPU ground truth or a universal standard. `Iceberg` in the table is provisionally normalized to the NWPU directory name `snowberg`.

The configuration deliberately remains `human_verified: false`. Computational results can be inspected, but a human author must check every mapping before submission.

With paths `[coarse, leaf]`, tree distance is 0 for a correct prediction, 2 for a wrong leaf under the correct parent, and 4 for a wrong parent. Parent precision@10 asks how many of the ten retrieved training images share the query’s coarse group. Exact-class Recall@10 remains a separate metric.
"""),
        code("""
import json
taxonomy = json.loads((ROOT/'configs/nwpu_taxonomy.json').read_text())
print('Status:', taxonomy['status'])
print('Human verified:', taxonomy['human_verified'])
print('Mapped leaves:', len(taxonomy['class_to_leaf']))
print('Warning:', taxonomy['warning'])
"""),
        md("""
## 2. Leaf-only and joint hierarchy training

The leaf-only rows simply rescore the original matched checkpoints. They show a small hyperbolic leaf-accuracy and neighborhood gain but a small coarse-accuracy loss. The joint run adds a separate coarse prototype bank and optimizes `leaf CE + 0.5 × coarse CE`. It is an intentionally retained negative result: both heads become worse, although hyperbolic degrades less.
"""),
        code("""
display(metric_table(EXT/'01_hierarchy/leaf_only_summary.csv',
    ['top1','level_1_accuracy','hierarchical_f1','tree_distance','hit@10','parent_precision@10'],['geometry']))
display(metric_table(EXT/'01_hierarchy/joint_summary.csv',
    ['top1','direct_coarse_accuracy','hierarchical_f1','tree_distance','hit@10','parent_precision@10','mean_epoch_seconds'],['geometry']))
"""),
        md(r"""
## 3. Nested low-shot training

The 4, 21, 42, and 105 image-per-class subsets are nested and use sampling seed 2026. The hyperbolic setting is fixed at \(c=0.1,r=1\), so this is not a validation sweep. The near-zero four-shot change prevents a blanket low-data claim. The largest gain appears at 42 images/class.

Recall should not be compared across shot levels: its denominator is the number of relevant gallery items, which changes with the gallery size.
"""),
        code("""
low = pd.read_csv(EXT/'02_lowshot/summary.csv')
display(low[low.metric.isin(['top1','level_1_accuracy','hierarchical_f1','parent_precision@10'])]
        .pivot_table(index=['shot','geometry'],columns='metric',values=['mean','std']))
fig,ax=plt.subplots(figsize=(6.4,4.2))
for geometry,g in low[low.metric.eq('top1')].groupby('geometry'):
    ax.errorbar(g.shot,g['mean'],yerr=g['std'],marker='o',label=geometry)
ax.set(xlabel='training images per class',ylabel='test top-1',title='Nested low-shot study')
ax.legend(); plt.show()
"""),
        md(r"""
## 4. The attribution experiment: curvature, radius, and the flat limit

This is the decisive control. The flat head clips projected features and prototypes exactly like the hyperbolic head, but uses \(-2\lVert z-p\rVert_2\), the metric approached as \(c\to0\). All 90 configurations finish successfully.

Two patterns are visible. Radius dominates at low curvature. At large curvature, increasing radius eventually hurts as points move toward the Poincaré boundary. Validation selects radius 4 for both flat and hyperbolic, and the flat head slightly wins the held-out comparison. The large improvement over cosine is therefore not curvature-specific.
"""),
        code("""
abl = pd.read_csv(EXT/'03_ablation/validation_by_seed.csv')
h = abl[abl.geometry.eq('hyperbolic')].groupby(['curvature','clip_norm']).val_top1.mean().unstack()
display(h)
fig,ax=plt.subplots(figsize=(6.4,4.2))
im=ax.imshow(h.values,aspect='auto')
ax.set_xticks(range(len(h.columns)),h.columns); ax.set_yticks(range(len(h.index)),h.index)
ax.set(xlabel='clip radius',ylabel='curvature',title='Mean validation top-1')
fig.colorbar(im,ax=ax); plt.show()
print('Validation selections')
display(pd.read_csv(EXT/'03_ablation/selected.csv'))
display(metric_table(EXT/'03_ablation/selected_test_summary.csv',
    ['top1','level_1_accuracy','hierarchical_f1','tree_distance','hit@10','parent_precision@10'],
    ['geometry','curvature','clip_norm']))
"""),
        md(r"""
## 5. Long-tailed training

The validation-selected flat and hyperbolic heads are carried forward unchanged. Validation and test remain balanced; only training counts follow an exponential long-tail schedule. This is the strongest remote-sensing result attributable to curvature itself: hyperbolic is modestly but consistently better than flat, especially among the bottom 15 classes by training count.

The much larger gap from cosine mainly demonstrates the value of the distance-head formulation. Compare hyperbolic directly with flat to isolate the residual curvature effect.
"""),
        code("""
long = pd.read_csv(EXT/'04_longtail/summary.csv')
display(long[long.metric.isin(['top1','many_accuracy','medium_accuracy','few_accuracy','hierarchical_f1','parent_precision@10'])]
        .pivot_table(index=['imbalance','geometry'],columns='metric',values=['mean','std']))
fig,ax=plt.subplots(figsize=(6.4,4.2))
for geometry,g in long[long.metric.eq('top1')].groupby('geometry'):
    ax.errorbar(g.imbalance,g['mean'],yerr=g['std'],marker='o',label=geometry)
ax.set(xlabel='imbalance ratio',ylabel='balanced-test top-1',title='Long-tailed training')
ax.legend(); plt.show()
"""),
        md(r"""
## 6. Controlled tree mechanism

The final experiment removes remote-sensing ambiguity. Equal-dimensional embeddings fit distances in a fixed balanced 3-ary tree. Poincaré space roughly halves held-out relative stress, increases rank correlation, and improves leaf sibling retrieval. It also takes about 2.2× longer.

This is evidence for the geometric mechanism, not evidence that NWPU images naturally form this exact tree.
"""),
        code("""
display(metric_table(EXT/'05_synthetic/summary.csv',
    ['stress','spearman','parent_precision_at_1','seconds'],['geometry']))
"""),
        md("""
## 7. Honest conclusion

- **Clear win over cosine:** selected low-shot conditions and long-tailed training.
- **Not a curvature win:** balanced full-data classification after adding the flat-distance limit; flat is marginally better.
- **Small curvature-specific win:** long-tailed training, concentrated in medium/few classes.
- **Clear mechanism win:** fitting a controlled tree metric.
- **Negative result:** the fixed joint coarse+leaf objective harms both models.
- **Cost:** Poincaré operations are roughly twice as slow in this implementation.

The tutorial lesson is methodological: always add the flat metric limit, log clipping saturation, select on validation only, preserve null/negative outcomes, and match the geometry to the structure the task genuinely contains.

For paper-ready numbers and exact claim boundaries, read `EXTENDED_EXPERIMENT_REPORT.md`. For every underlying seed, inspect `results/extensions/`.
""")]
    return nb


def main():
    path=ROOT/"notebooks/02_when_hyperbolic_helps.ipynb"
    nb=build(); path.parent.mkdir(parents=True,exist_ok=True)
    nbf.validate(nb)
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    manager=KernelManager(kernel_name="python3")
    manager.kernel_spec.argv[0]=sys.executable
    client=NotebookClient(nb,km=manager,timeout=300,resources={"metadata":{"path":str(ROOT)}})
    try:
        client.execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
        nbf.write(nb,path)
    print(f"Wrote executed notebook: {path}")


if __name__ == "__main__": main()
