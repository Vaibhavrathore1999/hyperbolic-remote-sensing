"""Build and execute the results-only scratch teaching notebook."""
import sys
from pathlib import Path
import nbformat as nbf
from .common import ROOT

def md(s): return nbf.v4.new_markdown_cell(s.strip())
def code(s): return nbf.v4.new_code_cell(s.strip())

def build():
    nb=nbf.v4.new_notebook()
    nb.metadata.kernelspec={"display_name":"Python 3","language":"python","name":"python3"}
    nb.cells=[
        md("""
# Training the encoder from scratch: does geometry still help?

This notebook reads the completed trainable-backbone experiment. It never trains or opens raw images. The protocol is in `SCRATCH_EXPERIMENT_PLAN.md`; the paper-ready interpretation is in `SCRATCH_EXPERIMENT_REPORT.md`.

The question differs from the frozen-ViT study: can a small randomly initialized image encoder learn a useful representation jointly with cosine, flat-distance, or hyperbolic prototype supervision?
"""),
        code("""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
ROOT=Path.cwd()
if not (ROOT/'results/scratch').exists(): ROOT=ROOT.parent
BASE=ROOT/'results/scratch'
def table(condition, metrics):
    d=pd.read_csv(BASE/condition/'test_summary.csv')
    return d[d.metric.isin(metrics)].pivot_table(index='geometry',columns='metric',values=['mean','std'])
"""),
        md("""
## Matched model

All three models use the same Euclidean Conv-4 encoder trained from random initialization: Conv–BatchNorm–ReLU–MaxPool blocks with widths 16, 32, 64, and 128, global average pooling, and a 128-dimensional head.

The heads are cosine, clipped flat distance `-2 ||z-p||`, and clipped Poincaré distance with `c=0.01`. All include the same learned inverse-temperature scalar. The flat control is essential because it is the small-curvature distance limit.
"""),
        md("""
## Balanced full-data training

Distance heads clearly beat cosine, but hyperbolic is almost tied with flat. The main effect is the distance-prototype objective rather than negative curvature.
"""),
        code("""
display(table('balanced',['top1','level_1_accuracy','hierarchical_f1','tree_distance','hit@10','parent_precision@10','test_clip_fraction']))
"""),
        md("""
## Forty-two images per class

Frozen ViT features previously gave hyperbolic a large advantage at 42 shots. With the encoder learned from scratch, cosine wins and both distance heads are lower. This is a retained negative result.
"""),
        code("""
display(table('lowshot42',['top1','level_1_accuracy','hierarchical_f1','tree_distance','hit@10','parent_precision@10','test_clip_fraction']))
"""),
        md("""
## Imbalance ratio 50

Validation and test remain balanced while training frequencies are long-tailed. All heads obtain zero accuracy on the rarest 15 classes under this small-model budget; cosine is best overall.
"""),
        code("""
display(table('longtail50',['top1','many_accuracy','medium_accuracy','few_accuracy','level_1_accuracy','hierarchical_f1','tree_distance','hit@10','parent_precision@10','test_clip_fraction']))
"""),
        md("""
## Learning curves

The curves below are validation top-1 means with seed standard-deviation bands. Checkpoints use the best validation epoch; the test split is evaluated only afterward.
"""),
        code("""
curves=pd.read_csv(BASE/'learning_curves.csv')
fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
for ax,condition in zip(axes,['balanced','lowshot42','longtail50']):
    for geometry,g in curves[curves.condition.eq(condition)].groupby('geometry'):
        s=g.groupby('epoch').val_top1.agg(['mean','std'])
        ax.plot(s.index,s['mean'],label=geometry)
        ax.fill_between(s.index,s['mean']-s['std'],s['mean']+s['std'],alpha=.2)
    ax.set_title(condition); ax.set_xlabel('epoch')
axes[0].set_ylabel('validation top-1'); axes[-1].legend(); plt.show()
"""),
        md("""
## Interpretation

End-to-end scratch training supports a distance-head gain on balanced data, but not a general hyperbolic advantage. The frozen-feature low-shot and long-tail gains do not transfer to this small randomly initialized encoder. This shows why the two studies answer different questions: frozen features isolate geometry; scratch training tests representation shaping and optimization.

There are 27 completed runs (three conditions, three heads, three seeds), zero divergences, and one fixed split. The hierarchy-aware values remain provisional pending human verification.
""")]
    return nb

def main():
    path=ROOT/'notebooks/03_trainable_backbone_scratch.ipynb'; path.parent.mkdir(parents=True,exist_ok=True)
    nb=build(); nbf.validate(nb)
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    manager=KernelManager(kernel_name='python3'); manager.kernel_spec.argv[0]=sys.executable
    client=NotebookClient(nb,km=manager,timeout=300,resources={'metadata':{'path':str(ROOT)}})
    try: client.execute()
    finally:
        if manager.has_kernel: manager.shutdown_kernel(now=True)
        nbf.write(nb,path)
    print(path)

if __name__=='__main__': main()
