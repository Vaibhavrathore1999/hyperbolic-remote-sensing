# Hyperbolic Geometry for Remote Sensing

Code and results for the case studies in *Hyperbolic Geometry for Remote Sensing: From Hierarchical Scene Embeddings to Open-World Earth Observation*.

The repository asks one question: when a hyperbolic model does better, is it because of curvature? To find out, we compare each hyperbolic model with a matched flat version that differs only in curvature.

## Experiments

| Experiment | Data | Guide |
| --- | --- | --- |
| Case Study 1: heads with tuned score scales | NWPU-RESISC45, AID, EuroSAT multispectral and SAR | [Results and protocol](results/revision/README.md) |
| Case Study 1: original NWPU experiments | NWPU-RESISC45 | [Full guide](docs/CASE_STUDY1_NWPU.md) |
| Case Study 2: category discovery | AID, NWPU-RESISC45, RSSDIVCS | [Code and protocol](case_study2/README.md) |

**Main finding of Case Study 1:** tuning the score scale of the cosine baseline removes most of the gain usually credited to hyperbolic heads. Hyperbolic and flat heads then differ by at most 0.13 points in 11 of 12 settings. The exception is SAR with long-tailed labels (+0.35), where tuned cosine is still the most accurate.

Case Study 2 results will be added when all runs are complete.

## Quick start

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests
```

Each guide lists the commands to rerun its experiments. The [tutorial notebook](notebooks/01_frozen_features_curved_heads.ipynb) reads saved results and needs no training. Datasets, features and checkpoints are not included.

## Folders

| Folder | Content |
| --- | --- |
| `src/`, `tests/`, `configs/` | Case Study 1 code, tests and settings |
| `case_study2/` | Case Study 2 code |
| `results/`, `figures/` | Saved tables and plots ([guide](results/README.md)) |
| `notebooks/`, `docs/` | Tutorial notebooks and the original NWPU guide |

## Licence and citation

[MIT License](LICENSE). Third-party code in `case_study2/` keeps its original licences (MIT and Apache 2.0). To cite this work, see [CITATION.cff](CITATION.cff).
