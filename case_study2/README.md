# Case Study 2: category discovery with a matched flat control

This code trains GCD, SimGCD and SelEx in three versions on AID, NWPU-RESISC45 and RSSDIVCS:

| Version | Meaning |
| --- | --- |
| `hyperbolic` | The published HypCD method |
| `flat` | The matched control: every hyperbolic operation replaced by its zero-curvature limit |
| `original` | The published Euclidean method |

Hyperbolic minus flat isolates curvature. Hyperbolic minus original also includes the change of similarity function.

Some runs are still in progress, so no result tables are included yet.

## Protocol

- **Known classes:** 15 of 30 on AID, 25 of 45 on NWPU-RESISC45, 35 of 70 on RSSDIVCS, drawn at random with partition seeds 1, 2 and 3. All versions share the same partitions.
- **Data:** 80% of images for training and 20% for testing. Half of the known-class training images are labelled.
- **Training:** 200 epochs, batch size 128, DINO ViT-B/16, one training seed (0).
- **Reporting:** final epoch only, on the unlabelled training images, with test accuracy reported separately. No epoch or setting is chosen with test labels.
- **Settings:** those HypCD publishes for ImageNet-100, and its shared DINO values for GCD. They are listed in `hypcd/run.sh`. SelEx uses unsupervised smoothing 1.0 in all versions; HypCD's example script uses 0.1.

## Run

Set `DATA_PATH` to a folder with `AID/`, `NWPU-RESISC45/`, `RSSDIVCS/images/` and `PRETRAINED_PATH/dino_vitbase16_pretrain.pth`. The recorded environment used PyTorch 2.4.1, torchvision 0.19.1, timm 0.5.4, geoopt 0.5.0 and scikit-learn 1.7.2, which differs from the repository's main `requirements.txt`.

```bash
cd case_study2/hypcd
export DATA_PATH=/path/to/datasets PYTHONPATH=. EXP_ROOT=/tmp/case_study2
python test_flat_limit.py          # the flat version equals the zero-curvature limit
python build_store.py aid          # resized image store, also for nwpu
./run.sh GCD hyperbolic aid 1 0    # method, version, dataset, partition, GPU
```

Unset `EXP_ROOT` before `run.sh` to use the default output folder, `outputs/`. Set `USE_STORE=0` to read the original images instead of the store. Each run writes `final.json` and resumes from its last checkpoint if interrupted.

`test_original.py` checks that our training loop matches the published GCD, SimGCD and SelEx code. It needs local clones of those three repositories in `PUBLISHED_REPOS`.

## Sources

The code is adapted from [HypCD](https://github.com/Visual-AI/HypCD), commit `ffc895b7`, under the MIT licence in `hypcd/LICENSE`; its own guide is `hypcd/README_HypCD.md`. The heads and losses in `hypcd/original/` are copied from the GCD, SimGCD and SelEx repositories. Each file names its source commit, and their MIT licences are in the same folder.
