# Case Study 1: multispectral, SAR and AID experiments

These experiments compare four classification heads on frozen features: cosine with score scale 1, cosine with a tuned scale, flat distance, and hyperbolic distance. Flat distance is the matched control: the hyperbolic head in the limit of zero curvature.

## Main results

Test top-1 (%). NWPU-RESISC45 and multispectral use five data splits and 95% bootstrap intervals. AID and SAR use ten splits and paired t intervals, at 95% for AID and 97.5% for SAR. Every split has three training seeds.

| Data | Condition | Cosine, scale 1 | Cosine, tuned | Flat | Hyperbolic | Hyperbolic − flat |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| NWPU, RGB | Full | 76.63 | 88.87 | 88.84 | 88.72 | −0.12 [−0.21, −0.02] |
| NWPU, RGB | 42 per class | 69.85 | 77.49 | 77.71 | 77.60 | −0.12 [−0.22, −0.03] |
| NWPU, RGB | Long tail | 37.67 | 68.97 | 69.81 | 69.90 | +0.09 [+0.06, +0.11] |
| AID, RGB | Full | 87.34 | 92.13 | 92.27 | 92.24 | −0.03 [−0.15, +0.10] |
| AID, RGB | 42 per class | 80.38 | 84.87 | 85.01 | 84.93 | −0.08 [−0.25, +0.09] |
| AID, RGB | Long tail | 53.62 | 74.84 | 75.54 | 75.52 | −0.02 [−0.12, +0.08] |
| EuroSAT, multispectral | Full | 98.39 | 98.66 | 98.58 | 98.60 | +0.02 [−0.01, +0.07] |
| EuroSAT, multispectral | 42 per class | 94.07 | 94.74 | 94.74 | 94.74 | 0.00 [−0.03, +0.03] |
| EuroSAT, multispectral | Long tail | 81.30 | 92.06 | 92.48 | 92.44 | −0.04 [−0.06, −0.02] |
| EuroSAT, SAR | Full | 67.69 | 72.19 | 72.43 | 72.55 | +0.13 [+0.01, +0.24] |
| EuroSAT, SAR | 42 per class | 52.63 | 53.79 | 55.80 | 55.72 | −0.07 [−0.19, +0.04] |
| EuroSAT, SAR | Long tail | 27.96 | 41.10 | 39.32 | 39.67 | +0.35 [+0.25, +0.45] |

The long tail has a 50:1 imbalance, except on AID, where it is 16.5:1 because the smallest class has 132 training images.

## Further checks on RGB data

These use settings carried over from the original NWPU experiments, with cosine at scale 1, so only the hyperbolic minus flat differences are interpreted. Top-1 (%), five splits, 95% bootstrap intervals.

| Experiment | Flat | Hyperbolic | Hyperbolic − flat |
| --- | ---: | ---: | --- |
| AID, 20% training | 83.62 | 83.73 | +0.10 [+0.09, +0.12] |
| AID, 50% training | 90.02 | 90.05 | +0.03 [+0.01, +0.05] |
| Train AID, test NWPU | 80.98 | 81.02 | +0.04 [+0.02, +0.05] |
| Train NWPU, test AID | 86.65 | 86.63 | −0.02 [−0.04, 0.00] |

In zero-shot recognition on RSSDIVCS, the difference in accuracy on unseen classes ranges from −0.02 to +0.30 points over six settings. Results are in `results/visual/`, `results/transfer/` and `results/semantic/`, which also holds the generalized zero-shot results.

## Folders

| Folder | Content |
| --- | --- |
| `E5_eurosat/` | First EuroSAT comparison. Only cosine has a tuned scale. |
| `E5b_scale_followup/` | Every head has a tuned scale. Source of the NWPU and multispectral rows above. |
| `E5c_E8_confirm/` | Ten-split SAR (`sar`) and AID (`aid`) experiments. Source of those rows above. |
| `E2_dimensionless_radius/` | How curved the 75 trained NWPU heads are, and what changes when the hyperbolic distance is replaced by the flat one. |

`summary.csv` holds the averages, `selected_by_split.csv` the setting chosen in each split, and `validation_grid.csv` the validation accuracy of every setting.

## Protocol

- **Splits:** stratified, 60% training, 20% validation, 20% test.
- **Training:** 128-dimensional heads, AdamW with learning rate 0.001, batch size 512, 30 epochs, cosine schedule.
- **Features:** frozen ViT-B/16 for NWPU and AID. For EuroSAT, a frozen ResNet-50 per sensor, pretrained on SSL4EO-S12.
- **Selection:** best validation top-1, averaged over seeds, within each split. Test accuracy is read afterwards.
- **Search for NWPU and multispectral:** 6 candidates for tuned cosine, 25 for flat and 60 for hyperbolic.
- **Search for AID and SAR:** 96 candidates for every tuned head. The ranges are in `src/case_study1_confirm.py`.

## Limits

- The scale sweep for the distance heads was added after the first EuroSAT results had been seen.
- `E5b_scale_followup/` also has SAR rows from five splits, which suggested hyperbolic gains of 0.60 points with 42 images per class and 0.40 with a long tail. The ten-split experiment, with a protocol fixed in advance, confirmed only the long-tail gain.
- On SAR long tail, the best cosine scale was the largest one tested in eight of ten splits, so the lead of tuned cosine may be underestimated.
- Splits redraw the same images. The intervals show stability on a dataset, not generality across datasets.

## Reproduce

Set `REVISION_DATA` to a folder for EuroSAT weights, features and runs. Put the two SSL4EO-S12 MoCo ResNet-50 checkpoints named in `src/eurosat_features.py` in `$REVISION_DATA/eurosat/weights/`. The NWPU and AID features come from `src.features` and `src.multidataset_features`.

```bash
python -m src.eurosat_features ms  /path/to/EuroSAT_MS  0     # last argument: GPU
python -m src.eurosat_features sar /path/to/EuroSAT_SAR 0

python -m src.eurosat_case_study check --gpu 0
for s in ms sar; do python -m src.eurosat_case_study train --sensor $s --gpu 0; done
python -m src.eurosat_case_study summarize
for s in nwpu ms sar; do python -m src.eurosat_case_study train --sensor $s --fair --gpu 0; done
python -m src.eurosat_case_study summarize --fair

python -m src.case_study1_confirm train sar --gpu 0
python -m src.case_study1_confirm train aid --gpu 0
python -m src.case_study1_confirm summarize

python -m src.dimensionless_radius    # needs the heads trained by `python -m src.extensions ablation`

# further checks
python -m src.multidataset_features --dataset aid --root /path/to/AID
python -m src.multidataset_features --dataset rssdivcs --root /path/to/RSSDIVCS
python -m src.visual_case_study --dataset aid
python -m src.visual_case_study --dataset nwpu
python -m src.domain_transfer
for p in 52 43 61; do python -m src.semantic_case_study --root /path/to/RSSDIVCS --protocol $p; done
```
