# Aim 1: Delta-band baseline

[Wiki home](index.md)

Status: completed five-fold Delta baseline test.
Date: 2026-12-03 19:13 CST.

## Main finding

Delta HGCN reached **0.9540 ROC-AUC** and **0.9527 AP** on VCI test recordings.
The 95% patient-bootstrap ROC-AUC interval was [0.9464, 0.9613].
The group template remained stronger, with 0.9841 ROC-AUC and 0.9831 AP.

Delta had a slightly higher ROC-AUC point score than Alpha and Theta under the same common settings.
This one-seed comparison does not establish a reproducible band advantage. It does not evaluate cognitive classification.

## Question and fixed setup

Can the same HGCN baseline predict hidden connections in Delta graphs?
The source files define Delta as 2–4 Hz.
We reused the shared 257 recordings, 185 patients, region order, and five patient folds.
Each graph retained 200 binary connections. The edge-split rule reserved 10 validation and 20 test connections.
Every method scored the same 20 test connections and 20 sampled non-edges for each Delta test recording.

The encoder used two intrinsic dimensions, three stored coordinates, hidden width 24, and seed zero.
Training used the original common-baseline settings, with at most 500 epochs and validation-based checkpoint selection.
We selected all five checkpoints before test scoring. Delta did not receive a hyperparameter sweep.

Training and validation used the permitted VCI and MCI patients within each fold. VCI is the primary test population.

Delta preparation used isolated local outputs. The shared Alpha and Theta inputs and patient assignments stayed unchanged.

## Delta test results

| Population | Method | Recordings | Patients | ROC-AUC | AP |
|---|---|---:|---:|---:|---:|
| all | hgcn | 257 | 185 | 0.9594 | 0.9582 |
| all | template | 257 | 185 | 0.9891 | 0.9885 |
| all | CN | 257 | 185 | 0.9255 | 0.9188 |
| all | AA | 257 | 185 | 0.9275 | 0.9266 |
| VCI | hgcn | 151 | 79 | 0.9540 | 0.9527 |
| VCI | template | 151 | 79 | 0.9841 | 0.9831 |
| VCI | CN | 151 | 79 | 0.9230 | 0.9160 |
| VCI | AA | 151 | 79 | 0.9252 | 0.9244 |
| MCI | hgcn | 106 | 106 | 0.9672 | 0.9661 |
| MCI | template | 106 | 106 | 0.9963 | 0.9962 |
| MCI | CN | 106 | 106 | 0.9289 | 0.9229 |
| MCI | AA | 106 | 106 | 0.9307 | 0.9298 |

Scores average per-recording metrics. VCI is the primary evaluation population.
Template, common neighbors (CN), and Adamic-Adar (AA) provide simple reference methods.

## Common HGCN baseline across bands

| Band | VCI ROC-AUC | 95% patient interval | VCI AP |
|---|---:|---|---:|
| Alpha | 0.9456 | [0.9378, 0.9527] | 0.9473 |
| Theta | 0.9508 | [0.9443, 0.9577] | 0.9521 |
| Delta | 0.9540 | [0.9464, 0.9613] | 0.9527 |

This table compares the same common settings. Tuned Alpha and Theta scores belong to a separate comparison.
Patient assignments and edge-split rules match across bands. Retained connections and evaluated pairs depend on each band.
A higher score across bands can reflect a different prediction task. It does not establish better cognitive information.

## Limits and evidence

This is an exploratory one-seed frequency-band extension. Previously inspected patient partitions remain in use.
Patient-bootstrap intervals condition on the saved fits. They do not include training-seed variability.
This experiment predicts graph edges. It does not test Delta cognitive classification.

Local outputs: `HGCN/results/delta_band/`.
[Aggregate metrics](../results/delta_band/summary.csv), [paired reference differences](../results/delta_band/paired_differences.csv), and [band comparison](../results/delta_band/band_comparison.csv) support this report.
Patient-level inputs, predictions, and embeddings remain ignored by Git.

## Checks completed

- The audit reloaded all 257 raw Delta matrices and reproduced the retained 200-edge graphs.
- All five saved models reproduced their predictions and hyperbolic geometry.
- HGCN and the three references scored identical Delta pairs within each recording.
- Shared patient metadata and frozen source fingerprints stayed unchanged.
- A restart reused all five training checkpoints and reproduced the aggregate scores.
- All 45 HGCN regression tests passed.

Training the five models took approximately 5.0 minutes on this machine.
Each completed fold saved its checkpoint, history, and validation metrics.

## Run or inspect

```bash
uv run python HGCN/scripts/A1_05_delta_band.py status
uv run python HGCN/scripts/A1_05_delta_band.py run
```
