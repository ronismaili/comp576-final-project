# E19: HGCN and FHNN under the same cfg36 protocol

[Wiki home](index.md) | [Experiment consolidation](00_experiment_consolidation.md)

Status: completed fresh encoder training, observed predictions, 1,000 shuffles per encoder, and audits.
Date: 2026-12-06 01:21 CST.

## What this comparison answers

We transferred Yash’s Alpha cfg36 settings to both native encoder architectures.
We trained fresh HGCN and FHNN models in the same local software environment.
The downstream population, folds, region features, ridge procedure, cutoff, and evaluation rules are identical.

This is a controlled comparison under FHNN-selected settings. It is not an equal-budget search for each architecture’s best settings.
An initial float32 HGCN attempt failed the numerical manifold check before any clinical evaluation.
We preserved that failed attempt and use float64 for both encoders in the controlled run.
The original FHNN checkpoints and cached embeddings are absent locally. Its archived result is a separate reference, not a replayed checkpoint.

## Matched protocol

| Item | Setting shared by both encoders |
|---|---|
| Data | Same Alpha PLV graphs, 90 AAL regions, 200 binary edges, identity node features |
| Encoder populations | Same VCI/MCI recording assignments and patient-level train/validation/test partitions |
| Edge split | 170 visible training edges, 10 validation edges, 20 test edges and fixed non-edges per graph |
| Model size | Hidden width 128, two layers, two intrinsic output dimensions, curvature −1, ReLU activation family |
| Optimizer and loss | Riemannian Adam, learning rate 0.005, weight decay 0.001 on permitted weights, shared margin loss 0.25 |
| Decoder | Shared FHNN squared-Lorentz-chord quantity and learned Fermi–Dirac parameters, initialized r = 1 and t = 0.5 |
| Training | Seed zero, float64, batches of 64 graphs, five negatives per positive, per-tensor gradient clip 1 |
| Selection | Same mean validation ROC-AUC/AP rule, maximum 500 epochs, minimum 100, patience 50 |
| Clinical graph | Full first-visit graph, including all 200 edges |
| Clinical readout | Same Lorentz log-map feature helper, 52 functional regions, 104 tangent features |
| Clinical model | M4: StandardScaler then Ridge. Penalty from 0.1, 1, 10, 100 by inner three-fold MAE |
| Target and decision | Predict six-month score. True impairment below 26, predicted impairment below 25.5 |
| Clinical evaluation | Same 52 patients, 16 impaired. Five outer folds, pooled predictions |
| Inference | 2,000 class-stratified patient bootstraps. 1,000 within-site score shuffles, seeds 10000–10999 |
| Correction family | Refit M3, M1, M4, and M2 for each shuffle. Match Holm correction over four models within each encoder |

The native encoder operations differ. FHNN uses Lorentz linear layers and normalized Lorentz aggregation.
HGCN uses tangent-map transformations and aggregation. Their activation placements follow their native architecture definitions.
Equal hidden width does not make their trainable parameter counts identical.

### Differences from our earlier HGCN runs

Earlier regional studies used the original hidden-width-24 baseline and historical or new encoder seeds.
This experiment uses width 128 and cfg36 training settings for both architectures, with seed zero only.
Earlier HGCN used a geodesic-squared link decoder. Here both encoders use the FHNN distance quantity to isolate the encoder comparison.
The clinical geometry remains hyperbolic geodesic geometry. The link-decoder distance change does not replace the clinical log map.

## Six-month M4 clinical metrics

| Metric | Fresh HGCN [95% interval] | Fresh FHNN [95% interval] | Archived FHNN point estimate |
|---|---|---|---|
| Balanced accuracy | 0.562 [0.424, 0.705] | 0.594 [0.458, 0.733] | 0.729 |
| ROC-AUC | 0.608 [0.436, 0.766] | 0.630 [0.460, 0.792] | 0.759 |
| F1, impaired | 0.387 [0.167, 0.595] | 0.438 [0.222, 0.629] | 0.625 |
| Macro-F1 | 0.563 [0.419, 0.707] | 0.594 [0.458, 0.729] | 0.729 |
| Sensitivity | 0.375 [0.125, 0.625] | 0.438 [0.188, 0.688] | 0.625 |
| Specificity | 0.750 [0.611, 0.889] | 0.750 [0.611, 0.889] | 0.833 |
| PPV | 0.400 [0.188, 0.625] | 0.438 [0.250, 0.647] | 0.625 |
| NPV | 0.730 [0.649, 0.824] | 0.750 [0.667, 0.844] | 0.833 |
| Accuracy | 0.635 [0.500, 0.750] | 0.654 [0.538, 0.769] | 0.769 |
| MAE, MoCA points | 2.923 [2.176, 3.726] | 2.919 [2.203, 3.729] | 2.608 |
| R² | -0.087 [-0.449, 0.114] | -0.046 [-0.414, 0.124] | 0.094 |
| Spearman | 0.267 [-0.005, 0.508] | 0.199 [-0.072, 0.436] | 0.438 |

## Matched four-model inference

| Encoder | Model | BA | MAE | Raw BA p | Holm p, four models |
|---|---|---:|---:|---:|---:|
| HGCN | M3 | 50.0% | 2.594 | 0.6484 | 1.0000 |
| HGCN | M1 | 50.0% | 3.121 | 0.5874 | 1.0000 |
| HGCN | M4 | 56.2% | 2.923 | 0.2617 | 1.0000 |
| HGCN | M2 | 50.0% | 2.651 | 0.5704 | 1.0000 |
| FHNN | M3 | 50.0% | 2.538 | 0.6553 | 1.0000 |
| FHNN | M1 | 57.6% | 2.834 | 0.1768 | 0.5395 |
| FHNN | M4 | 59.4% | 2.919 | 0.1349 | 0.5395 |
| FHNN | M2 | 44.4% | 2.770 | 0.9800 | 1.0000 |

The Holm family matches the four model types in Yash’s task-specific report. It does not correct the full earlier adaptive search.
M4 is the target of this comparison. We do not select a new headline procedure from these four outer scores.
The label-shuffle tests assess association under the declared within-site scheme. They do not test whether one encoder significantly outperforms the other.

## Paired HGCN-minus-FHNN comparison

Balanced-accuracy difference: -3.12 percentage points, paired 95% interval [-15.28, +9.03].
MAE difference: +0.004 points, paired 95% interval [-0.304, +0.303].
Positive BA favors HGCN. Negative MAE favors HGCN. These intervals condition on the saved fits.

## Site results

| Encoder | Site | Patients | Impaired | TN | FP | FN | TP | BA | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HGCN | JHU | 32 | 12 | 13 | 7 | 6 | 6 | 57.5% | 0.662 |
| HGCN | UTH | 20 | 4 | 14 | 2 | 4 | 0 | 43.8% | 0.141 |
| FHNN | JHU | 32 | 12 | 13 | 7 | 5 | 7 | 61.7% | 0.671 |
| FHNN | UTH | 20 | 4 | 14 | 2 | 4 | 0 | 43.8% | 0.281 |

Mixed-site patient folds do not test transfer to a new hospital. UTH contains only four impaired patients in this task.

## Aim 1 encoder metrics

These values average per-graph metrics across all 257 held-out test graphs, matching panel B of Yash’s figure.
Whiskers use 2,000 graph resamples. Clinical intervals instead resample patients.

| Encoder | ROC-AUC | AP | Sensitivity | Specificity | Precision | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| HGCN | 0.957 | 0.958 | 0.725 | 0.967 | 0.958 | 0.820 | 0.846 |
| FHNN | 0.960 | 0.957 | 0.742 | 0.965 | 0.956 | 0.831 | 0.853 |

## Comparison figure

![Controlled cfg36 comparison](A2_E19_matched_cfg36_results.png)

## Interpretation limits

The same patients informed earlier experiments. The feature/model choice and the original cfg36 selection followed earlier result inspection.
This run preserves that protocol for comparison. It does not create an independent clinical validation sample.
A common FHNN-selected setting can favor FHNN. A claim about each architecture’s best attainable performance requires comparable architecture-specific tuning.
A single shared encoder seed does not establish training stability.

The archived report used older PyTorch and scikit-learn versions. Fresh training can differ from its archived score despite matched settings.
The new comparison uses one current environment for both methods. The source manifest records all package versions.
Inner classifier tuning conditions on frozen outer-fold encoders, as in the original protocol.

## Evidence and reproduction

Audits checked held-out edges, patient separation, saved checkpoints, observed prediction replay, and one full permutation replay per encoder.
Private predictions, labels, and embeddings remain under ignored `HGCN/results/matched_cfg36/`.
The original HGCN and FHNN files remain unchanged.

- [Config](../config/A2_E19_matched_cfg36.yaml)
- [Runner](../scripts/A2_E19_matched_cfg36.py)
- [Matched clinical metrics](../results/matched_cfg36/clinical_metrics.csv)
- [Inference](../results/matched_cfg36/permutation_summary.csv)
- [Site results](../results/matched_cfg36/clinical_by_site.csv)
- [Aim 1 metrics](../results/matched_cfg36/aim1_metrics.csv)
- [Yash’s concise report](../../VCI_FHNN/deep_learning_wiki/wiki/final-model/final-model-report-concise.md)

```bash
uv run python HGCN/scripts/A2_E19_matched_cfg36.py status
uv run python HGCN/scripts/A2_E19_matched_cfg36.py start
```
