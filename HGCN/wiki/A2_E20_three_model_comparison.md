# Matched GCN comparison with HGCN and reported FHNN

[Poster text](A2_E20_poster_sections.md) | [Fixed protocol](A2_E20_matched_gcn_protocol.md) | [Consolidated record](00_experiment_consolidation.md)

Status: completed training, 1,000 within-site permutations, independent replay, and a real restart. Date: 2026-12-06.

## Main team comparison

Yash’s original FHNN results remain the reported reference. The new GCN run matches the current HGCN evaluation.
All methods use the same clinical population, patient folds, 52 functional regions, 104 clinical features, and ridge procedure.
Reported FHNN uses float32 and older software. GCN and HGCN use the same current float64 environment.

| Method | Aim 1 ROC-AUC | Aim 1 AP | Six-month balanced accuracy | Six-month ROC-AUC | MAE, MoCA points |
|---|---:|---:|---:|---:|---:|
| FHNN, original reported | 0.961 | 0.959 | 72.9% | 0.759 | 2.608 |
| HGCN | 0.957 | 0.958 | 56.3% | 0.608 | 2.923 |
| GCN | 0.954 | 0.951 | 60.8% | 0.696 | 2.779 |

## What the new GCN run matches

| Item | Shared rule |
|---|---|
| Inputs | Alpha band, 90 regions, top 200 binary connections, identity node features |
| Encoder and edge roles | Same patient train/validation/test assignments and identical fixed edge pairs |
| Capacity | Two layers, hidden width 128, two free embedding coordinates per region |
| Training | Same cfg36 values, seed zero, float64, Riemannian Adam, margin loss, and batch order |
| Decoder function | Learned Fermi–Dirac function, initial r 1 and t 0.5 |
| Geometry-specific distance | GCN uses squared Euclidean distance. Hyperbolic models use squared Lorentz chord distance |
| Clinical graph | Full first-visit graph, including all 200 edges |
| Functional regions | Same fixed union of 52 Baker-derived regions |
| Clinical features | 104 GCN coordinates or 104 hyperbolic tangent coordinates |
| Readout | Same scaler, ridge grid, inner three-fold MAE selection, target scaling, and impairment cutoffs |
| Clinical population | Same 52 patients, including 16 impaired patients |
| Inference | Same 2,000 patient bootstraps, 1,000 within-site score shuffles, and four-model Holm correction |

GCN uses 11,908 parameters, versus 12,165 for HGCN and 12,169 for FHNN under this counting rule.
Equal hidden width and free dimension therefore give similar capacity, not identical parameter counts.
The Euclidean decoder does not clip or change the node coordinates.
Euclidean raw coordinates replace hyperbolic tangent coordinates. Euclidean norms and regional distances supply M1/M2 and M3.

These settings transfer FHNN’s selected cfg36. They do not compare independently tuned optima for the three architectures.

## All clinical metrics

| Metric | Reported FHNN [95% interval] | HGCN [95% interval] | GCN [95% interval] |
|---|---|---|---|
| Balanced accuracy | 0.729 [0.590, 0.861] | 0.562 [0.424, 0.705] | 0.608 [0.469, 0.743] |
| ROC-AUC | 0.759 [0.602, 0.892] | 0.608 [0.436, 0.766] | 0.696 [0.533, 0.839] |
| F1, impaired | 0.625 [0.414, 0.800] | 0.387 [0.167, 0.595] | 0.452 [0.231, 0.645] |
| Macro-F1 | 0.729 [0.594, 0.853] | 0.563 [0.419, 0.707] | 0.609 [0.462, 0.747] |
| Sensitivity | 0.625 [0.375, 0.875] | 0.375 [0.125, 0.625] | 0.438 [0.188, 0.688] |
| Specificity | 0.833 [0.694, 0.944] | 0.750 [0.611, 0.889] | 0.778 [0.639, 0.890] |
| PPV | 0.625 [0.444, 0.846] | 0.400 [0.188, 0.625] | 0.467 [0.250, 0.688] |
| NPV | 0.833 [0.744, 0.933] | 0.730 [0.649, 0.824] | 0.757 [0.675, 0.848] |
| Accuracy | 0.769 [0.654, 0.885] | 0.635 [0.500, 0.750] | 0.673 [0.558, 0.788] |
| MAE, MoCA points | 2.608 [1.931, 3.377] | 2.923 [2.176, 3.726] | 2.779 [2.087, 3.547] |
| R² | 0.094 [-0.100, 0.266] | -0.087 [-0.449, 0.114] | -0.032 [-0.336, 0.151] |
| Spearman correlation | 0.438 [0.176, 0.651] | 0.267 [-0.005, 0.508] | 0.353 [0.074, 0.586] |

## Four-model inference

| Method | M4 adjusted permutation p |
|---|---:|
| FHNN | 0.0160 |
| HGCN | 1.0000 |
| GCN | 0.4356 |

These p-values test association within each method. They do not directly test whether one architecture outperforms another.
The original FHNN correction covers four models. It does not cover its broader post hoc model search.

GCN retains all four procedures in the correction family. M4 remains the fixed headline procedure.

| GCN procedure | BA | MAE | Raw p | Holm p |
|---|---:|---:|---:|---:|
| M3 | 48.6% | 2.639 | 0.8112 | 1.0000 |
| M1 | 59.4% | 3.067 | 0.1349 | 0.4356 |
| M4 | 60.8% | 2.779 | 0.1089 | 0.4356 |
| M2 | 48.6% | 2.639 | 0.7952 | 1.0000 |

## Shared environment check

This supplementary table uses fresh float64 models in one environment. It does not replace Yash’s original reported result.

| Fresh model | Balanced accuracy | ROC-AUC | MAE |
|---|---:|---:|---:|
| FHNN | 59.4% | 0.630 | 2.919 |
| HGCN | 56.3% | 0.608 | 2.923 |
| GCN | 60.8% | 0.696 | 2.779 |

Paired differences below compare GCN with the fresh models, using the same patients and bootstrap resamples.
The intervals condition on saved models. They do not cover training-seed variation or earlier model selection.

GCN minus fresh HGCN: BA +4.51 percentage points, interval [-8.33, +17.01].
MAE change -0.144, interval [-0.434, +0.154].

GCN minus fresh FHNN: BA +1.39 percentage points, interval [-12.50, +15.28].
MAE change -0.140, interval [-0.414, +0.130].

## Site results

| Method | Site | Patients | Impaired | TN | FP | FN | TP | BA | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FHNN | JHU | 32 | 12 | 14 | 6 | 2 | 10 | 76.7% | 0.792 |
| FHNN | UTH | 20 | 4 | 16 | 0 | 4 | 0 | 50.0% | 0.531 |
| HGCN | JHU | 32 | 12 | 13 | 7 | 6 | 6 | 57.5% | 0.662 |
| HGCN | UTH | 20 | 4 | 14 | 2 | 4 | 0 | 43.8% | 0.141 |
| GCN | JHU | 32 | 12 | 13 | 7 | 5 | 7 | 61.7% | 0.758 |
| GCN | UTH | 20 | 4 | 15 | 1 | 4 | 0 | 46.9% | 0.328 |

Mixed-site folds do not measure transfer to a new hospital. UTH has only four impaired patients in this task.

## Aim 1 metrics

Values average per-graph scores over the same 257 test recordings. Graph intervals do not include random-seed variation.

| Metric | Reported FHNN | HGCN | GCN |
|---|---:|---:|---:|
| ROC-AUC | 0.961 | 0.957 | 0.954 |
| Average precision | 0.959 | 0.958 | 0.951 |
| Sensitivity | 0.744 | 0.725 | 0.849 |
| Specificity | 0.966 | 0.967 | 0.931 |
| Precision | 0.958 | 0.958 | 0.927 |
| F1 score | 0.832 | 0.820 | 0.883 |
| Accuracy | 0.855 | 0.846 | 0.890 |

## Poster figures

![Aim 1 comparison](../figures/A1_E20_three_model_comparison.png)

[Aim 1 SVG](../figures/A1_E20_three_model_comparison.svg)

![Aim 2 comparison](../figures/A2_E20_three_model_comparison.png)

[Aim 2 SVG](../figures/A2_E20_three_model_comparison.svg)

![MoCA score prediction table](../figures/A2_E20_moca_score_table.png)

[Separate MoCA table SVG](../figures/A2_E20_moca_score_table.svg)

All seven Aim 1 metrics and all nine clinical classification metrics remain visible.
The separate table contains MAE, R², and Spearman correlation. Whiskers and brackets show 95% intervals.
Bar scores use a 0–100% scale. ROC-AUC and average precision are ranking scores.

## Evidence and limits

The new run saved five GCN encoders, 20 outer clinical fits, and 1,000 complete four-model permutation rounds.
The independent audit re-encoded all five checkpoints, replayed 10,280 test-pair scores, and recomputed clinical intervals and corrected p-values.
A real restart preserved the completed scientific files. The test suite passed 70 tests before this run completed.
Original FHNN, HGCN, and Euclidean results remain unchanged. Private patient records remain in ignored result folders.

The experiment uses one encoder seed and patients studied in earlier experiments. It is exploratory clinical evidence.
The original reported FHNN result uses older software and float32. It is not an exact shared-environment architecture comparison.
A comparison under one current environment appears separately above. No new tuning followed inspection of the GCN test results.

- [Fixed GCN config](../config/A2_E20_matched_gcn.yaml)
- [GCN runner](../scripts/A2_E20_matched_gcn.py)
- [Independent validator](../scripts/A2_E20_validate_matched_gcn.py)
- [Yash’s original report](../../VCI_FHNN/deep_learning_wiki/wiki/final-model/final-model-report-concise.md)
- [Earlier Euclidean results](../../euclidean_gcn/RESULTS.md)
- [GCN clinical aggregate](../results/matched_gcn_cfg36/clinical_metrics.csv)
- [GCN inference](../results/matched_gcn_cfg36/permutation_summary.csv)
- [GCN Aim 1 aggregate](../results/matched_gcn_cfg36/aim1_metrics.csv)
