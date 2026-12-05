# E12: Classifier parameter sweep

[Wiki home](index.md) | [Fixed protocol](A2_E12_14_execution_protocol.md)

Status: completed exploratory observed analysis. Date: 2026-12-04 12:14 CST.

## Main findings

The Alpha training-only HGCN selector reached 52.3% BA, with a patient interval of 40.6%–64.0%.
The Theta training-only HGCN selector reached 49.1% BA, with a patient interval of 37.5%–60.7%.

See the [follow-up overview](A2_E12_14_results_summary.md) for cross-method comparisons and their limits.

## Purpose

Test whether training-only classifier tuning improves one-month cognitive classification beyond the shared original methods and matched controls.

We retained the original five patient folds and frozen baseline encoders. All evaluation patients stayed outside encoder training and validation.
Each patient supplied one outer-fold prediction per procedure. Selection used inner three-fold training predictions only.

Classification selection ranked pooled inner balanced accuracy, then AUC and macro-F1. Regression selection ranked pooled inner MAE, then RMSE.
Scalers, PCA, target normalization, and kernel normalization used each fitting split only.
The shared reference calls Yash's unchanged helper. Its M3 median uses outer-training distances during inner selection.

The sweep recomputes that median inside each inner split. An M3 difference therefore also includes this stricter normalization.

## Results

![Results](A2_E12_classifier_sweep_results.png)

BA means balanced accuracy. MAE measures average absolute error in MoCA points. Lower MAE and higher BA are better.
The intervals resample patients within target class. They condition on saved predictions and exclude training-seed and earlier selection uncertainty.

| Task | Band | Input | Features | Method | Procedure | N | BA | 95% patient interval | AUC | MAE | R² | Spearman |
|---|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|
| current | Alpha | hgcn | all | M3 | shared | 71 | 52.3% | 40.6%–64.0% | 0.484 | — | — | — |
| current | Alpha | hgcn | all | M3 | sweep | 71 | 47.5% | 35.9%–59.3% | 0.508 | — | — | — |
| current | Alpha | hgcn | all | M1 | shared | 71 | 54.7% | 43.7%–65.8% | 0.637 | — | — | — |
| current | Alpha | hgcn | all | M1 | sweep | 71 | 57.6% | 46.6%–68.6% | 0.622 | — | — | — |
| current | Alpha | hgcn | all | M4 | shared | 71 | 48.7% | 36.9%–60.8% | 0.469 | — | — | — |
| current | Alpha | hgcn | all | M4 | sweep | 71 | 53.4% | 41.7%–65.6% | 0.569 | — | — | — |
| current | Alpha | hgcn | all | M2 | shared | 71 | 50.3% | 38.7%–62.0% | 0.527 | — | — | — |
| current | Alpha | hgcn | all | M2 | sweep | 71 | 53.4% | 41.5%–64.9% | 0.527 | — | — | — |
| current | Alpha | raw | all | M1 | shared | 71 | 55.2% | 44.2%–66.9% | 0.668 | — | — | — |
| current | Alpha | raw | all | M1 | sweep | 71 | 57.5% | 45.8%–69.1% | 0.644 | — | — | — |
| current | Alpha | raw | all | M2 | shared | 71 | 51.1% | 40.0%–62.1% | 0.624 | — | — | — |
| current | Alpha | raw | all | M2 | sweep | 71 | 56.0% | 45.9%–66.9% | 0.588 | — | — | — |
| current | Alpha | degree | all | M1 | shared | 71 | 54.6% | 43.0%–66.1% | 0.607 | — | — | — |
| current | Alpha | degree | all | M1 | sweep | 71 | 54.4% | 42.8%–66.6% | 0.573 | — | — | — |
| current | Alpha | degree | all | M2 | shared | 71 | 45.3% | 33.7%–56.3% | 0.500 | — | — | — |
| current | Alpha | degree | all | M2 | sweep | 71 | 47.4% | 35.6%–59.1% | 0.498 | — | — | — |
| current | Theta | hgcn | all | M3 | shared | 71 | 52.9% | 41.7%–63.3% | 0.500 | — | — | — |
| current | Theta | hgcn | all | M3 | sweep | 71 | 48.6% | 36.8%–60.3% | 0.479 | — | — | — |
| current | Theta | hgcn | all | M1 | shared | 71 | 52.4% | 41.4%–63.4% | 0.443 | — | — | — |
| current | Theta | hgcn | all | M1 | sweep | 71 | 49.4% | 37.7%–60.5% | 0.436 | — | — | — |
| current | Theta | hgcn | all | M4 | shared | 71 | 51.1% | 39.7%–62.8% | 0.502 | — | — | — |
| current | Theta | hgcn | all | M4 | sweep | 71 | 53.4% | 41.7%–64.5% | 0.567 | — | — | — |
| current | Theta | hgcn | all | M2 | shared | 71 | 46.5% | 35.4%–57.6% | 0.510 | — | — | — |
| current | Theta | hgcn | all | M2 | sweep | 71 | 48.8% | 37.6%–59.8% | 0.468 | — | — | — |
| current | Theta | raw | all | M1 | shared | 71 | 62.8% | 51.8%–73.9% | 0.563 | — | — | — |
| current | Theta | raw | all | M1 | sweep | 71 | 60.9% | 49.3%–71.9% | 0.552 | — | — | — |
| current | Theta | raw | all | M2 | shared | 71 | 65.0% | 53.9%–75.5% | 0.589 | — | — | — |
| current | Theta | raw | all | M2 | sweep | 71 | 65.0% | 53.9%–75.5% | 0.589 | — | — | — |
| current | Theta | degree | all | M1 | shared | 71 | 39.0% | 29.6%–48.4% | 0.365 | — | — | — |
| current | Theta | degree | all | M1 | sweep | 71 | 44.7% | 34.3%–55.9% | 0.384 | — | — | — |
| current | Theta | degree | all | M2 | shared | 71 | 48.8% | 37.2%–60.3% | 0.502 | — | — | — |
| current | Theta | degree | all | M2 | sweep | 71 | 50.3% | 38.1%–61.5% | 0.495 | — | — | — |
| current | Alpha | hgcn | training_selected | selector | sweep | 71 | 52.3% | 40.6%–64.0% | 0.558 | — | — | — |
| current | Theta | hgcn | training_selected | selector | sweep | 71 | 49.1% | 37.5%–60.7% | 0.494 | — | — | — |

## Interpretation rules

A training selector chooses the method inside each outer training fold. Its reported score is not the largest outer score across methods.
The study population already informed earlier experiments. These results remain exploratory, even with training-only classifier selection.
Frozen features make inner classifier selection conditional on the outer-fold encoder. We did not retrain encoders inside each inner split.

We ran no new permutation tests for this expanded search. Existing fixed-method p-values do not validate newly tuned procedures.
Paired intervals describe fixed saved procedures. They do not correct the expanded family or the earlier E1-E11 exploration.
Results concern the two known sites. Transfer to another hospital remains untested.

The six-month subset contains 52 patients, including 16 impaired patients. One-month classification uses 71 patients, including 29 impaired patients.
Six-month graph inputs use visit 1 only. The shared impairment rule compares predicted scores with 25.5 and true scores with 26.
Carry-forward class decisions use the observed one-month score cutoff of 26, matching Yash's reference.
The combined-input M3 kernel adds absolute one-month MoCA differences divided by training SD to normalized graph distances.

M1, M2, and M4 append the one-month score as one additional feature. These combined inputs extend Yash's original graph-only task.

Subnetwork features use Yash's unchanged Baker mapping: eight overlapping networks, 52 distinct regions, and 38 unassigned regions.
The SN map follows the supplementary region list. The unresolved main-text versus supplement discrepancy remains unchanged.
Subnetwork means contain eight radii and 16 tangent values. Subnetwork regions contain 52 radii and 104 tangent values.

Subnetwork distance definitions match Yash's helper. They compare corresponding regions between patients.

## Validation

All saved folds and inner candidates passed their integrity and patient-role checks.
Independent replays reproduced outer predictions and selected inner searches.
The restart check reused completed work without changing saved jobs.
All 51 tests passed.

## Saved evidence

Local outputs: `HGCN/results/aim2_extended/E12/`.
The folder contains every inner candidate, outer-fold selection, prediction, patient role, warning, and timing.
The manifest fixes source, configuration, input, and dependency fingerprints. Patient-level outputs remain ignored by Git.
[Aggregate metrics](../results/aim2_extended/E12/summary.csv) and [paired changes](../results/aim2_extended/E12/paired_differences.csv) support this report.