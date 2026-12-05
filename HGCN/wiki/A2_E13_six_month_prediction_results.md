# E13: Six-month MoCA score prediction

[Wiki home](index.md) | [Fixed protocol](A2_E12_14_execution_protocol.md)

Status: completed exploratory observed analysis. Date: 2026-12-04 12:14 CST.

## Main findings

Alpha combined-input MAE was 2.11. Its paired change against linear MoCA prediction was -0.00 points [-0.30, +0.32].
Theta combined-input MAE was 2.17. Its paired change against linear MoCA prediction was +0.05 points [-0.28, +0.42].

See the [follow-up overview](A2_E12_14_results_summary.md) for cross-method comparisons and their limits.

## Purpose

Predict six-month MoCA from one-month graphs. Compare graph features, one-month MoCA alone, and their combination.

We retained the original five patient folds and frozen baseline encoders. All evaluation patients stayed outside encoder training and validation.
Each patient supplied one outer-fold prediction per procedure. Selection used inner three-fold training predictions only.

Classification selection ranked pooled inner balanced accuracy, then AUC and macro-F1. Regression selection ranked pooled inner MAE, then RMSE.
Scalers, PCA, target normalization, and kernel normalization used each fitting split only.
The shared reference calls Yash's unchanged helper. Its M3 median uses outer-training distances during inner selection.

The sweep recomputes that median inside each inner split. An M3 difference therefore also includes this stricter normalization.

## Results

![Results](A2_E13_six_month_prediction_results.png)

BA means balanced accuracy. MAE measures average absolute error in MoCA points. Lower MAE and higher BA are better.
The intervals resample patients within target class. They condition on saved predictions and exclude training-seed and earlier selection uncertainty.

| Task | Band | Input | Features | Method | Procedure | N | BA | 95% patient interval | AUC | MAE | R² | Spearman |
|---|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|
| moca6m | Alpha | hgcn | all | M3 | shared | 52 | 50.3% | 44.4%–58.0% | 0.611 | 2.680 | -0.028 | 0.217 |
| moca6m | Alpha | hgcn | all | M3 | sweep | 52 | 50.3% | 44.4%–58.0% | 0.601 | 2.678 | -0.028 | 0.191 |
| moca6m | Alpha | plus_moca | all | M3 | sweep | 52 | 75.3% | 63.2%–87.5% | 0.861 | 2.115 | 0.347 | 0.624 |
| moca6m | Alpha | hgcn | all | M1 | shared | 52 | 46.9% | 35.4%–59.0% | 0.578 | 2.939 | -0.090 | 0.214 |
| moca6m | Alpha | hgcn | all | M1 | sweep | 52 | 48.6% | 35.4%–62.2% | 0.559 | 2.921 | -0.048 | 0.162 |
| moca6m | Alpha | plus_moca | all | M1 | sweep | 52 | 76.0% | 62.5%–88.2% | 0.793 | 2.305 | 0.273 | 0.567 |
| moca6m | Alpha | hgcn | all | M4 | shared | 52 | 62.2% | 48.6%–76.0% | 0.653 | 3.056 | -0.210 | 0.146 |
| moca6m | Alpha | hgcn | all | M4 | sweep | 52 | 52.8% | 40.6%–66.3% | 0.585 | 2.997 | -0.130 | 0.097 |
| moca6m | Alpha | plus_moca | all | M4 | sweep | 52 | 54.5% | 42.4%–68.8% | 0.599 | 2.956 | -0.100 | 0.145 |
| moca6m | Alpha | hgcn | all | M2 | shared | 52 | 47.2% | 43.1%–50.0% | 0.549 | 2.722 | -0.052 | 0.267 |
| moca6m | Alpha | hgcn | all | M2 | sweep | 52 | 49.0% | 41.7%–56.6% | 0.542 | 2.784 | -0.142 | 0.258 |
| moca6m | Alpha | plus_moca | all | M2 | sweep | 52 | 53.8% | 43.1%–64.6% | 0.616 | 2.676 | -0.013 | 0.314 |
| moca6m | Theta | hgcn | all | M3 | shared | 52 | 47.2% | 43.1%–50.0% | 0.398 | 2.903 | -0.159 | -0.014 |
| moca6m | Theta | hgcn | all | M3 | sweep | 52 | 47.2% | 43.1%–50.0% | 0.345 | 2.914 | -0.157 | -0.083 |
| moca6m | Theta | plus_moca | all | M3 | sweep | 52 | 75.7% | 62.8%–88.2% | 0.799 | 2.170 | 0.349 | 0.586 |
| moca6m | Theta | hgcn | all | M1 | shared | 52 | 42.4% | 31.9%–53.1% | 0.384 | 3.130 | -0.116 | 0.027 |
| moca6m | Theta | hgcn | all | M1 | sweep | 52 | 54.2% | 42.4%–66.3% | 0.432 | 2.971 | -0.062 | -0.004 |
| moca6m | Theta | plus_moca | all | M1 | sweep | 52 | 80.2% | 68.0%–91.3% | 0.887 | 2.110 | 0.330 | 0.696 |
| moca6m | Theta | hgcn | all | M4 | shared | 52 | 46.9% | 35.4%–59.4% | 0.545 | 3.300 | -0.315 | -0.004 |
| moca6m | Theta | hgcn | all | M4 | sweep | 52 | 48.3% | 37.5%–60.1% | 0.519 | 2.873 | -0.013 | 0.110 |
| moca6m | Theta | plus_moca | all | M4 | sweep | 52 | 45.1% | 35.1%–56.6% | 0.583 | 2.960 | -0.033 | 0.135 |
| moca6m | Theta | hgcn | all | M2 | shared | 52 | 48.6% | 45.8%–50.0% | 0.554 | 2.722 | -0.097 | 0.217 |
| moca6m | Theta | hgcn | all | M2 | sweep | 52 | 48.6% | 45.8%–50.0% | 0.491 | 2.731 | -0.102 | 0.183 |
| moca6m | Theta | plus_moca | all | M2 | sweep | 52 | 48.6% | 45.8%–50.0% | 0.602 | 2.639 | -0.027 | 0.299 |
| moca6m | clinical | moca | all | M3 | sweep | 52 | 77.1% | 64.6%–89.2% | 0.845 | 2.150 | 0.316 | 0.585 |
| moca6m | clinical | moca | all | M1 | sweep | 52 | 83.3% | 71.2%–94.1% | 0.830 | 2.150 | 0.350 | 0.574 |
| moca6m | clinical | moca | all | M4 | sweep | 52 | 80.6% | 68.1%–91.3% | 0.855 | 2.135 | 0.373 | 0.600 |
| moca6m | clinical | moca | all | M2 | sweep | 52 | 70.8% | 58.0%–83.3% | 0.799 | 2.226 | 0.257 | 0.555 |
| moca6m | clinical | moca | all | carry | reference | 52 | 76.4% | 63.9%–88.2% | 0.855 | 2.250 | 0.384 | 0.605 |
| moca6m | clinical | moca | all | linear | reference | 52 | 80.6% | 68.1%–91.3% | 0.843 | 2.117 | 0.388 | 0.592 |
| moca6m | clinical | moca | all | mean | reference | 52 | 50.0% | 50.0%–50.0% | 0.422 | 2.946 | -0.034 | -0.138 |
| moca6m | Alpha | hgcn | training_selected | selector | sweep | 52 | 47.6% | 40.3%–55.2% | 0.590 | 2.871 | -0.186 | 0.218 |
| moca6m | Alpha | plus_moca | training_selected | selector | sweep | 52 | 75.3% | 63.2%–87.5% | 0.861 | 2.115 | 0.347 | 0.624 |
| moca6m | Theta | hgcn | training_selected | selector | sweep | 52 | 47.2% | 43.1%–50.0% | 0.470 | 2.805 | -0.136 | 0.147 |
| moca6m | Theta | plus_moca | training_selected | selector | sweep | 52 | 75.7% | 62.8%–88.2% | 0.799 | 2.170 | 0.349 | 0.586 |
| moca6m | clinical | moca | training_selected | selector | sweep | 52 | 70.8% | 58.0%–83.3% | 0.799 | 2.226 | 0.257 | 0.555 |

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

Local outputs: `HGCN/results/aim2_extended/E13/`.
The folder contains every inner candidate, outer-fold selection, prediction, patient role, warning, and timing.
The manifest fixes source, configuration, input, and dependency fingerprints. Patient-level outputs remain ignored by Git.
[Aggregate metrics](../results/aim2_extended/E13/summary.csv) and [paired changes](../results/aim2_extended/E13/paired_differences.csv) support this report.