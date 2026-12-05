# E14: Functional subnetwork readouts

[Wiki home](index.md) | [Fixed protocol](A2_E12_14_execution_protocol.md)

Status: completed exploratory observed analysis. Date: 2026-12-04 12:14 CST.

## Main findings

current, Alpha: the feature-mode selector reached 52.8% BA.
current, Theta: the feature-mode selector reached 49.4% BA.
moca6m, Alpha: the feature-mode selector reached 47.6% BA and 2.95 MAE.
moca6m, Theta: the feature-mode selector reached 47.2% BA and 2.90 MAE.

See the [follow-up overview](A2_E12_14_results_summary.md) for cross-method comparisons and their limits.

## Purpose

Test whether eight functional-network means or 52 selected regions improve the full-region readout on either target.

We retained the original five patient folds and frozen baseline encoders. All evaluation patients stayed outside encoder training and validation.
Each patient supplied one outer-fold prediction per procedure. Selection used inner three-fold training predictions only.

Classification selection ranked pooled inner balanced accuracy, then AUC and macro-F1. Regression selection ranked pooled inner MAE, then RMSE.
Scalers, PCA, target normalization, and kernel normalization used each fitting split only.
The shared reference calls Yash's unchanged helper. Its M3 median uses outer-training distances during inner selection.

The sweep recomputes that median inside each inner split. An M3 difference therefore also includes this stricter normalization.

## Results

![Results](A2_E14_functional_subnetworks_results.png)

BA means balanced accuracy. MAE measures average absolute error in MoCA points. Lower MAE and higher BA are better.
The intervals resample patients within target class. They condition on saved predictions and exclude training-seed and earlier selection uncertainty.

| Task | Band | Input | Features | Method | Procedure | N | BA | 95% patient interval | AUC | MAE | R² | Spearman |
|---|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|
| current | Alpha | hgcn | subnet_means | M3 | shared | 71 | 43.6% | 32.2%–54.6% | 0.479 | — | — | — |
| current | Alpha | hgcn | subnet_means | M3 | sweep | 71 | 45.0% | 33.9%–57.2% | 0.447 | — | — | — |
| current | Alpha | hgcn | subnet_means | M1 | shared | 71 | 51.1% | 39.6%–62.9% | 0.549 | — | — | — |
| current | Alpha | hgcn | subnet_means | M1 | sweep | 71 | 54.6% | 43.4%–66.6% | 0.551 | — | — | — |
| current | Alpha | hgcn | subnet_means | M4 | shared | 71 | 41.1% | 29.4%–52.7% | 0.411 | — | — | — |
| current | Alpha | hgcn | subnet_means | M4 | sweep | 71 | 46.8% | 34.7%–58.7% | 0.456 | — | — | — |
| current | Alpha | hgcn | subnet_means | M2 | shared | 71 | 49.3% | 37.5%–60.9% | 0.477 | — | — | — |
| current | Alpha | hgcn | subnet_means | M2 | sweep | 71 | 47.1% | 36.0%–57.7% | 0.388 | — | — | — |
| current | Alpha | hgcn | subnet_regions | M3 | shared | 71 | 55.9% | 44.9%–67.7% | 0.544 | — | — | — |
| current | Alpha | hgcn | subnet_regions | M3 | sweep | 71 | 50.5% | 38.9%–63.3% | 0.511 | — | — | — |
| current | Alpha | hgcn | subnet_regions | M1 | shared | 71 | 51.6% | 39.9%–63.8% | 0.603 | — | — | — |
| current | Alpha | hgcn | subnet_regions | M1 | sweep | 71 | 55.1% | 42.8%–66.9% | 0.617 | — | — | — |
| current | Alpha | hgcn | subnet_regions | M4 | shared | 71 | 54.7% | 43.1%–65.7% | 0.496 | — | — | — |
| current | Alpha | hgcn | subnet_regions | M4 | sweep | 71 | 48.7% | 37.2%–60.4% | 0.497 | — | — | — |
| current | Alpha | hgcn | subnet_regions | M2 | shared | 71 | 53.1% | 42.6%–63.5% | 0.547 | — | — | — |
| current | Alpha | hgcn | subnet_regions | M2 | sweep | 71 | 55.3% | 44.3%–66.2% | 0.556 | — | — | — |
| current | Theta | hgcn | subnet_means | M3 | shared | 71 | 52.8% | 41.3%–64.0% | 0.457 | — | — | — |
| current | Theta | hgcn | subnet_means | M3 | sweep | 71 | 44.8% | 33.5%–55.8% | 0.470 | — | — | — |
| current | Theta | hgcn | subnet_means | M1 | shared | 71 | 45.2% | 33.4%–56.7% | 0.412 | — | — | — |
| current | Theta | hgcn | subnet_means | M1 | sweep | 71 | 40.0% | 28.9%–51.6% | 0.385 | — | — | — |
| current | Theta | hgcn | subnet_means | M4 | shared | 71 | 47.9% | 36.3%–59.9% | 0.465 | — | — | — |
| current | Theta | hgcn | subnet_means | M4 | sweep | 71 | 46.8% | 35.1%–58.8% | 0.471 | — | — | — |
| current | Theta | hgcn | subnet_means | M2 | shared | 71 | 51.5% | 39.3%–63.7% | 0.479 | — | — | — |
| current | Theta | hgcn | subnet_means | M2 | sweep | 71 | 45.4% | 34.9%–55.9% | 0.434 | — | — | — |
| current | Theta | hgcn | subnet_regions | M3 | shared | 71 | 47.8% | 36.8%–59.5% | 0.456 | — | — | — |
| current | Theta | hgcn | subnet_regions | M3 | sweep | 71 | 47.2% | 35.5%–58.8% | 0.493 | — | — | — |
| current | Theta | hgcn | subnet_regions | M1 | shared | 71 | 49.4% | 37.8%–61.0% | 0.447 | — | — | — |
| current | Theta | hgcn | subnet_regions | M1 | sweep | 71 | 49.4% | 38.3%–61.0% | 0.447 | — | — | — |
| current | Theta | hgcn | subnet_regions | M4 | shared | 71 | 45.3% | 34.2%–56.3% | 0.468 | — | — | — |
| current | Theta | hgcn | subnet_regions | M4 | sweep | 71 | 46.3% | 34.7%–58.0% | 0.467 | — | — | — |
| current | Theta | hgcn | subnet_regions | M2 | shared | 71 | 48.9% | 37.2%–60.4% | 0.489 | — | — | — |
| current | Theta | hgcn | subnet_regions | M2 | sweep | 71 | 51.4% | 41.5%–61.7% | 0.489 | — | — | — |
| moca6m | Alpha | hgcn | subnet_means | M3 | shared | 52 | 47.2% | 43.1%–50.0% | 0.632 | 2.660 | -0.052 | 0.207 |
| moca6m | Alpha | hgcn | subnet_means | M3 | sweep | 52 | 47.2% | 43.1%–50.0% | 0.616 | 2.657 | -0.062 | 0.190 |
| moca6m | Alpha | hgcn | subnet_means | M1 | shared | 52 | 64.6% | 52.1%–77.1% | 0.692 | 2.631 | 0.082 | 0.276 |
| moca6m | Alpha | hgcn | subnet_means | M1 | sweep | 52 | 49.3% | 40.3%–59.7% | 0.628 | 2.913 | -0.043 | 0.112 |
| moca6m | Alpha | hgcn | subnet_means | M4 | shared | 52 | 52.8% | 40.6%–65.3% | 0.549 | 3.149 | -0.216 | -0.006 |
| moca6m | Alpha | hgcn | subnet_means | M4 | sweep | 52 | 52.4% | 42.0%–64.6% | 0.505 | 3.158 | -0.263 | -0.075 |
| moca6m | Alpha | hgcn | subnet_means | M2 | shared | 52 | 50.3% | 44.4%–58.0% | 0.366 | 2.800 | -0.142 | -0.043 |
| moca6m | Alpha | hgcn | subnet_means | M2 | sweep | 52 | 52.1% | 44.4%–62.5% | 0.358 | 2.979 | -0.316 | -0.087 |
| moca6m | Alpha | hgcn | subnet_regions | M3 | shared | 52 | 50.3% | 44.4%–58.0% | 0.639 | 2.655 | -0.032 | 0.223 |
| moca6m | Alpha | hgcn | subnet_regions | M3 | sweep | 52 | 52.1% | 43.4%–61.8% | 0.606 | 2.686 | -0.063 | 0.160 |
| moca6m | Alpha | hgcn | subnet_regions | M1 | shared | 52 | 53.1% | 40.3%–67.0% | 0.623 | 2.823 | -0.045 | 0.300 |
| moca6m | Alpha | hgcn | subnet_regions | M1 | sweep | 52 | 48.6% | 36.5%–61.8% | 0.569 | 2.963 | -0.064 | 0.168 |
| moca6m | Alpha | hgcn | subnet_regions | M4 | shared | 52 | 68.4% | 54.9%–82.3% | 0.748 | 2.905 | -0.145 | 0.242 |
| moca6m | Alpha | hgcn | subnet_regions | M4 | sweep | 52 | 46.9% | 36.1%–59.4% | 0.569 | 2.996 | -0.146 | 0.143 |
| moca6m | Alpha | hgcn | subnet_regions | M2 | shared | 52 | 50.7% | 41.7%–61.1% | 0.542 | 2.756 | -0.087 | 0.200 |
| moca6m | Alpha | hgcn | subnet_regions | M2 | sweep | 52 | 50.7% | 41.7%–61.1% | 0.568 | 2.743 | -0.100 | 0.163 |
| moca6m | Theta | hgcn | subnet_means | M3 | shared | 52 | 50.0% | 50.0%–50.0% | 0.427 | 2.876 | -0.137 | 0.002 |
| moca6m | Theta | hgcn | subnet_means | M3 | sweep | 52 | 48.6% | 45.8%–50.0% | 0.368 | 2.849 | -0.127 | -0.069 |
| moca6m | Theta | hgcn | subnet_means | M1 | shared | 52 | 52.1% | 38.5%–66.0% | 0.418 | 3.600 | -0.525 | -0.125 |
| moca6m | Theta | hgcn | subnet_means | M1 | sweep | 52 | 44.1% | 32.3%–57.0% | 0.398 | 3.123 | -0.137 | -0.126 |
| moca6m | Theta | hgcn | subnet_means | M4 | shared | 52 | 56.9% | 46.2%–69.1% | 0.517 | 2.968 | -0.051 | -0.087 |
| moca6m | Theta | hgcn | subnet_means | M4 | sweep | 52 | 50.3% | 44.4%–58.0% | 0.431 | 3.012 | -0.068 | -0.157 |
| moca6m | Theta | hgcn | subnet_means | M2 | shared | 52 | 50.0% | 50.0%–50.0% | 0.448 | 2.747 | -0.135 | -0.062 |
| moca6m | Theta | hgcn | subnet_means | M2 | sweep | 52 | 50.0% | 50.0%–50.0% | 0.450 | 2.733 | -0.118 | -0.077 |
| moca6m | Theta | hgcn | subnet_regions | M3 | shared | 52 | 45.8% | 40.3%–50.0% | 0.403 | 2.985 | -0.182 | -0.030 |
| moca6m | Theta | hgcn | subnet_regions | M3 | sweep | 52 | 45.8% | 40.3%–50.0% | 0.339 | 3.053 | -0.198 | -0.129 |
| moca6m | Theta | hgcn | subnet_regions | M1 | shared | 52 | 46.9% | 35.4%–59.0% | 0.446 | 3.087 | -0.139 | -0.036 |
| moca6m | Theta | hgcn | subnet_regions | M1 | sweep | 52 | 51.4% | 39.6%–63.9% | 0.410 | 2.974 | -0.078 | -0.049 |
| moca6m | Theta | hgcn | subnet_regions | M4 | shared | 52 | 51.4% | 39.6%–64.6% | 0.479 | 3.261 | -0.201 | -0.030 |
| moca6m | Theta | hgcn | subnet_regions | M4 | sweep | 52 | 46.2% | 38.9%–54.9% | 0.436 | 3.119 | -0.091 | -0.066 |
| moca6m | Theta | hgcn | subnet_regions | M2 | shared | 52 | 50.0% | 50.0%–50.0% | 0.446 | 2.807 | -0.148 | 0.042 |
| moca6m | Theta | hgcn | subnet_regions | M2 | sweep | 52 | 48.6% | 45.8%–50.0% | 0.335 | 2.894 | -0.166 | -0.091 |
| current | Alpha | hgcn | training_selected | selector | sweep | 71 | 52.8% | 41.1%–64.5% | 0.536 | — | — | — |
| current | Theta | hgcn | training_selected | selector | sweep | 71 | 49.4% | 38.1%–60.6% | 0.454 | — | — | — |
| moca6m | Alpha | hgcn | training_selected | selector | sweep | 52 | 47.6% | 40.3%–55.2% | 0.453 | 2.946 | -0.319 | -0.008 |
| moca6m | Theta | hgcn | training_selected | selector | sweep | 52 | 47.2% | 43.1%–50.0% | 0.462 | 2.896 | -0.115 | 0.029 |

## Full regions versus subnetworks

These rows compare matching model families and tuning procedures. Full-region references come from E12 and E13.
The chart above focuses on M4 and the training-only selector. The tables retain every method.

| Task | Band | Model | Procedure | Full BA | Mean BA | Regional BA | Full MAE | Mean MAE | Regional MAE |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| current | Alpha | M3 | shared | 52.3% | 43.6% | 55.9% | — | — | — |
| current | Alpha | M3 | sweep | 47.5% | 45.0% | 50.5% | — | — | — |
| current | Alpha | M1 | shared | 54.7% | 51.1% | 51.6% | — | — | — |
| current | Alpha | M1 | sweep | 57.6% | 54.6% | 55.1% | — | — | — |
| current | Alpha | M4 | shared | 48.7% | 41.1% | 54.7% | — | — | — |
| current | Alpha | M4 | sweep | 53.4% | 46.8% | 48.7% | — | — | — |
| current | Alpha | M2 | shared | 50.3% | 49.3% | 53.1% | — | — | — |
| current | Alpha | M2 | sweep | 53.4% | 47.1% | 55.3% | — | — | — |
| current | Theta | M3 | shared | 52.9% | 52.8% | 47.8% | — | — | — |
| current | Theta | M3 | sweep | 48.6% | 44.8% | 47.2% | — | — | — |
| current | Theta | M1 | shared | 52.4% | 45.2% | 49.4% | — | — | — |
| current | Theta | M1 | sweep | 49.4% | 40.0% | 49.4% | — | — | — |
| current | Theta | M4 | shared | 51.1% | 47.9% | 45.3% | — | — | — |
| current | Theta | M4 | sweep | 53.4% | 46.8% | 46.3% | — | — | — |
| current | Theta | M2 | shared | 46.5% | 51.5% | 48.9% | — | — | — |
| current | Theta | M2 | sweep | 48.8% | 45.4% | 51.4% | — | — | — |
| moca6m | Alpha | M3 | shared | 50.3% | 47.2% | 50.3% | 2.68 | 2.66 | 2.65 |
| moca6m | Alpha | M3 | sweep | 50.3% | 47.2% | 52.1% | 2.68 | 2.66 | 2.69 |
| moca6m | Alpha | M1 | shared | 46.9% | 64.6% | 53.1% | 2.94 | 2.63 | 2.82 |
| moca6m | Alpha | M1 | sweep | 48.6% | 49.3% | 48.6% | 2.92 | 2.91 | 2.96 |
| moca6m | Alpha | M4 | shared | 62.2% | 52.8% | 68.4% | 3.06 | 3.15 | 2.91 |
| moca6m | Alpha | M4 | sweep | 52.8% | 52.4% | 46.9% | 3.00 | 3.16 | 3.00 |
| moca6m | Alpha | M2 | shared | 47.2% | 50.3% | 50.7% | 2.72 | 2.80 | 2.76 |
| moca6m | Alpha | M2 | sweep | 49.0% | 52.1% | 50.7% | 2.78 | 2.98 | 2.74 |
| moca6m | Theta | M3 | shared | 47.2% | 50.0% | 45.8% | 2.90 | 2.88 | 2.98 |
| moca6m | Theta | M3 | sweep | 47.2% | 48.6% | 45.8% | 2.91 | 2.85 | 3.05 |
| moca6m | Theta | M1 | shared | 42.4% | 52.1% | 46.9% | 3.13 | 3.60 | 3.09 |
| moca6m | Theta | M1 | sweep | 54.2% | 44.1% | 51.4% | 2.97 | 3.12 | 2.97 |
| moca6m | Theta | M4 | shared | 46.9% | 56.9% | 51.4% | 3.30 | 2.97 | 3.26 |
| moca6m | Theta | M4 | sweep | 48.3% | 50.3% | 46.2% | 2.87 | 3.01 | 3.12 |
| moca6m | Theta | M2 | shared | 48.6% | 50.0% | 50.0% | 2.72 | 2.75 | 2.81 |
| moca6m | Theta | M2 | sweep | 48.6% | 50.0% | 48.6% | 2.73 | 2.73 | 2.89 |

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

Local outputs: `HGCN/results/aim2_extended/E14/`.
The folder contains every inner candidate, outer-fold selection, prediction, patient role, warning, and timing.
The manifest fixes source, configuration, input, and dependency fingerprints. Patient-level outputs remain ignored by Git.
[Aggregate metrics](../results/aim2_extended/E14/summary.csv) and [paired changes](../results/aim2_extended/E14/paired_differences.csv) support this report.