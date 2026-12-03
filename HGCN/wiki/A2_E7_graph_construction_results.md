# E7: Graph weights and density

[Wiki home](index.md) | [Experiment plan](A2_E1_10_experiment_plan.md)

Status: completed exploratory comparison.
Date: 2026-12-03 01:44 CST.

## Main findings

Alpha: `weighted05` had the highest observed primary score, **70.9% balanced accuracy**.
The declared `binary05` reference reached 69.1%.
The paired change was +1.7 percentage points (95% interval: -12.1 to +15.8).

Theta: `binary20` had the highest observed primary score, **64.5% balanced accuracy**.
The declared `binary05` reference reached 51.2%.
The paired change was +13.3 percentage points (95% interval: -2.5 to +28.4).

All paired intervals include zero. This experiment does not establish an improvement.

## What we tested

We compared binary 5% graphs, weighted 5% graphs, binary 10% graphs, and binary 20% graphs.
The retained edge counts were 200, 200, 400, and 801. Weighted and binary 5% graphs used identical edge support.

PLV weights changed message aggregation. Link-prediction targets remained binary edge presence.
Each density defined its own link-prediction targets. Their validation scores are not a shared-pair Aim 1 comparison.

## Evaluation

Both bands used the same 71 first-visit VCI patients: 42 normal and 29 impaired.
The target was a one-month MoCA score below 26. The five outer patient folds stayed unchanged.
Every outer evaluation patient stayed outside encoder training, encoder checkpoint selection, and classifier fitting.

Link-prediction pretraining used the original baseline settings, including a 500-epoch maximum and validation-based early stopping.
VCI and MCI training graphs followed the existing fold assignments. MCI supplied no cognitive labels.
We reused the original two-dimensional baseline checkpoints where the comparison called for identical settings.

Each classifier used a fixed threshold of 0.5. No classifier search used outer evaluation results.

The primary classifier was the earlier shallow gradient-boosting model on 90 radii.
A standardized logistic classifier with C = 1 provided a secondary comparison.
The classifiers used fixed settings. They did not select an encoder variant.

## Results

![Balanced accuracy by band](A2_E7_graph_construction_results.png)

| Band | Variant | Classifier | Balanced accuracy | 95% interval | ROC-AUC | Macro-F1 | Sensitivity | Specificity |
|---|---|---|---:|---|---:|---:|---:|---:|
| Alpha | binary05 | hgb | 69.1% | 57.6%–80.3% | 0.738 | 0.692 | 62.1% | 76.2% |
| Alpha | binary05 | lr | 52.2% | 40.6%–64.0% | 0.518 | 0.522 | 44.8% | 59.5% |
| Alpha | binary10 | hgb | 55.3% | 44.7%–66.3% | 0.603 | 0.548 | 34.5% | 76.2% |
| Alpha | binary10 | lr | 55.2% | 43.7%–66.9% | 0.632 | 0.552 | 41.4% | 69.0% |
| Alpha | binary20 | hgb | 63.4% | 52.3%–74.0% | 0.684 | 0.636 | 48.3% | 78.6% |
| Alpha | binary20 | lr | 60.4% | 48.7%–72.0% | 0.668 | 0.604 | 51.7% | 69.0% |
| Alpha | weighted05 | hgb | 70.9% | 59.3%–81.5% | 0.769 | 0.709 | 65.5% | 76.2% |
| Alpha | weighted05 | lr | 48.1% | 36.9%–60.1% | 0.489 | 0.480 | 41.4% | 54.8% |
| Theta | binary05 | hgb | 51.2% | 40.2%–62.4% | 0.429 | 0.506 | 31.0% | 71.4% |
| Theta | binary05 | lr | 49.8% | 38.1%–61.5% | 0.471 | 0.497 | 44.8% | 54.8% |
| Theta | binary10 | hgb | 49.3% | 37.2%–61.2% | 0.524 | 0.493 | 41.4% | 57.1% |
| Theta | binary10 | lr | 50.9% | 38.8%–62.5% | 0.528 | 0.503 | 51.7% | 50.0% |
| Theta | binary20 | hgb | 64.5% | 53.0%–75.6% | 0.644 | 0.646 | 55.2% | 73.8% |
| Theta | binary20 | lr | 58.0% | 45.8%–69.1% | 0.521 | 0.580 | 51.7% | 64.3% |
| Theta | weighted05 | hgb | 46.5% | 35.3%–57.7% | 0.458 | 0.462 | 31.0% | 61.9% |
| Theta | weighted05 | lr | 46.3% | 34.7%–57.6% | 0.466 | 0.464 | 37.9% | 54.8% |

## Paired changes

Differences use the first declared variant as the reference. Intervals resample the same patients in both arms.
These intervals condition on saved predictions. They do not include all model-training uncertainty.

| Band | Variant | Classifier | BA change, percentage points | 95% interval |
|---|---|---|---:|---|
| Alpha | weighted05 | hgb | +1.7 | [-12.1, +15.8] |
| Alpha | binary20 | hgb | -5.7 | [-20.6, +10.3] |
| Alpha | binary10 | hgb | -13.8 | [-28.5, +1.1] |
| Alpha | weighted05 | lr | -4.1 | [-14.0, +5.2] |
| Alpha | binary20 | lr | +8.2 | [-6.9, +24.0] |
| Alpha | binary10 | lr | +3.0 | [-12.2, +18.3] |
| Theta | weighted05 | hgb | -4.8 | [-17.5, +7.6] |
| Theta | binary20 | hgb | +13.3 | [-2.5, +28.4] |
| Theta | binary10 | hgb | -2.0 | [-17.7, +13.7] |
| Theta | weighted05 | lr | -3.4 | [-13.4, +6.1] |
| Theta | binary20 | lr | +8.2 | [-6.9, +22.7] |
| Theta | binary10 | lr | +1.1 | [-13.8, +15.8] |

## Site results

| Band | Variant | Classifier | JHU BA | UTH BA |
|---|---|---|---:|---:|
| Alpha | binary05 | hgb | 63.2% | 79.1% |
| Alpha | binary05 | lr | 50.0% | 55.4% |
| Alpha | binary10 | hgb | 57.9% | 49.1% |
| Alpha | binary10 | lr | 60.5% | 44.8% |
| Alpha | binary20 | hgb | 63.2% | 55.7% |
| Alpha | binary20 | lr | 57.9% | 59.1% |
| Alpha | weighted05 | hgb | 76.3% | 62.0% |
| Alpha | weighted05 | lr | 47.4% | 48.3% |
| Theta | binary05 | hgb | 50.0% | 49.1% |
| Theta | binary05 | lr | 50.0% | 45.4% |
| Theta | binary10 | hgb | 55.3% | 35.4% |
| Theta | binary10 | lr | 57.9% | 38.9% |
| Theta | binary20 | hgb | 63.2% | 52.8% |
| Theta | binary20 | lr | 60.5% | 44.1% |
| Theta | weighted05 | hgb | 47.4% | 37.0% |
| Theta | weighted05 | lr | 44.7% | 42.6% |

## Limits

All variants used one training seed. These comparisons do not establish reliable cognitive prediction or an optimal configuration.
We previously inspected this population. New results remain exploratory and need independent replication.

No permutation test ran for this expanded family. The largest observed score must not become a claim of confirmed improvement.
Link-prediction pretraining stayed label-free. Inner classifier analysis, if added later, must account for the frozen encoder training scope.

This experiment did not use the global Aim 1 sweep winner. Its settings could reflect the outer evaluation population.
The active Aim 1 sweep and shared prepared inputs remained unchanged.

## Checks

- All 40 fold jobs passed integrity and patient-role checks.
- Each procedure produced one outer-fold prediction for each of the 71 patients.
- An independent audit recomputed balanced accuracy, ROC-AUC, macro-F1, sensitivity, and specificity.
- The source, input, and configuration fingerprints stayed unchanged.
- All 32 unit tests passed before the full runs. They include label-isolation and training-gradient checks.
- A real restart skipped all 40 completed jobs. Their saved files remained unchanged.

## Saved evidence

Local outputs: `HGCN/results/encoder_studies/E7/`.
[Aggregate metrics](../results/encoder_studies/E7/summary.csv), [paired differences](../results/encoder_studies/E7/paired_differences.csv), and per-fold integrity records support this report.
The manifest records code, input, configuration, dependency versions, and baseline-checkpoint fingerprints.
Private patient features, labels, predictions, and model files remain outside Git.
