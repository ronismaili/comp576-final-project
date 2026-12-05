# E8: Embedding dimensions

[Wiki home](index.md) | [Experiment plan](A2_E1_10_experiment_plan.md)

Status: completed exploratory comparison.
Date: 2026-12-03 02:29 CST.

## Main findings

Alpha: `dim2` had the highest observed primary score, **69.1% balanced accuracy**.
The declared `dim2` reference reached 69.1%.

Theta: `dim4` had the highest observed primary score, **53.0% balanced accuracy**.
The declared `dim2` reference reached 51.2%.
The paired change was +1.7 percentage points (95% interval: -10.5 to +12.9).

Some paired intervals exclude zero. These exploratory intervals do not correct for selecting among variants.
They do not establish a confirmed improvement across the expanded experiment family.

## What we tested

We compared 2, 4, and 8 intrinsic dimensions at fixed curvature -1.
These models store 3, 5, and 9 coordinates per region. Every radii classifier still receives 90 features.
Learned curvature and 16 dimensions remain untested.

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

![Balanced accuracy by band](A2_E8_embedding_dimensions_results.png)

| Band | Variant | Classifier | Balanced accuracy | 95% interval | ROC-AUC | Macro-F1 | Sensitivity | Specificity |
|---|---|---|---:|---|---:|---:|---:|---:|
| Alpha | dim2 | hgb | 69.1% | 57.6%–80.3% | 0.738 | 0.692 | 62.1% | 76.2% |
| Alpha | dim2 | lr | 52.2% | 40.6%–64.0% | 0.518 | 0.522 | 44.8% | 59.5% |
| Alpha | dim4 | hgb | 49.8% | 38.7%–61.3% | 0.511 | 0.497 | 44.8% | 54.8% |
| Alpha | dim4 | lr | 41.7% | 30.7%–53.5% | 0.411 | 0.417 | 31.0% | 52.4% |
| Alpha | dim8 | hgb | 58.7% | 47.0%–70.2% | 0.640 | 0.587 | 48.3% | 69.0% |
| Alpha | dim8 | lr | 43.4% | 31.8%–55.1% | 0.457 | 0.435 | 34.5% | 52.4% |
| Theta | dim2 | hgb | 51.2% | 40.2%–62.4% | 0.429 | 0.506 | 31.0% | 71.4% |
| Theta | dim2 | lr | 49.8% | 38.1%–61.5% | 0.471 | 0.497 | 44.8% | 54.8% |
| Theta | dim4 | hgb | 53.0% | 42.0%–64.1% | 0.500 | 0.526 | 34.5% | 71.4% |
| Theta | dim4 | lr | 49.4% | 38.1%–61.0% | 0.420 | 0.492 | 34.5% | 64.3% |
| Theta | dim8 | hgb | 52.8% | 41.2%–64.5% | 0.475 | 0.528 | 41.4% | 64.3% |
| Theta | dim8 | lr | 47.0% | 35.3%–59.1% | 0.461 | 0.469 | 34.5% | 59.5% |

## Paired changes

Differences use the first declared variant as the reference. Intervals resample the same patients in both arms.
These intervals condition on saved predictions. They do not include all model-training uncertainty.

| Band | Variant | Classifier | BA change, percentage points | 95% interval |
|---|---|---|---:|---|
| Alpha | dim4 | hgb | -19.3 | [-32.7, -6.0] |
| Alpha | dim8 | hgb | -10.5 | [-23.2, +3.3] |
| Alpha | dim4 | lr | -10.5 | [-22.2, +0.7] |
| Alpha | dim8 | lr | -8.7 | [-21.5, +3.4] |
| Theta | dim4 | hgb | +1.7 | [-10.5, +12.9] |
| Theta | dim8 | hgb | +1.6 | [-14.3, +16.3] |
| Theta | dim4 | lr | -0.4 | [-12.2, +10.7] |
| Theta | dim8 | lr | -2.8 | [-15.1, +8.9] |

## Site results

| Band | Variant | Classifier | JHU BA | UTH BA |
|---|---|---|---:|---:|
| Alpha | dim2 | hgb | 63.2% | 79.1% |
| Alpha | dim2 | lr | 50.0% | 55.4% |
| Alpha | dim4 | hgb | 60.5% | 28.3% |
| Alpha | dim4 | lr | 47.4% | 31.1% |
| Alpha | dim8 | hgb | 63.2% | 49.8% |
| Alpha | dim8 | lr | 52.6% | 28.9% |
| Theta | dim2 | hgb | 50.0% | 49.1% |
| Theta | dim2 | lr | 50.0% | 45.4% |
| Theta | dim4 | hgb | 44.7% | 61.3% |
| Theta | dim4 | lr | 47.4% | 49.8% |
| Theta | dim8 | hgb | 52.6% | 52.6% |
| Theta | dim8 | lr | 44.7% | 47.6% |

## Limits

All variants used one training seed. These comparisons do not establish reliable cognitive prediction or an optimal configuration.
We previously inspected this population. New results remain exploratory and need independent replication.

No permutation test ran for this expanded family. The largest observed score must not become a claim of confirmed improvement.
Link-prediction pretraining stayed label-free. Inner classifier analysis, if added later, must account for the frozen encoder training scope.

This experiment did not use the global Aim 1 sweep winner. Its settings could reflect the outer evaluation population.
The active Aim 1 sweep and shared prepared inputs remained unchanged.

## Checks

- All 30 fold jobs passed integrity and patient-role checks.
- Each procedure produced one outer-fold prediction for each of the 71 patients.
- An independent audit recomputed balanced accuracy, ROC-AUC, macro-F1, sensitivity, and specificity.
- The source, input, and configuration fingerprints stayed unchanged.
- All 32 unit tests passed before the full runs. They include label-isolation and training-gradient checks.

## Saved evidence

Local outputs: `HGCN/results/encoder_studies/E8/`.
[Aggregate metrics](../results/encoder_studies/E8/summary.csv), [paired differences](../results/encoder_studies/E8/paired_differences.csv), and per-fold integrity records support this report.
The manifest records code, input, configuration, dependency versions, and baseline-checkpoint fingerprints.
Private patient features, labels, predictions, and model files remain outside Git.
