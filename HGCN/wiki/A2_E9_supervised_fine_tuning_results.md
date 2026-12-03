# E9: Supervised fine-tuning

[Wiki home](index.md) | [Experiment plan](A2_E1_10_experiment_plan.md)

Status: completed exploratory comparison.
Date: 2026-12-03 02:31 CST.

## Main findings

Alpha: `scratch` had the highest observed primary score, **52.3% balanced accuracy**.
The declared `frozen` reference reached 52.2%.
The paired change was +0.1 percentage points (95% interval: -16.3 to +15.9).

Theta: `fine_tuned_last` had the highest observed primary score, **49.2% balanced accuracy**.
The declared `frozen` reference reached 49.1%.
The paired change was +0.0 percentage points (95% interval: -14.9 to +14.4).

All paired intervals include zero. This experiment does not establish an improvement.

## What we tested

We compared a frozen pretrained encoder, final-layer fine-tuning, and a small encoder trained from scratch.
All arms used the same linear head on 90 ordered regional radii.
Each arm fitted its initial feature scaler on outer-training patients. Dropout stayed disabled for this supervised comparison.

Training used 100 fixed epochs. No outer labels selected settings or checkpoints.
Only the final encoder layer could change in the fine-tuning arm. The scratch arm trained both encoder layers.

We did not test an auxiliary link-prediction loss or supervised learning-rate search.

## Evaluation

Both bands used the same 71 first-visit VCI patients: 42 normal and 29 impaired.
The target was a one-month MoCA score below 26. The five outer patient folds stayed unchanged.
Every outer evaluation patient stayed outside encoder training, encoder checkpoint selection, and classifier fitting.

Link-prediction pretraining used the original baseline settings, including a 500-epoch maximum and validation-based early stopping.
VCI and MCI training graphs followed the existing fold assignments. MCI supplied no cognitive labels.
We reused the original two-dimensional baseline checkpoints where the comparison called for identical settings.

Each classifier used a fixed threshold of 0.5. No classifier search used outer evaluation results.

## Results

![Balanced accuracy by band](A2_E9_supervised_fine_tuning_results.png)

| Band | Variant | Classifier | Balanced accuracy | 95% interval | ROC-AUC | Macro-F1 | Sensitivity | Specificity |
|---|---|---|---:|---|---:|---:|---:|---:|
| Alpha | fine_tuned_last | neural_radii | 46.0% | 34.3%–57.1% | 0.481 | 0.436 | 58.6% | 33.3% |
| Alpha | frozen | neural_radii | 52.2% | 40.6%–64.1% | 0.481 | 0.522 | 44.8% | 59.5% |
| Alpha | scratch | neural_radii | 52.3% | 41.2%–63.4% | 0.524 | 0.522 | 37.9% | 66.7% |
| Theta | fine_tuned_last | neural_radii | 49.2% | 39.4%–58.1% | 0.485 | 0.410 | 79.3% | 19.0% |
| Theta | frozen | neural_radii | 49.1% | 37.3%–61.3% | 0.502 | 0.488 | 48.3% | 50.0% |
| Theta | scratch | neural_radii | 48.6% | 36.8%–60.3% | 0.433 | 0.485 | 44.8% | 52.4% |

## Paired changes

Differences use the first declared variant as the reference. Intervals resample the same patients in both arms.
These intervals condition on saved predictions. They do not include all model-training uncertainty.

| Band | Variant | Classifier | BA change, percentage points | 95% interval |
|---|---|---|---:|---|
| Alpha | fine_tuned_last | neural_radii | -6.2 | [-22.0, +10.1] |
| Alpha | scratch | neural_radii | +0.1 | [-16.3, +15.9] |
| Theta | fine_tuned_last | neural_radii | +0.0 | [-14.9, +14.4] |
| Theta | scratch | neural_radii | -0.5 | [-18.8, +17.1] |

## Site results

| Band | Variant | Classifier | JHU BA | UTH BA |
|---|---|---|---:|---:|
| Alpha | fine_tuned_last | neural_radii | 44.7% | 47.4% |
| Alpha | frozen | neural_radii | 47.4% | 57.6% |
| Alpha | scratch | neural_radii | 52.6% | 52.6% |
| Theta | fine_tuned_last | neural_radii | 50.0% | 48.7% |
| Theta | frozen | neural_radii | 52.6% | 38.3% |
| Theta | scratch | neural_radii | 50.0% | 46.1% |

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
- The audit compared saved weights. Frozen encoders stayed unchanged, and fine-tuning preserved the earlier encoder layer.

## Saved evidence

Local outputs: `HGCN/results/encoder_studies/E9/`.
[Aggregate metrics](../results/encoder_studies/E9/summary.csv), [paired differences](../results/encoder_studies/E9/paired_differences.csv), and per-fold integrity records support this report.
The manifest records code, input, configuration, dependency versions, and baseline-checkpoint fingerprints.
Private patient features, labels, predictions, and model files remain outside Git.
