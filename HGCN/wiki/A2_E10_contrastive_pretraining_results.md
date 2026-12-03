# E10: Contrastive pretraining

[Wiki home](index.md) | [Experiment plan](A2_E1_10_experiment_plan.md)

Status: completed exploratory comparison.
Date: 2026-12-03 02:38 CST.

## Main findings

Alpha: `link_prediction` had the highest observed primary score, **69.1% balanced accuracy**.
The declared `link_prediction` reference reached 69.1%.

Theta: `link_prediction` had the highest observed primary score, **51.2% balanced accuracy**.
The declared `link_prediction` reference reached 51.2%.

Some paired intervals exclude zero. These exploratory intervals do not correct for selecting among variants.
They do not establish a confirmed improvement across the expanded experiment family.

The radii readout can omit angular information learned during contrastive pretraining.
The contrastive arm also changes visit sampling and training budget. This is not a comparison with equal computational cost.

## What we tested

We compared link-prediction pretraining, contrastive pretraining, and a random frozen encoder.
The downstream classifiers and graph inputs were identical across these three arms.
Two views each removed 10% of visible training edges. Region identities and all 90 nodes remained unchanged.

The contrastive head used ordered tangent coordinates, a 64-unit hidden layer, and 32 output coordinates.
A symmetric contrastive loss matched views of the same graph. Its temperature was 0.2.

Each epoch sampled one recording per training patient. Different visits of one patient never acted as negative pairs.
Contrastive pretraining used 100 fixed epochs and no clinical labels. We discarded the projection head before classification.

This adapts GraphCL ideas to HGCN. It is not a reproduction of GraphCL or PTGB.
The no-pretraining control kept random features frozen. E9 separately tested supervised training from scratch.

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

![Balanced accuracy by band](A2_E10_contrastive_pretraining_results.png)

| Band | Variant | Classifier | Balanced accuracy | 95% interval | ROC-AUC | Macro-F1 | Sensitivity | Specificity |
|---|---|---|---:|---|---:|---:|---:|---:|
| Alpha | contrastive | hgb | 45.2% | 34.0%–56.2% | 0.438 | 0.452 | 37.9% | 52.4% |
| Alpha | contrastive | lr | 41.7% | 30.2%–53.1% | 0.376 | 0.417 | 31.0% | 52.4% |
| Alpha | link_prediction | hgb | 69.1% | 57.6%–80.3% | 0.738 | 0.692 | 62.1% | 76.2% |
| Alpha | link_prediction | lr | 52.2% | 40.6%–64.0% | 0.518 | 0.522 | 44.8% | 59.5% |
| Alpha | random_frozen | hgb | 43.6% | 33.0%–55.1% | 0.481 | 0.432 | 27.6% | 59.5% |
| Alpha | random_frozen | lr | 44.6% | 33.0%–56.3% | 0.434 | 0.446 | 34.5% | 54.8% |
| Theta | contrastive | hgb | 41.1% | 29.9%–52.7% | 0.335 | 0.411 | 34.5% | 47.6% |
| Theta | contrastive | lr | 35.8% | 25.2%–46.8% | 0.269 | 0.358 | 31.0% | 40.5% |
| Theta | link_prediction | hgb | 51.2% | 40.2%–62.4% | 0.429 | 0.506 | 31.0% | 71.4% |
| Theta | link_prediction | lr | 49.8% | 38.1%–61.5% | 0.471 | 0.497 | 44.8% | 54.8% |
| Theta | random_frozen | hgb | 41.8% | 31.4%–53.4% | 0.404 | 0.413 | 24.1% | 59.5% |
| Theta | random_frozen | lr | 42.7% | 31.0%–54.4% | 0.370 | 0.421 | 44.8% | 40.5% |

## Paired changes

Differences use the first declared variant as the reference. Intervals resample the same patients in both arms.
These intervals condition on saved predictions. They do not include all model-training uncertainty.

| Band | Variant | Classifier | BA change, percentage points | 95% interval |
|---|---|---|---:|---|
| Alpha | random_frozen | hgb | -25.6 | [-39.2, -12.8] |
| Alpha | contrastive | hgb | -24.0 | [-37.9, -9.4] |
| Alpha | random_frozen | lr | -7.6 | [-22.7, +7.7] |
| Alpha | contrastive | lr | -10.5 | [-22.1, +0.7] |
| Theta | random_frozen | hgb | -9.4 | [-22.2, +4.5] |
| Theta | contrastive | hgb | -10.2 | [-23.7, +2.8] |
| Theta | random_frozen | lr | -7.1 | [-17.7, +3.3] |
| Theta | contrastive | lr | -14.0 | [-29.1, +1.2] |

## Site results

| Band | Variant | Classifier | JHU BA | UTH BA |
|---|---|---|---:|---:|
| Alpha | contrastive | hgb | 44.7% | 46.1% |
| Alpha | contrastive | lr | 34.2% | 50.4% |
| Alpha | link_prediction | hgb | 63.2% | 79.1% |
| Alpha | link_prediction | lr | 50.0% | 55.4% |
| Alpha | random_frozen | hgb | 39.5% | 47.6% |
| Alpha | random_frozen | lr | 47.4% | 38.3% |
| Theta | contrastive | hgb | 42.1% | 36.1% |
| Theta | contrastive | lr | 31.6% | 36.1% |
| Theta | link_prediction | hgb | 50.0% | 49.1% |
| Theta | link_prediction | lr | 50.0% | 45.4% |
| Theta | random_frozen | hgb | 28.9% | 54.1% |
| Theta | random_frozen | lr | 42.1% | 41.7% |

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

Local outputs: `HGCN/results/encoder_studies/E10/`.
[Aggregate metrics](../results/encoder_studies/E10/summary.csv), [paired differences](../results/encoder_studies/E10/paired_differences.csv), and per-fold integrity records support this report.
The manifest records code, input, configuration, dependency versions, and baseline-checkpoint fingerprints.
Private patient features, labels, predictions, and model files remain outside Git.

## Research references

[GraphCL](https://papers.neurips.cc/paper_files/paper/2020/hash/3fe230348e9a12c13120749e3f9fa4cd-Abstract.html) motivates augmented views and graph-level contrastive learning.
[PTGB](https://proceedings.mlr.press/v209/yang23a.html) motivates label-free pretraining for brain-network tasks.
