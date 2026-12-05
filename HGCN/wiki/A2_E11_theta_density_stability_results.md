# E11: Theta graph-density stability

[Wiki home](index.md) | [Fixed protocol](A2_E11_theta_density_stability_protocol.md)

Status: completed exploratory stability analysis.
Date: 2026-12-03 12:37 CST.

## Main finding

The density gain did not persist in both new training seeds.
Across new seeds 1 and 2, mean balanced accuracy was **48.7% at 5% density** and **48.7% at 20% density**.
The paired mean change was **+0.0 percentage points**, with a 95% patient-bootstrap interval of [-11.7, +12.2].

This analysis checks encoder-training randomness on the same patients. It does not provide independent clinical replication.

## Fixed comparison

We compared Theta graphs with 200 and 801 unique edges. All other encoder settings stayed at the original baseline.
Encoder seeds were 0, 1, and 2. Seed 0 was historical, and seeds 1 and 2 supplied the primary stability check.

The fixed classifier was shallow gradient boosting on 90 regional radii. Its random seed stayed at zero.
Encoder seeds changed initialization, dropout, training order, and negative sampling together.
Training retained the original 500-epoch maximum, 100-epoch minimum, and 50-epoch validation patience.

The 71 patients, one-month MoCA categories, five patient folds, and checkpoint-selection rule stayed unchanged.
Every outer evaluation patient stayed outside encoder training, encoder validation, and classifier fitting.
MCI supplied allowed pretraining graphs. It supplied no cognitive training labels.

## Results by training seed

![Density stability and paired changes](A2_E11_theta_density_stability_results.png)

| Encoder seed | Source | Density | Balanced accuracy | ROC-AUC | Macro-F1 | Sensitivity | Specificity | JHU BA | UTH BA |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Historical | binary05 | 51.2% | 0.429 | 0.506 | 31.0% | 71.4% | 50.0% | 49.1% |
| 0 | Historical | binary20 | 64.5% | 0.644 | 0.646 | 55.2% | 73.8% | 63.2% | 52.8% |
| 1 | New | binary05 | 48.1% | 0.466 | 0.480 | 41.4% | 54.8% | 50.0% | 40.4% |
| 1 | New | binary20 | 46.9% | 0.543 | 0.468 | 41.4% | 52.4% | 50.0% | 38.3% |
| 2 | New | binary05 | 49.3% | 0.435 | 0.493 | 41.4% | 57.1% | 42.1% | 52.0% |
| 2 | New | binary20 | 50.5% | 0.491 | 0.505 | 41.4% | 59.5% | 52.6% | 39.8% |

## Paired density changes

Changes are 20% minus 5% density. All procedures use the same evaluation patients.
The bootstrap resamples patients within target class. It uses the same resampled patients for all seeds and both densities.
Three seeds remain 71 patients. We do not treat the seed predictions as 213 independent patients.

| Analysis | BA at 5% | BA at 20% | Change, percentage points | 95% interval |
|---|---:|---:|---:|---|
| seed0 | 51.2% | 64.5% | +13.3 | [-2.5, +28.4] |
| seed1 | 48.1% | 46.9% | -1.2 | [-17.0, +13.9] |
| seed2 | 49.3% | 50.5% | +1.2 | [-15.5, +18.7] |
| new_seed_mean | 48.7% | 48.7% | +0.0 | [-11.7, +12.2] |
| all_seed_mean | 49.5% | 53.9% | +4.4 | [-6.1, +15.7] |
| fixed_probability_ensemble | 50.5% | 55.7% | +5.3 | [-8.6, +19.9] |

## Fixed probability ensemble

The secondary ensemble averages the three seed probabilities, then applies the fixed threshold of 0.5.
It keeps every declared seed. It does not select the highest-scoring seed.

| Density | Balanced accuracy | ROC-AUC | Macro-F1 | JHU BA | UTH BA |
|---|---:|---:|---:|---:|---:|
| binary05 | 50.5% | 0.437 | 0.505 | 42.1% | 54.1% |
| binary20 | 55.7% | 0.557 | 0.558 | 57.9% | 44.1% |

## Site consistency

The mean density change across new seeds was positive at JHU and negative at UTH.
These results describe patient folds from known sites. They do not test an unseen hospital.

| Site | New-seed mean BA, 5% | New-seed mean BA, 20% | Change, percentage points | Ensemble change, percentage points |
|---|---:|---:|---:|---:|
| JHU | 46.1% | 51.3% | +5.3 | +15.8 |
| UTH | 46.2% | 39.0% | -7.2 | -10.0 |

The ensemble improved JHU balanced accuracy but reduced UTH balanced accuracy. Its global improvement interval included zero.

## Decision

The original 20% density lead did not survive the two-new-seed stability check.
The new-seed mean was 48.7% at both densities. The ensemble result also remains uncertain.
Keep 5% density as the reference. This experiment does not justify a 20% default or a larger density search.
The next project priority is the selected Aim 1 checkpoint test comparison and the final team table.

## Limits

We selected the Theta density lead after inspecting earlier results on these patients. This follow-up remains exploratory.
No new permutation inference ran for the expanded experiment family. The bootstrap does not correct for the earlier density selection.

Additional seeds test optimization stability. They do not add patients or prove generalization to another hospital.
The site results concern known-site patient folds. They are not leave-one-site-out evaluations.

Density changes both the encoder input and the link-prediction targets. These results cannot isolate weaker connections as the cause.
This experiment did not tune hyperparameters, search additional densities, or use the global Aim 1 sweep winner.

## Checks and saved evidence

- All 30 fold jobs passed saved-file integrity and patient-role checks.
- An independent audit re-encoded every checkpoint and reproduced the saved classifier predictions.
- All 39 unit tests passed. They include seed-isolation, patient-resampling, and float64-entry-point checks.
- A real restart skipped all 30 completed jobs. Saved fold files and aggregate metrics remained unchanged.
- Seed-0 features and predictions matched the audited E7 reference.
- Each new fold saved its checkpoint, training history, features, and predictions.
- The manifest records input, source, configuration, and dependency fingerprints.
- The report contains aggregate results. Patient-level outputs remain outside Git.

Local output folder: `HGCN/results/encoder_studies/E11/`.
[Per-seed metrics](../results/encoder_studies/E11/per_seed_metrics.csv), [paired changes](../results/encoder_studies/E11/paired_changes.csv), and [ensemble metrics](../results/encoder_studies/E11/ensemble_metrics.csv) support this report.

## Reproduce or inspect

Use the entry point that sets float64 before preprocessing:

```bash
uv run python HGCN/scripts/A2_E11_theta_density_stability_run.py status
```

Replace `status` with `run` to resume. The underlying frozen experiment source and its fingerprints remain unchanged.
