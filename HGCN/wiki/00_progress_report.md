# HGCN progress report

[Wiki home](index.md) | [Progress report](00_progress_report.md)

Snapshot: **2026-12-03 17:36 CST**.

## Main findings

Aim 1 selected-checkpoint evaluation and the fixed Aim 2 analysis are complete.
Tuned VCI ROC-AUC reached **0.9617 for Alpha** and **0.9575 for Theta**. The group template remained stronger.
The controlled MCI augmentation comparison showed no clear benefit under baseline settings.

No fixed HGCN readout exceeded the within-site label-shuffle null after Holm correction.
The final suite completed 1,000 within-site shuffles for 16 procedure/band cells, including matched raw and degree controls.
E1-E11 remain completed exploratory comparisons.

Read the [final findings](00_final_results_summary.md) and [plain-language explanation](00_results_explained.md) first.
The tables below retain the earlier baseline and pilot evidence.

## E11: Theta density stability

The original 20% density lead did not persist across new encoder seeds 1 and 2.
Both densities averaged **48.7% balanced accuracy** across those seeds. The paired change was zero, with a 95% interval of -11.7 to +12.2 percentage points.
The fixed three-seed ensemble reached 55.7% at 20% density and 50.5% at 5%. Its improvement interval included zero.

JHU and UTH effects differed. The [E11 report](A2_E11_theta_density_stability_results.md) gives seed, ensemble, and site results.
This stability check weakens the original density lead. It does not justify changing the default density.

## Work completed

We built a minimal HGCN project structure, configuration files, and three notebooks.
We inspected PLV preparation, then aligned training with Yash's prepared graphs, patient folds, edge pairs, normalization, loss, and evaluation helpers.

We completed the baseline, a controlled MCI augmentation experiment, and an initial Aim 2 classification pipeline.
We also created 12 meeting figures and a standalone sweep with saved progress and live reports.
The [experiment record](00_experiment_log.md) identifies the saved evidence.

## Aim 1 baseline

The baseline uses 257 recordings from 185 people, with VCI and MCI in training and validation.
It trains five encoders per band, for ten encoders across Alpha and Theta.
The encoder has two intrinsic dimensions, three stored coordinates, and 2,283 trainable parameters.

These are means over held-out test recordings, not one pooled score over all region pairs.
The table includes both cohorts to match Yash's combined comparison.

| Method | Alpha ROC-AUC | Alpha AP | Theta ROC-AUC | Theta AP |
|---|---:|---:|---:|---:|
| HGCN baseline | 0.9493 | 0.9497 | 0.9568 | 0.9572 |
| FHNN baseline | 0.9568 | 0.9555 | 0.9571 | 0.9556 |
| FHNN tuned | 0.9609 | 0.9590 | 0.9661 | 0.9613 |
| Group template | 0.9922 | 0.9923 | 0.9910 | 0.9906 |
| Common neighbors | 0.9171 | 0.9119 | 0.9217 | 0.9172 |
| Adamic-Adar | 0.9183 | 0.9181 | 0.9230 | 0.9236 |

On VCI test recordings, baseline HGCN ROC-AUC is **0.9456 for Alpha** and **0.9508 for Theta**.
These scores measure connection prediction, not cognitive-classification accuracy.

We trained HGCN and recomputed the three simple references with Yash's helpers.
The FHNN rows come from Yash's archived results. We did not retrain FHNN.
The regenerated simple-reference scores match his archive for both bands and all reported subsets.
Tuned FHNN also had a larger model and a completed tuning search.

The group template scores a region pair by its frequency across training patients.
Common neighbors counts shared neighbors. Adamic-Adar gives more weight to shared neighbors with fewer connections.
These methods require no neural-network training.

The template's result suggests that shared connection patterns explain much of this task.
High link-prediction performance alone does not establish useful patient-specific or clinical information.

## Controlled MCI augmentation

We trained 20 fresh encoders: two bands, five folds, and two training arms.
Both arms use the same VCI training, validation, and test patients, and the same evaluation pairs.
Only the second arm adds MCI training graphs. Validation and testing remain VCI-only.

The test population contains 151 recordings from 79 VCI patients.

| Band | Training population | VCI test ROC-AUC | VCI test AP |
|---|---|---:|---:|
| Alpha | VCI only | 0.9437 | 0.9438 |
| Alpha | VCI plus MCI | 0.9432 | 0.9441 |
| Theta | VCI only | 0.9522 | 0.9556 |
| Theta | VCI plus MCI | 0.9522 | 0.9534 |

The following differences are with-MCI minus without-MCI.
Intervals use bootstrap resampling of patients, keeping each patient's recordings together.

| Band | ROC-AUC difference | 95% interval | AP difference | 95% interval |
|---|---:|---|---:|---|
| Alpha | -0.000530 | [-0.004007, 0.002882] | +0.000303 | [-0.005221, 0.005606] |
| Theta | +0.000017 | [-0.003510, 0.003399] | -0.002218 | [-0.007407, 0.002807] |

Every aggregate and site-specific paired interval includes zero.
This experiment provides no clear evidence that adding MCI graphs improves VCI link prediction under these settings.
It does not show that augmentation can never help.

This comparison differs from the original baseline because it uses VCI-only validation in both arms.
It uses one training seed and previously viewed test cases.
Equal epoch limits also give the larger training arm more optimizer updates per epoch.

## Aim 2 pilot

We froze the original baseline encoders and computed features from full first-visit graphs.
Each outer evaluation patient stayed outside that encoder's training and validation sets.
The classifiers use inner three-fold tuning inside their outer training partitions.

The task uses 71 eligible VCI patients: 42 normal and 29 impaired by the study's MoCA cutoff.
Normal means a score of at least 26. These are study categories, not independent clinical diagnoses.

| Band | Classifier | Balanced accuracy | Macro-F1 | ROC-AUC |
|---|---|---:|---:|---:|
| Alpha | M3 Geodesic SVM, primary | 52.30% | 0.5219 | 0.4844 |
| Alpha | M1 Radii and random forest | 54.68% | 0.5449 | 0.6367 |
| Alpha | M4 Tangent and logistic regression | 48.73% | 0.4871 | 0.4688 |
| Alpha | M2 Radii and RBF-SVM | 50.33% | 0.5007 | 0.5271 |
| Theta | M3 Geodesic SVM, primary | 52.87% | 0.4880 | 0.5000 |
| Theta | M1 Radii and random forest | 52.42% | 0.5170 | 0.4433 |
| Theta | M4 Tangent and logistic regression | 51.11% | 0.5103 | 0.5025 |
| Theta | M2 Radii and RBF-SVM | 46.51% | 0.4338 | 0.5099 |

The highest observed balanced accuracy is 54.68%, for Alpha radii with a random forest.
Its 95% interval is 43.68%-65.80%. Every balanced-accuracy interval includes 50%.
All pilot Holm-adjusted p-values are at least 0.7619.
These results do not establish reliable classification above chance.

An always-normal rule reaches 59.2% ordinary accuracy but only 50% balanced accuracy.
The historical pilot includes 20 within-site permutations. The [final analysis](A2_01_final_evaluation_results.md) completed 1,000 and added matched controls.
Its encoders come from the original baseline, not the augmentation arms or sweep winners.

## Completed validation-only sweep

The sweep saved all 390 jobs, with zero failures. It did not evaluate test edges.

| Band | Screening jobs | Full-stage jobs | Selected configuration | Validation ROC-AUC | Validation AP |
|---|---:|---:|---|---:|---:|
| Alpha | 150/150 | 45/45 | cfg051 | 0.9690 | 0.9706 |
| Theta | 150/150 | 45/45 | cfg032 | 0.9685 | 0.9677 |

These are validation results after a search. They are not test scores.
The [experiment record](00_experiment_log.md) explains the search budget and ranking.
The [live generated report](../results/sweep/main/report/report.md) contains the saved details.

## Final evaluation and reporting

The [Aim 1 final report](A1_04_final_evaluation_results.md) records completed test scoring and independent checkpoint replay.
The [Aim 2 final report](A2_01_final_evaluation_results.md) records completed controls, 1,000 shuffles, and independent inference checks.
Both stages passed restart checks without changing saved fits or rounds.

The [final overview](00_final_results_summary.md) includes descriptive archived FHNN and Euclidean GCN comparisons.
The team still needs to agree on its shared narrative and insert the aggregate findings into its final deliverables.
No additional model search is necessary to report the completed HGCN work.

The original global sweep winners remain separate from fold-specific clinical encoders.
The [pipeline page](00_data_evaluation_pipeline.md) explains this boundary.

## Sources

- [Baseline aggregate results](../results/run_2c0ecef539/comparison.csv)
- [Augmentation aggregate results](../results/augmentation/run_d05c378bdb/summary.csv) and [paired differences](../results/augmentation/run_d05c378bdb/paired_differences.csv)
- [Aim 2 aggregate results](../results/aim2/run_c8f0742f0d/summary.csv)
- [Live generated sweep report](../results/sweep/main/report/report.md)

The result links point to ignored local artifacts. The tables above remain readable without those files.
