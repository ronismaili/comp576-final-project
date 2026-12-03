# HGCN progress report

[Wiki home](index.md) | [Progress report](00_progress_report.md)

Snapshot: **2026-12-02 20:05 CST**.

## Main findings

HGCN predicts hidden edges well in the aligned baseline.
The group template still performs better.
Adding MCI training graphs shows no clear benefit in the controlled comparison.
The initial cognitive-classification results remain close to chance.

The hyperparameter sweep is running. It has not produced final tuned test results at this snapshot.
Aim 2 uses 20 permutations, not the planned final 1,000.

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

VCI-only HGCN test ROC-AUC is **0.9456 for Alpha** and **0.9508 for Theta**.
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
The pilot includes 20 within-site permutations. The planned final budget is 1,000.
Its encoders come from the original baseline, not the augmentation arms or sweep winners.

## Sweep in progress

Snapshot time for these counts: **2026-12-02 20:05:54 CST**.
Saved jobs: **79/390**. Failed jobs: **0**.

| Band | Stage | Saved jobs | Failed jobs |
|---|---|---:|---:|
| Alpha | screen | 79/150 | 0 |
| Alpha | full | 0/45 | 0 |
| Theta | screen | 0/150 | 0 |
| Theta | full | 0/45 | 0 |

Alpha screening leader: `cfg051`, validation ROC-AUC 0.9711, AP 0.9757.

Screening leaders are provisional validation results from one fold.
The sweep does not score test edges.
The [experiment record](00_experiment_log.md) explains its staged budget and ranking.
Use the [live status command](00_running_experiments.md#a-status-message-to-paste-into-chat) for current progress.

## Remaining work

1. Finish the validation-only sweep and freeze the selected settings.
2. Evaluate the selected checkpoints on the existing test partitions and label this as a follow-up comparison.
3. Complete the planned Aim 2 permutation budget before making final statistical claims.
4. Add the required raw-connectivity and node-degree classification comparisons.
5. Decide whether to investigate embedding sizes, additional seeds, or other feature summaries.
6. Agree on the shared final table and report the computational budget for each method.

The current baseline and sweep use two intrinsic dimensions.
Larger embedding sizes and GPU training remain proposals, not completed experiments.
No MCI-only training experiment forms part of this result set.

Tuned Aim 2 encoders need selection that excludes each outer evaluation fold.
A winner selected jointly across outer folds cannot simply replace the current baseline encoders.
The [pipeline page](00_data_evaluation_pipeline.md) explains this boundary.

## Sources

- [Baseline aggregate results](../results/run_2c0ecef539/comparison.csv)
- [Augmentation aggregate results](../results/augmentation/run_d05c378bdb/summary.csv) and [paired differences](../results/augmentation/run_d05c378bdb/paired_differences.csv)
- [Aim 2 aggregate results](../results/aim2/run_c8f0742f0d/summary.csv)
- [Live generated sweep report](../results/sweep/main/report/report.md)

The result links point to ignored local artifacts. The tables above remain readable without those files.
