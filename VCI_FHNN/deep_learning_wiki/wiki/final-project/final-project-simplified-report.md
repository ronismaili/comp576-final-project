---
title: "Final Project: Simplified Report of the FHNN Arm"
type: project
sources: [fhnn-vci-code, project-readme]
tags: [final-project, report, summary, fhnn, link-prediction, sweep]
updated: 2026-11-27
---

# Final Project: Simplified Report of the FHNN Arm

This page is a short, plain summary of Yash's arm of the [[final-project]]. It uses simple technical English: short sentences, one word for one meaning. It covers the goal, the data, the code work, the Aim 1 sweep and what remains. The long pages hold the details. Each section names the page to read next. All numbers here are aggregate. No subject-level data is on this page.

**Status on 2026-11-25:** the Aim 1 sweep is finished. All 195 runs worked and none failed. The setting `cfg36` is frozen. Stage A is done: `cfg36` and the baseline `cfg00` have test metrics for all 5 folds. `aim1_eval.py` is written and gave the pooled Aim 1 test scores. The FHNN does not beat the group template. **Aim 2 (2026-11-26):** the embeddings and both classification tasks are done. The brain models do not predict the 1-month class. One model weakly predicts the 6-month class, but less well than the 1-month MoCA alone.

## 1. Goal
- **Aim 1** tests link prediction. The model gets a brain graph with some edges removed. It must tell the removed edges from random non-edges.
- **Aim 2** tests classification. A frozen encoder gives each subject a set of region radii. A classifier then predicts the 1-month MoCA class.
- The encoder is the **FHNN**. It puts each of the 90 brain regions on a hyperbolic surface (the hyperboloid). *(background)*
- Plan: [[final-project-implementation-plan]]. Protocol: [[final-project-study-design]].

## 2. Data
- There are 257 MEG recordings from 185 subjects. Each recording gives a 90 × 90 phase-locking-value (PLV) matrix for each frequency band.
- The groups are VCI (JHU and UTH sites) and MCI (UTH and UTSW sites).
- The primary band is **alpha**. Theta is the first alternative.
- Each recording becomes a graph. The graph keeps the 200 strongest edges of the 4005 possible edges (the top 5%).
- Aim 2 uses 71 VCI subjects. Each has a visit-1 recording and a 1-month MoCA. The target has 2 classes: normal (42) and impaired (29).
- Five folds split the subjects. A subject and all its visits stay in one fold.
- Pages: [[impl-step0-dataset]], [[impl-labels]].

## 3. What the code work changed
The original repository (`fhnn_vci_public`) has 15 problems. The new code is in `VCI_FHNN/`. The original code stays unchanged, so it serves as a reference. The main fixes are:
1. The score now uses held-out edges. The original code scored edges that the encoder had as input.
2. The split is by subject. The original split was by recording, so one subject could be in both train and test.
3. The margin is 0.5 or less. The original margin of 2.0 could never be reached.
4. Gradient clipping runs in every batch.
5. The saved model is the one from the best epoch, not from the last epoch.
6. New flags set the hidden width, the loss type, the number of non-edges and learned decoder values.

**Run 0** ran the original code with no change. It reproduced the saved result to within 0.011 ROC-AUC. Its scores are not held-out results, because the encoder sees most of the scored edges.

Pages: [[impl-aim1-training]], [[impl-run0-reference]].

## 4. Reference scores (no training)
Three simple scores show how hard the task is. Each scores the same validation pairs as the sweep. The values are the mean validation ROC-AUC over 5 folds.

| Reference | ROC-AUC |
|---|---|
| Group template (fraction of training subjects with the edge) | **0.989** |
| Adamic–Adar | 0.917 |
| Common neighbours | 0.916 |

The group template is very strong. Most edges are the same in most subjects. A model must beat 0.989 to show that it learns more than the group average.

Page: [[impl-reference-auc]].

## 5. Validation and test
Both are held-out data. They have different jobs.

| | Validation | Test |
|---|---|---|
| Job | Choose the best epoch and the best setting | Measure the final result one time |
| Used | During training and the sweep | After every choice is frozen |
| Bias | The best score is biased upward | Not biased by the selection |

- Inside each graph, 5% of the edges are validation edges and 10% are test edges. The encoder never sees them as input.
- Each held-out edge has an equal number of fixed non-edges.
- The validation subjects are about 10% of the training subjects.
- **The sweep never scored a test edge.**
- One weak link remains. The validation subjects of one fold are test subjects in another fold. The report must say this.

## 6. The Aim 1 sweep
### Method
The sweep looks for the training setting with the highest validation ROC-AUC. A setting is one set of flag values. A run trains one setting on one fold.

1. **S1 screen.** 150 settings, each trained one time on fold 1. Each run lasts up to 200 epochs. `cfg00` is the baseline. The other 149 settings are random draws.
2. **S2 full test.** The 8 best settings and `cfg00` run on folds 1 to 5. This gives 45 runs. Each run lasts up to 500 epochs.
3. **Rank** the settings by the mean validation ROC-AUC over the 5 folds. The script puts each mean in a fixed bin of width 0.002 and ranks a higher bin first. Inside a bin it uses the higher AP, the smaller hidden width and the lower learning rate, in this order. The same rule chose the top 8 of step 1. (The plan said "within 0.002 of the best". That rule gives the same winner, but a slightly different top 8 in step 1.)
4. **S3 freeze.** A person reads the summary and then runs `freeze`. The script writes the chosen setting into `study_config.yaml`.

A `/loop` task watched the sweep script every 30 minutes. The loop starts the script if it stops. It never freezes and never scores test edges.

The 13 flags are learning rate, dropout, weight decay, margin, decoder `r` and `t`, gradient clip, learning-rate drop, loss type, number of non-edges, learned `r` and `t`, hidden width and activation.

### Results
- **Size:** 195 runs in about 3 hours. No run failed.
- **S1:** the mean validation AUC over 150 settings was 0.963 (SD 0.007, min 0.931, max 0.976). The baseline `cfg00` ranked 24 of 150 (0.9695). No flag had a large effect. The largest spread was about 0.005 (dropout, `t`, loss, weight decay).
- **S2:** the 5 best settings are in the table below.

| Setting | Mean val AUC | SE | Mean val AP | Parameters | Train–val gap |
|---|---|---|---|---|---|
| `cfg116` | 0.9711 | 0.0039 | 0.9713 | 12169 | 0.018 |
| `cfg36` (proposed) | 0.9705 | 0.0037 | 0.9718 | 12169 | 0.021 |
| `cfg00` (baseline) | 0.9698 | 0.0020 | 0.9691 | 2287 | 0.019 |
| `cfg136` | 0.9692 | 0.0032 | 0.9680 | 12169 | 0.019 |
| `cfg18` | 0.9690 | 0.0035 | 0.9705 | 12169 | 0.021 |

The other 4 settings scored 0.9657–0.9677.

### What the results mean
- The script proposes `cfg36`. The rule picked it because its AP is higher.
- **The top settings are tied.** Each difference to `cfg00` is smaller than its SE (for `cfg36`, +0.0007 ± 0.0022). Tuning gave no clear gain.
- The 5 settings are within 0.0021 of each other. Fold 4 was the hardest fold for all of them.
- **No setting beats the group template** (0.989). The best setting scores about 0.971.
- The validation score is noisy. It has few pairs for each graph (about 10 edges and 10 non-edges) and 18–23 graphs in each fold. The best epoch of one setting varied from 11 to 69 between folds.
- The best validation AUC is biased upward, because it is the maximum over many settings. The test AUC will show the true level.
- The early-stopping score is the mean of validation ROC-AUC and AP. The plan says validation AUC alone. This difference needs a decision.

### Decision (made 2026-11-25)
`cfg36` is **frozen** as the tuned setting. The pre-set rule gives it. It has 5 times more parameters than `cfg00`. `cfg00` stays as the common baseline for the other encoders. The other option was `cfg116`: it has the highest mean and the smallest gap, but its AP is lower.

### Stage A: test results
Stage A trained `cfg36` and `cfg00` again on the 5 folds, with test scores at every epoch. All 10 runs reproduce their S2 runs exactly (same best epoch, same validation AUC).

| Metric at the best epoch (mean of 5 folds) | `cfg36` | `cfg00` | Difference (SE) |
|---|---|---|---|
| Test ROC-AUC | 0.9611 | 0.9569 | +0.0041 (0.0024) |
| Test AP | 0.9590 | 0.9556 | +0.0034 (0.0025) |
| Validation ROC-AUC | 0.9705 | 0.9698 | +0.0007 |
| Train ROC-AUC | 0.9915 | 0.9886 | |

- `cfg36` is ahead by about 1.7 SE in ROC-AUC (better in 4 of 5 folds) and 1.4 SE in AP (3 of 5 folds). The gain is small and not conclusive.
- Test scores are lower than validation scores. Part of the gap is the selection bias. The test set also has more pairs for each graph.
- The train–validation ROC-AUC gap is +0.021 for `cfg36` and +0.019 for `cfg00`. The tuned setting does not overfit more.
- `cfg36` reaches its plateau by epoch 25–50. `cfg00` is slower and noisier.
- Compare the settings only on AP and ROC-AUC. Loss and accuracy depend on the loss type, margin and decoder values.
- These are per-fold scores. The numbers over all folds are in the next section.

### Aim 1 test scores over all folds (`aim1_eval.py`)
Each value is the mean of the per-graph ROC-AUCs of the 257 test graphs. One AUC over all test pairs together gives almost the same value (tuned FHNN 0.9610 for alpha, 0.9642 for theta).

The script scored the same test pairs of all 257 graphs for 5 methods. The mean is over graphs. The CI uses 2000 resamples of whole graphs.

| Method | Test ROC-AUC [95% CI] | VCI | MCI |
|---|---|---|---|
| FHNN `cfg36` (tuned) | 0.9609 [0.9569, 0.9648] | 0.9563 | 0.9674 |
| FHNN `cfg00` (baseline) | 0.9568 [0.9527, 0.9611] | 0.9522 | 0.9632 |
| Group template | **0.9922** [0.9892, 0.9946] | 0.9894 | 0.9961 |
| Adamic–Adar | 0.9183 | 0.9140 | 0.9245 |
| Common neighbours | 0.9171 | 0.9129 | 0.9231 |

- `cfg36` is better than `cfg00` by +0.0041 [0.0008, 0.0073]. Inside VCI alone and inside MCI alone, the CI includes 0. The gain is real but small.
- `cfg36` is below the template by 0.031 [0.027, 0.036]. It is above Adamic–Adar and common neighbours by about 0.043.
- **The FHNN learns more than local structure, but not more than the group average.** The report must say this. FHNN+ variants (AR7 and AR6 first) aim to close the gap.
- Threshold metrics at 0.5 (edge = positive class, mean over 257 graphs):

| Method | Sensitivity | Specificity | Accuracy | F1 |
|---|---|---|---|---|
| FHNN `cfg36` (tuned) | 0.744 | 0.966 | 0.855 | 0.832 |
| FHNN `cfg00` (baseline) | 0.725 | 0.961 | 0.843 | 0.817 |
| Group template | 0.766 | 0.996 | 0.881 | 0.862 |

- At 0.5, all methods miss about a quarter of the true edges but almost never call a non-edge an edge. The 0.5 point is not tuned. Common neighbours and Adamic–Adar have no natural threshold, so they are not in this table.
- File for the team: `results/aim1/aim1_fhnn_scores.csv`. Pages: [[impl-aim1-eval]], [[results-aim1-alpha]].
- Figures: `figures/stageA_test_curves_cfg36_vs_cfg00.png` and `figures/stageA_train_val_curves.png`.

Pages: [[impl-aim1-sweep]], [[impl-learning-curves]]. Figures: `figures/sweep_cfg36_S2_curves.png`, `figures/stageA_test_curves_cfg36_vs_cfg00.png`. Statistics files: `results/aim1/sweep/`.

## 6b. Aim 2: classification
### What we classify
- **Task 1 (`current`):** the 1-month MoCA class of 71 VCI subjects. Impaired (≤ 25): 29. Normal (≥ 26): 42.
- **Task 2 (`moca6m`):** the models predict the 6-month MoCA score. A predicted score of 25.5 or more counts as normal. 52 subjects have a 6-month score (16 impaired).
- The input is the visit-1 brain graph only. Each frozen encoder gives each subject 90 points on the hyperboloid.
- The 4 models in priority order are M3 (distance kernel SVM, primary), M1 (radii, random forest), M4 (tangent, logistic or ridge regression) and M2 (radii, RBF-SVM).

### How the models are tested
- **Nested cross-validation by subject.** The outer loop has 5 folds, the same ones as Aim 1. A subject and all of their visits stay in one fold.
- For each fold, the models train on the other 4 folds and predict the held-out fold. Encoder k never saw the subjects of fold k.
- Inside the training part, a 3-fold inner loop picks the model settings.
- The predictions of the 5 folds are pooled, and the metrics come from that pooled set.
- The split is made one time. It is not repeated, because each encoder belongs to one fold.
- Each test fold is small: 13–15 subjects in task 1 and 8–13 in task 2. Two task 2 folds have only 2 impaired subjects.

### Reference rows
- These rows use the 1-month MoCA score only, with no brain data. They show what the clinical score already gives.
- **Carry forward:** the predicted 6-month score is the 1-month score.
- **Linear regression:** a line fitted on the training subjects predicts the 6-month score from the 1-month score.
- A brain model must reach these rows to be useful. None does yet.

### Results
Task 1 (1-month class, 71 subjects):

| Model | Balanced accuracy | AUC [95% CI] | Sensitivity | Specificity | Accuracy | F1 (impaired) | p |
|---|---|---|---|---|---|---|---|
| M3 (primary) | 0.560 | 0.49 [0.35, 0.65] | 0.310 | 0.810 | 0.606 | 0.391 | 0.197 |
| M1 | 0.486 | 0.59 [0.45, 0.71] | 0.138 | 0.833 | 0.549 | 0.200 | 0.551 |
| M4 | 0.441 | 0.43 [0.30, 0.57] | 0.310 | 0.571 | 0.465 | 0.321 | 0.850 |
| M2 | 0.466 | 0.51 [0.36, 0.66] | 0.552 | 0.381 | 0.451 | 0.451 | 0.655 |

Task 2 (6-month class from the predicted score, 52 subjects; 95% CI in brackets):

| Model | Balanced accuracy | AUC | Sensitivity | Specificity | Accuracy | F1 (impaired) | p (Holm p) |
|---|---|---|---|---|---|---|---|
| M3 (primary) | 0.458 [0.40, 0.50] | 0.57 [0.39, 0.73] | 0.000 | 0.917 [0.81, 1.00] | 0.635 [0.56, 0.69] | 0.000 | 0.961 (0.961) |
| M1 | 0.653 [0.51, 0.79] | 0.69 [0.53, 0.84] | 0.500 [0.25, 0.75] | 0.806 [0.67, 0.92] | 0.712 [0.60, 0.83] | 0.516 [0.30, 0.71] | 0.035 (0.105) |
| M4 | **0.681** [0.55, 0.82] | 0.69 [0.52, 0.85] | 0.500 [0.25, 0.75] | 0.861 [0.75, 0.97] | 0.750 [0.64, 0.87] | 0.552 [0.32, 0.76] | 0.012 (**0.048**) |
| M2 | 0.517 [0.46, 0.59] | 0.51 [0.33, 0.68] | 0.062 [0.00, 0.19] | 0.972 [0.92, 1.00] | 0.692 [0.64, 0.75] | 0.111 [0.00, 0.32] | 0.145 (0.290) |
| Reference: 1-month MoCA, linear regression | 0.806 [0.68, 0.91] | 0.84 [0.71, 0.95] | 0.750 [0.50, 0.94] | 0.861 [0.75, 0.97] | 0.827 [0.71, 0.92] | 0.727 [0.55, 0.88] | — |

AUC (added 2026-11-27) is the ROC-AUC of the continuous score (the classifier decision value, or minus the predicted 6-month score). In task 1 every AUC CI contains 0.50. PPV, NPV and the CIs of every metric are on [[results-aim2-alpha]].

- Only 16 subjects are impaired at 6 months, so the sensitivity CIs are wide.
- **impairment_accuracy** counts a subject as correct when the predicted and the true 6-month scores are on the same side of 26. Values: M3 0.654, M1 0.692, M4 0.654, M2 0.692, the 1-month MoCA references 0.769. Calling everyone normal gives 0.692. M4 drops from 0.750 because 7 of its predictions are between 25.5 and 26.

- Impaired is the positive class. Sensitivity is the fraction of impaired subjects that the model finds. Specificity is the fraction of normal subjects that it calls normal.
- Accuracy is high for some models only because most subjects are normal. M3 in task 2 has accuracy 0.635 but finds no impaired subject. Use balanced accuracy to compare.

- Chance is 0.50. The p-values come from 1000 label shuffles within site.
- **Task 1:** no model beats chance.
- **Task 2:** M4 passes Holm, but only just. The 1-month MoCA alone is much better (0.81).
- M3 and M2 predict almost the same score for everyone. So they call almost everyone normal.
- The evidence is weak. With 8 tests over both tasks, the M4 result would not survive correction.
- Pages: [[impl-aim2]], [[results-aim2-alpha]].

### Exhaustive tuning (optimistic) and the nested check
- The user decided to search large grids of settings for each model and to keep the best 5-fold result. This gives the best value that the data can show, but the value is optimistic: it is a maximum over hundreds or thousands of tries.
- To measure the bias, the nested check picks the setting with the training subjects of each fold only, and then tests it on the held-out fold.

| Task | Model | Best over the grid (optimistic) | Nested (unbiased) [95% CI] | Nested AUC |
|---|---|---|---|---|
| 1 (`current`) | M4 | 0.650 | 0.475 [0.36, 0.60] | 0.54 |
| 1 (`current`) | M2 | 0.650 | 0.447 [0.34, 0.56] | 0.41 |
| 1 (`current`) | M1 | 0.633 | 0.519 [0.41, 0.62] | 0.57 |
| 1 (`current`) | M3 | 0.616 | 0.506 [0.40, 0.62] | 0.51 |
| 2 (`moca6m`) | M3 | 0.781 | 0.622 [0.48, 0.77] | 0.70 |
| 2 (`moca6m`) | M2 | 0.729 | 0.635 [0.50, 0.77] | 0.67 |
| 2 (`moca6m`) | M1 | 0.694 | 0.618 [0.50, 0.75] | 0.68 |
| 2 (`moca6m`) | M4 | 0.684 | 0.573 [0.43, 0.72] | 0.64 |
| 2 | Reference: 1-month MoCA, linear regression | 0.806 | | 0.84 |

- The nested values are 0.08–0.20 lower. Most of the gain from the search is luck from many tries.
- Nested M1 for alpha was added on 2026-11-27. In task 2 it is the only nested model that predicts the score better than the mean (R² 0.07), but it stays below the 1-month MoCA reference.
- The best task 2 model over the grid (M3) predicts scores from −34 to 87. Its order of subjects carries some information, but its scores are not valid MoCA values.
- No value reaches the 1-month MoCA reference.
- Pages: [[impl-aim2-tune]], [[results-aim2-alpha]].

### Theta band (exploratory)
- The whole pipeline also ran on theta (4–8 Hz). Aim 1: the frozen `cfg97` gives test ROC-AUC 0.966, against 0.957 for `cfg00` and 0.991 for the group template.
- Aim 1, other analyses (same as alpha, 2026-11-27): Run 0 on theta gives test ROC 0.948 (not held-out). At threshold 0.5, `cfg97` has F1 0.890, above the template (0.879), but the template keeps the higher ROC-AUC. Stage A: `cfg97` beats `cfg00` in 5 of 5 folds.
- Aim 2: no model beats chance in either task, with the pre-specified models or with the nested check. Every AUC CI contains 0.50 (pre-specified AUC 0.39–0.53 in task 1 and 0.35–0.59 in task 2). Theta does not repeat the alpha task 2 result.
- Both bands now have the same analyses and the same result-page tables.
- Pages: [[impl-theta-band]], [[results-aim1-theta]], [[results-aim2-theta]].

### Subnetwork features only (2026-11-27)
The same Aim 2 models, with features from Baker's 8 functional subnetworks only ([[functional-subnetwork-definitions]]): either the 8 subnetwork mean radii, or the per-region features of the 52 ROIs that are in at least one subnetwork. Same encoders, folds and tests. BA = balanced accuracy (chance 0.50).

| Band | Task | Best subnetwork result | All 90 ROIs |
|---|---|---|---|
| Alpha | 1 (`current`) | M4, 52 ROIs: BA 0.610, Holm p 0.32 (at chance) | M3 0.560, Holm p 0.79 |
| Alpha | 2 (`moca6m`) | **M4, 52 ROIs: BA 0.729 [0.59, 0.86], AUC 0.76, Holm p 0.016** | M4 0.681, Holm p 0.048 |
| Theta | 1 | at chance (every Holm p 1.0) | at chance |
| Theta | 2 | at chance (every Holm p 1.0) | at chance |

- The only gain is alpha task 2, M4 on the 52 subnetwork ROIs. It is the same model and task as the earlier signal. With all 24 alpha tests (3 feature sets × 2 tasks × 4 models), p 0.004 becomes about 0.10 with Bonferroni.
- The 8 subnetwork means (Baker's readout) do not classify above chance in either band.
- The 1-month MoCA alone stays better (BA 0.806, AUC 0.84).
- Page: [[results-aim2-subnetworks]].

### Exploratory models: PLV features and other classifiers (2026-11-27/28)
More feature types and model types, on the same subjects and folds. Features: raw PLV edges, the Riemannian tangent space of the PLV matrix, graph metrics, subnetwork PLV blocks, alpha + theta together, and the FHNN embeddings. Models: 20 types in three families (`base`: CPM, ridge/logistic, SVM, random forest, ensemble, brain + 1-month MoCA; `new`: shrinkage LDA, PLS, Riemannian MDM, Gaussian process, extra trees, gradient boosting, lasso, k-NN, naive Bayes; `extra`: elastic net, kernel ridge, Bayesian ridge, Huber, MLP, median regression). A new task, `current_reg`, regresses the 1-month score. This analysis came after the Aim 2 results, and it tests 51 to 63 models for each task. A max-T permutation test corrects for all models of a task.

| Task | Best exploratory result (brain only) | Pre-specified FHNN |
|---|---|---|
| 1 (`current`) | `graph_alpha` + gradient boosting: BA 0.702 [0.59, 0.81], AUC 0.704 [0.57, 0.84]; max-T p 0.10 (51 models) | M3 BA 0.560, AUC 0.49 |
| 1, score regression (`current_reg`) | `graph_alpha` + extra trees: BA 0.679, AUC 0.689; max-T p 0.080 (59 models); R² ≤ 0.11 | — |
| 2 (`moca6m`) | `fhnn_tan` + Bayesian ridge: BA 0.674, AUC 0.72; max-T p 0.29 (63 models); R² ≤ 0.05 | M4 BA 0.681, AUC 0.69 |
| 2, 1-month MoCA + brain | BA 0.79, AUC 0.85 | 1-month MoCA alone: BA 0.806, AUC 0.84 |

- No brain-only model passes the max-T test in any task (lowest p 0.080). Task 1 stays at chance.
- The most consistent hint: the alpha graph metrics with a nonlinear model rank near the top for the 1-month class. But the best model changes between `current` and `current_reg`, and the later model families were chosen after the first results were known.
- For task 1, simple PLV summaries rank above the FHNN embeddings. For task 2, the FHNN and PLV features perform about the same, and nothing beats M4. M4 depends on its ridge grid: with larger alpha values in the grid, it falls to BA 0.50.
- No brain model predicts the MoCA score better than the mean, and the brain features add nothing to the 1-month MoCA.
- Figure: `figures/aim2_best_results_bars.png` (bar chart of BA, sensitivity, specificity, F1 and ROC-AUC of the best models, with a short description of each model). The full metrics table is in [[results-aim2-explore]] § Best models with all metrics.
- Pages: [[results-aim2-explore]], [[impl-aim2-explore]].

## 7. Ways to reduce validation noise
1. Use the paired comparison between settings. It cancels the noise from the choice of graphs.
2. Add more fixed non-edges for each validation edge. The saved models can be scored again.
3. Smooth the early-stopping score.
4. Train 3 seeds for each of the top 5 settings.
5. Use a larger validation fraction, or edge cross-validation. These change the task or cost more.

## 8. What remains
| Step | Status |
|---|---|
| Freeze one setting | Done: `cfg36` |
| Stage A: train the frozen setting on 5 folds with test curves | Done, with `cfg00` as the baseline |
| `aim1_eval.py`: score the test edges one time, with bootstrap CIs | Done |
| Aim 1 frozen | Due Dec 1 |
| `aim2_embed.py`, `aim2_classify.py` (models M1–M4) | Done: task 1 at chance, task 2 weak |
| Aim 2 exhaustive tuning and nested check (`aim2_tune.py`) | Done: optimistic 0.65 / 0.78, nested near chance (all 4 models, both bands) |
| Theta band, sweep to Aim 2 | Done: Aim 1 test 0.966, Aim 2 at chance |
| Aim 2 exploratory models (`aim2_explore.py`): PLV features, 20 model types, brain + 1-month MoCA | Done: no model passes max-T (lowest p 0.080) |
| Aim 2 checks: task 1 on the 52 subjects, direct 6-month classification, Fig. B and C | Not started |
| FHNN+ variants (AR1, AR3–AR7) | After Aim 1. AR7 and AR6 come first, because the template is strong. |
| Other bands, densities and site harmonization | Exploratory. They use nested selection. |
| Aim 2 frozen | Due Dec 6 |

Page: [[impl-pending]].

## 9. Open decisions
- Whether to keep `cfg36` or to use `cfg00` for all encoders, if the team wants the simplest setting. The test gain of `cfg36` is small.
- Whether the early-stopping score uses AUC alone.
- Whether all encoders use the same sweep protocol and budget. The plan recommends yes, and logs it as a deviation from study-design rule 6.
- Whether the group template and the other references appear in the report as baselines. The proposal says no baselines.

## Related
[[final-project]] · [[final-project-implementation-plan]] · [[final-project-study-design]] · [[final-project-proposal]] · [[impl-overview]] · [[impl-aim1-sweep]] · [[impl-aim2]] · [[impl-aim2-tune]] · [[impl-aim2-explore]] · [[results-aim2-explore]] · [[impl-theta-band]] · [[impl-pending]] · [[link-prediction]] · [[small-sample-evaluation]]

## Sources
[[fhnn-vci-code]] · [[project-readme]]
