---
title: "Results: Aim 2 Exploratory Models (PLV Features, Other Classifiers)"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, aim2, moca, exploratory, plv, alpha, theta, maxT]
updated: 2026-11-28
---

# Results: Aim 2 Exploratory Models

More feature types and classifiers for the Aim 2 MoCA tasks (user requests, 2026-11-27). The pre-specified models of [[results-aim2-alpha]] use only the FHNN embeddings. This page asks two questions:

1. Does the visit-1 PLV connectivity itself (no FHNN) predict MoCA better than the FHNN embeddings?
2. Do other model types help? Three families were tested: `base` (CPM, Riemannian tangent space, graph metrics, band fusion, ensemble), `new` (9 classifiers not used before) and `extra` (6 regression models not used before).

**This analysis is exploratory.** It was designed after the Aim 2 results were known, and the families `new` and `extra` were chosen after the `base` results were known. It tests 51 models (16 model types) for `current`, 59 (19 types) for `current_reg` and 63 (20 types) for `moca6m`. Read the **maxT p (all)** column, not the best BA. Code and method: [[impl-aim2-explore]]. The families `new` (regression part) and `extra` of `current_reg` and `moca6m` came from a `/loop` model search (goal: at least 15 model types for each task). How the loop worked: [[impl-aim2-explore]] § `/loop` model search. Its summary is in `results/aim2/explore/loop_summary.md`. All numbers are aggregate. Part of [[results-overview]].

## Main results

| Task | Best brain-only model (by BA) | BA | AUC | Perm. p | maxT p (all) | Pre-specified FHNN |
|---|---|---|---|---|---|---|
| `current` (1-month class) | `graph_alpha` + `hgb` | 0.702 | 0.704 | 0.010 | 0.104 | BA 0.44–0.56, AUC 0.43–0.59 |
| `current_reg` (1-month score) | `graph_alpha` + `et` | 0.679 | 0.689 | 0.010 | **0.080** | (no regression model) |
| `moca6m` (6-month score) | `fhnn_tan` + `bayes` | 0.674 | 0.719 | 0.025 | 0.289 | M4: BA 0.681, AUC 0.691 |
| `moca6m` reference | linear regression on the 1-month MoCA | 0.806 | 0.843 | — | — | |

- **No brain-only model passes the family-wise test in any task.** The lowest maxT p is 0.080 (`current_reg`).
- **No brain model predicts a MoCA score better than the mean.** R² is at most 0.11 for the 1-month score and 0.05 for the 6-month score. The 1-month MoCA alone gives R² 0.39 for the 6-month score.
- **The 1-month MoCA stays the best predictor of the 6-month class**, and the brain features add nothing to it.

### Best models with all metrics
F1 = F1 of the impaired class (the positive class). BA, sensitivity, specificity and F1 use the cut of each model (probability 0.5, the training prior for `gp` / `knn` / `gnb`, or a predicted score < 25.5). ROC-AUC uses no cut. The pre-specified FHNN rows come from [[results-aim2-alpha]].

| Task | Model | BA [95% CI] | Sensitivity | Specificity | F1 | ROC-AUC [95% CI] | Corrected p |
|---|---|---|---|---|---|---|---|
| 1-month | Exploratory, best classifier: `graph_alpha` + gradient boosting | 0.702 [0.59, 0.81] | 0.690 | 0.714 | 0.656 | 0.704 [0.57, 0.84] | 0.104 (max-T, 51 models) |
| 1-month | Exploratory, best score regression: `graph_alpha` + extra trees | 0.679 [0.57, 0.78] | 0.621 | 0.738 | 0.621 | 0.689 [0.56, 0.81] | 0.080 (max-T, 59 models) |
| 1-month | Pre-specified FHNN, best: M3 (alpha) | 0.560 [0.455, 0.663] | 0.310 | 0.810 | 0.391 | 0.494 [0.351, 0.645] | 0.787 (Holm) |
| 6-month | Pre-specified FHNN, best: M4 (alpha) | 0.681 [0.545, 0.819] | 0.500 | 0.861 | 0.552 | 0.691 [0.519, 0.849] | 0.048 (Holm, 4 models) |
| 6-month | Exploratory, best brain-only: `fhnn_tan` + Bayesian ridge | 0.674 [0.53, 0.81] | 0.625 | 0.722 | 0.556 | 0.719 [0.56, 0.86] | 0.289 (max-T, 63 models) |
| 6-month | 1-month MoCA + brain features (`subnet_ab` + `resid`) | 0.792 [0.66, 0.90] | 0.750 | 0.833 | 0.706 | 0.845 [0.71, 0.95] | 0.010 (max-T) |
| 6-month | Reference: 1-month MoCA alone | 0.806 [0.68, 0.91] | 0.750 | 0.861 | 0.727 | 0.843 [0.70, 0.95] | — |

- The p of the 1-month MoCA + brain row comes from the 1-month MoCA, not from the brain (§ 3).
- **Figure:** `figures/aim2_best_results_bars.png` (and `.pdf`), made by `scripts/plot_aim2_best_bars.py` ([[impl-aim2-explore]]). It has one bar panel for each task (BA, sensitivity, specificity, F1, ROC-AUC, with 95% CIs for BA and AUC), and a short description of each model with its values.

## How to read this page
- **Subjects and folds** are the same as in [[results-aim2-alpha]]: 71 subjects for `current` and `current_reg`, 52 for `moca6m`, and the same 5 outer folds. Every scaler, PCA, tangent-space reference, CPM edge selection and grid choice is fitted inside the training part of each fold.
- **Tasks.** `current`: classify the 1-month class (impaired = MoCA ≤ 25). `current_reg` (new): regress the 1-month MoCA score, then call a prediction below 25.5 impaired. It uses the full score, not only the class. `moca6m`: regress the 6-month score, impaired below 25.5 (as before).
- **BA** = balanced accuracy (chance 0.50). **AUC** = ROC-AUC of the continuous score (chance 0.50). CIs: 2000 class-stratified subject bootstraps. **Sens / Spec**: impaired is the positive class. **MAE** in MoCA points. **R²** = 0 means no better than the training mean.
- **Perm. p** = per-model permutation p (200 label shuffles within site, whole pipeline refitted). **maxT p** = family-wise p (max-statistic method): the null distribution is the best BA over the models in each shuffle. **maxT p (family)** corrects over the models of one family. **maxT p (all)** corrects over all models of the task in all families. The families use the same shuffle seeds, so shuffle i has the same labels in every family. Use maxT p (all), because the best of many models is biased upward. With 200 shuffles, the smallest possible p is 0.005.
- The p values test BA, not MAE or AUC.
- **Model-type tables** have one row for each model type (estimator): its best feature set, by MAE for the regression tasks and by BA for `current`. The family tables have all models, sorted by BA. The top row has selection bias.

## Feature sets
All from the visit-1 PLV matrix (`plv_<band>.npy`), except `fhnn_*`.

| Name | Content | Size |
|---|---|---|
| `edges_<b>` | upper-triangle PLV | 4005 |
| `tangent_<b>` | PLV + I made SPD; Riemannian tangent space at the log-Euclidean mean of the training subjects | 4095 |
| `logm_<b>` | log-Euclidean vector of the SPD matrix (input of `mdm`) | 4095 |
| `strength_<b>` | node strength (mean PLV of each ROI) | 90 |
| `graph_<b>` | strength + weighted clustering (Onnela) of each ROI + 4 global values (mean PLV, SD, mean clustering, global efficiency) | 184 |
| `subnet_<b>` | mean PLV within and between Baker's 8 subnetworks and the 38 other ROIs ([[functional-subnetwork-definitions]]) | 45 |
| `*_ab` | alpha and theta together | 2× |
| `fhnn_tan`, `fhnn_rad` | FHNN tangent features (as M4) and radii (as M1/M2), alpha encoder of the fold | 180, 90 |

**Models.**
- Family `base`: `lr` (standardise → L2 logistic / ridge), `pca_lr` (PCA 5–20 first), `svm` (RBF), `rf` (random forest, 500 trees), `cpm` (CPM, edge threshold p < 0.001–0.05), `tan_lr` (tangent space → `lr`), `ens` (soft vote of `subnet_alpha|lr`, `graph_alpha|rf`, `subnet_theta|lr`, `fhnn_tan|lr`), `resid` (`moca6m` only: 1-month MoCA linear regression, then ridge on the brain features for the residual).
- Family `new`: `slda` (shrinkage LDA), `pls` (PLS-DA / PLS regression), `mdm` (Riemannian minimum distance to the class mean), `gp` (Gaussian process, RBF kernel), `et` (extra trees, 1000 trees), `hgb` (histogram gradient boosting, depth 2), `l1` (L1 linear SVM / lasso), `knn` (cosine k-NN), `gnb` (F-test selection → Gaussian naive Bayes). `slda`, `mdm` and `gnb` are classifiers only.
- Family `extra` (regression tasks only): `enet` (elastic net), `kridge` (RBF kernel ridge), `bayes` (Bayesian ridge), `huber` (Huber regression), `mlp` (1 hidden layer of 16 units), `quant` (median regression).

## 1. Task `current` (1-month class, 71 subjects, 29 impaired)
Families `base` (26 models) and `new` (25 models). Family `extra` has no classifiers.

### Model types
{{types_current}}

### Family `base`
{{current}}

### Family `new`
{{current_new}}

- **The best model is `graph_alpha|hgb`**: BA 0.702 (lower CI 0.59), AUC 0.704 (lower CI 0.57), per-model p 0.010. **But its maxT p (all) is 0.104.** In about 10% of the label shuffles, the best of the 51 models reached BA 0.702 or more. So after the correction for 51 models, no model in `current` is above chance.
- **The alpha graph metrics with a nonlinear model rank highest.** Three of the four best rows use `graph_alpha` (`hgb` 0.702, `gp` 0.677, `rf` 0.634), and the four nonlinear models on `graph_alpha` (`rf`, `gp`, `et`, `hgb`) give AUC 0.67–0.71. Linear models on the same features are near chance (AUC 0.50–0.57). This pattern may be real, but the family `new` was chosen after `graph_alpha|rf` was known to be the best `base` model.
- **Raw PLV features rank above the FHNN embeddings.** The FHNN rows give BA 0.47–0.55 (best `fhnn_rad|et` 0.553, AUC 0.595). The pre-specified FHNN models give BA ≤ 0.56 and AUC ≤ 0.59.
- With only the 26 `base` models, `graph_alpha|rf` had maxT p 0.40. With the 51 models of both families, its maxT p (all) is 0.54.

## 2. Task `current_reg` (regress the 1-month score, 71 subjects)
Families `base` (26), `new` (16) and `extra` (17).

### Model types
{{types_current_reg}}

### Family `base`
{{current_reg}}

### Family `new`
{{current_reg_new}}

### Family `extra`
{{current_reg_extra}}

- **The best model is `graph_alpha|et`**: BA 0.679, AUC 0.689, MAE 2.81, per-model p 0.010, **maxT p (all) 0.080**. This is the lowest maxT p of all three tasks, but it does not reach 0.05.
- **The lowest MAE is `subnet_alpha|hgb`** (2.71, R² 0.03, BA 0.597). R² is between −0.63 and 0.11 over the 59 models. No model explains more than about 11% of the variance of the 1-month score, and most are at or below the mean. Any signal is in the ranking (AUC up to about 0.69), not in the score.
- **The best model changes between `current` and `current_reg`**, with the same subjects and the same class labels. `graph_alpha|hgb` gives BA 0.702 in `current` but 0.591 here. `graph_alpha|et` gives 0.605 in `current` but 0.679 here. The four nonlinear models on `graph_alpha` give AUC 0.57–0.69 here (0.67–0.71 in `current`). This instability is what a weak signal or no signal gives.
- 11 of the 59 models have a per-model p below 0.05 (about 3 are expected if there is no signal). But the models share features and labels, so these counts are not independent. Use maxT p.
- **Comparison with FHNN.** The FHNN features here give MAE 2.86–3.45 and BA 0.44–0.63 (best `fhnn_rad|et`: BA 0.633, AUC 0.672, MAE 2.86). The PLV summary features give the lowest MAE values (2.71–2.80), but the difference is about 0.15 MoCA points.

## 3. Task `moca6m` (6-month score, 52 subjects, 16 impaired)
Families `base` (30), `new` (16) and `extra` (17). `resid` takes the 1-month MoCA as an input. All other models are brain-only.

### Model types
{{types_moca6m}}

### Family `base`
{{moca6m}}

### Family `new`
{{moca6m_new}}

### Family `extra`
{{moca6m_extra}}

| Reference | MAE | R² | BA | AUC |
|---|---|---|---|---|
| Linear regression on the 1-month MoCA | 2.12 | 0.39 | 0.806 | 0.843 |
| FHNN pre-specified M4 (`aim2_classify.py`, Holm p 0.048) | 2.82 | −0.06 | 0.681 | 0.691 |
| FHNN pre-specified M3 (lowest pre-specified FHNN MAE) | 2.68 | 0.01 | 0.458 | 0.566 |
| FHNN nested M1 (`aim2_tune.py --nested`) | 2.63 | 0.07 | 0.618 | 0.684 |

- **No brain-only model is better than the pre-specified M4** (BA 0.681, AUC 0.691, [[results-aim2-alpha]]). The best brain-only BA is 0.674 (`fhnn_tan|bayes`, AUC 0.719). But its MAE is 3.91 and its R² is −0.68: the cut is good by chance, not the score prediction. Then follow `graph_alpha|huber` (0.653) and `fhnn_rad|et` (0.649). The lowest brain-only maxT p (all) is 0.29.
- **The lowest brain-only MAE is `subnet_alpha|gp`** (2.62, R² 0.01, BA 0.573). This is about 0.5 MoCA points worse than the 1-month MoCA reference, and about the same as the FHNN models (nested M1 2.63, M3 2.68). Every brain-only R² is between −0.71 and 0.05.
- **The FHNN features do as well as the PLV features here.** Three of the five best brain-only rows use `fhnn_tan` or `fhnn_rad`.
- **The brain adds nothing to the 1-month MoCA.** The `resid` models give BA 0.76–0.79 and AUC 0.83–0.85 (best MAE 2.13, R² 0.385). The 1-month MoCA alone gives BA 0.806, AUC 0.843, MAE 2.12 and R² 0.388. The small maxT p of `resid` (0.010) comes from the 1-month MoCA: a shuffle of the 6-month labels also breaks their link with the 1-month MoCA.

## 4. The M4 `moca6m` result depends on the ridge grid
In this run `fhnn_tan|lr` (the same features and model as M4) gives BA 0.503 in `moca6m`, against 0.681 for the pre-specified M4. The only difference is the ridge alpha grid. A direct check (same code as `aim2_classify.py`, only the grid changed):

| Ridge alpha grid | BA | AUC |
|---|---|---|
| {0.1, 1, 10, 100} (pre-specified) | 0.681 | 0.691 |
| {10, 100} | 0.681 | 0.691 |
| fixed 0.1 / 1 / 10 / 100 | 0.674 / 0.674 / 0.656 / 0.681 | 0.719 / 0.720 / 0.710 / 0.691 |
| fixed 1000 | 0.597 | 0.613 |
| {1, 10, 100, 1000, 10⁴} (this page) | 0.503 | 0.507 |

- With a fixed alpha of 100 or less, M4 gives BA 0.66–0.68 and AUC 0.69–0.72. So the result is not one lucky alpha.
- But when the grid has large values, the inner CV (scored by MAE) picks them. The model then predicts close to the mean, and BA falls to chance. The inner CV prefers "predict the mean" because the score predictions are not better than the mean (R² ≈ 0 in [[results-aim2-alpha]]).
- Meaning: the FHNN tangent features may carry some ranking information about the 6-month class. They do not predict the 6-month score. The pre-specified M4 result depends on a grid that stopped at alpha 100.

## 5. Meaning
- **No brain-only model passes the family-wise test** in any task (lowest maxT p (all): 0.080 in `current_reg`, 0.104 in `current`, 0.29 in `moca6m`). So this search gives no evidence that any feature set or model type predicts MoCA.
- **The most consistent hint** is the alpha graph metrics (node strength and clustering) with a nonlinear model, for the 1-month class. These models rank near the top in both `current` and `current_reg`. But the best model changes between the two tasks, and the families `new` and `extra` were chosen after the `base` results were known.
- **For the 1-month class, simple PLV summaries rank above the FHNN embeddings** (best BA 0.70 against 0.55 for the FHNN rows of `current`). This is not evidence that PLV beats FHNN, because no model passes max-T.
- **For the 6-month class, nothing beats the pre-specified M4**, and M4 itself depends on the ridge grid. The FHNN and PLV features perform about the same.
- **No brain model predicts a MoCA score** (R² at most 0.11). No brain model reaches the 1-month MoCA reference, and the brain features add nothing to it.
- **A possible next step:** name one model (for example `graph_alpha` + one nonlinear model for the 1-month class) before any new run. Then test it alone with repeated CV (other outer folds) and 1000 shuffles, with no correction for 51 to 63 models. A cohort that is not in this data would be a stronger test.

## Related
[[results-overview]] · [[impl-aim2-explore]] · [[results-aim2-tfm]] (tabular foundation models, same protocol) · [[results-aim2-alpha]] · [[results-aim2-theta]] · [[results-aim2-subnetworks]] · [[impl-aim2]] · [[impl-aim2-tune]] · [[small-sample-evaluation]] · [[brain-network-graph-metrics]] · [[functional-subnetwork-definitions]]
