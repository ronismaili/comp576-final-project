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
| Model type | Family | Best features (by BA) | BA | AUC | Perm. p | maxT p (all) |
|---|---|---|---|---|---|---|
| `hgb` | new | `graph_alpha` | 0.702 | 0.704 | 0.010 | 0.104 |
| `gp` | new | `graph_alpha` | 0.677 | 0.667 | 0.005 | 0.229 |
| `rf` | base | `graph_alpha` | 0.634 | 0.680 | 0.040 | 0.542 |
| `tan_lr` | base | `tangent_theta` | 0.633 | 0.559 | 0.055 | 0.567 |
| `cpm` | base | `edges_alpha` | 0.615 | 0.615 | 0.100 | 0.677 |
| `lr` | base | `edges_ab` | 0.612 | 0.573 | 0.075 | 0.682 |
| `mdm` | new | `logm_alpha` | 0.609 | 0.614 | 0.109 | 0.721 |
| `et` | new | `graph_alpha` | 0.605 | 0.709 | 0.080 | 0.741 |
| `slda` | new | `graph_alpha` | 0.603 | 0.541 | 0.134 | 0.761 |
| `gnb` | new | `edges_alpha` | 0.597 | 0.618 | 0.184 | 0.786 |
| `svm` | base | `subnet_alpha` | 0.579 | 0.595 | 0.174 | 0.866 |
| `pls` | new | `edges_alpha` | 0.573 | 0.599 | 0.244 | 0.881 |
| `ens` | base | `ens` | 0.564 | 0.565 | 0.239 | 0.905 |
| `pca_lr` | base | `edges_alpha` | 0.562 | 0.595 | 0.289 | 0.935 |
| `knn` | new | `subnet_alpha` | 0.546 | 0.566 | 0.353 | 0.980 |
| `l1` | new | `graph_alpha` | 0.520 | 0.502 | 0.383 | 1.000 |

### Family `base`
| Features | Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (family) | maxT p (all) |
|---|---|---|---|---|---|---|---|---|
| `graph_alpha` | `rf` | 0.634 [0.52, 0.74] | 0.680 [0.54, 0.80] | 0.48 | 0.79 | 0.040 | 0.398 | 0.542 |
| `tangent_theta` | `tan_lr` | 0.633 [0.52, 0.75] | 0.559 [0.41, 0.70] | 0.55 | 0.71 | 0.055 | 0.423 | 0.567 |
| `subnet_theta` | `rf` | 0.616 [0.50, 0.73] | 0.599 [0.47, 0.73] | 0.52 | 0.71 | 0.060 | 0.517 | 0.657 |
| `edges_alpha` | `cpm` | 0.615 [0.50, 0.73] | 0.615 [0.48, 0.75] | 0.59 | 0.64 | 0.100 | 0.557 | 0.677 |
| `edges_ab` | `lr` | 0.612 [0.50, 0.72] | 0.573 [0.43, 0.71] | 0.41 | 0.81 | 0.075 | 0.562 | 0.682 |
| `tangent_alpha` | `tan_lr` | 0.612 [0.51, 0.72] | 0.562 [0.41, 0.70] | 0.41 | 0.81 | 0.070 | 0.562 | 0.682 |
| `subnet_alpha` | `rf` | 0.610 [0.50, 0.72] | 0.660 [0.53, 0.78] | 0.48 | 0.74 | 0.085 | 0.572 | 0.692 |
| `subnet_alpha` | `svm` | 0.579 [0.46, 0.70] | 0.595 [0.45, 0.73] | 0.59 | 0.57 | 0.174 | 0.811 | 0.866 |
| `graph_alpha` | `lr` | 0.573 [0.46, 0.69] | 0.568 [0.43, 0.71] | 0.55 | 0.60 | 0.244 | 0.831 | 0.881 |
| `edges_alpha` | `lr` | 0.569 [0.45, 0.68] | 0.577 [0.43, 0.72] | 0.45 | 0.69 | 0.214 | 0.841 | 0.886 |
| `edges_theta` | `lr` | 0.569 [0.45, 0.68] | 0.566 [0.43, 0.69] | 0.45 | 0.69 | 0.179 | 0.841 | 0.886 |
| `ens` | `ens` | 0.564 [0.45, 0.68] | 0.565 [0.42, 0.70] | 0.41 | 0.71 | 0.239 | 0.851 | 0.905 |
| `edges_alpha` | `pca_lr` | 0.562 [0.44, 0.67] | 0.595 [0.46, 0.73] | 0.55 | 0.57 | 0.289 | 0.871 | 0.935 |
| `strength_alpha` | `rf` | 0.557 [0.44, 0.67] | 0.631 [0.50, 0.76] | 0.45 | 0.67 | 0.224 | 0.886 | 0.945 |
| `graph_theta` | `lr` | 0.555 [0.44, 0.67] | 0.515 [0.37, 0.66] | 0.59 | 0.52 | 0.323 | 0.886 | 0.945 |
| `subnet_theta` | `lr` | 0.534 [0.41, 0.65] | 0.491 [0.35, 0.63] | 0.45 | 0.62 | 0.453 | 0.980 | 0.990 |
| `fhnn_rad+subnet_alpha` | `lr` | 0.522 [0.41, 0.64] | 0.539 [0.41, 0.67] | 0.45 | 0.60 | 0.463 | 0.995 | 1.000 |
| `strength_alpha` | `lr` | 0.515 [0.40, 0.63] | 0.514 [0.38, 0.65] | 0.48 | 0.55 | 0.522 | 0.995 | 1.000 |
| `fhnn_rad` | `rf` | 0.512 [0.40, 0.62] | 0.563 [0.43, 0.69] | 0.31 | 0.71 | 0.373 | 0.995 | 1.000 |
| `strength_alpha` | `svm` | 0.490 [0.37, 0.60] | 0.593 [0.45, 0.72] | 0.55 | 0.43 | 0.557 | 0.995 | 1.000 |
| `strength_ab` | `lr` | 0.479 [0.37, 0.60] | 0.475 [0.33, 0.62] | 0.48 | 0.48 | 0.701 | 0.995 | 1.000 |
| `fhnn_tan` | `lr` | 0.470 [0.36, 0.58] | 0.502 [0.37, 0.64] | 0.34 | 0.60 | 0.716 | 1.000 | 1.000 |
| `subnet_alpha` | `lr` | 0.462 [0.35, 0.58] | 0.518 [0.37, 0.65] | 0.45 | 0.48 | 0.771 | 1.000 | 1.000 |
| `subnet_ab` | `lr` | 0.457 [0.34, 0.58] | 0.461 [0.32, 0.60] | 0.41 | 0.50 | 0.776 | 1.000 | 1.000 |
| `strength_theta` | `lr` | 0.457 [0.34, 0.57] | 0.458 [0.31, 0.61] | 0.41 | 0.50 | 0.811 | 1.000 | 1.000 |
| `edges_theta` | `cpm` | 0.364 [0.25, 0.48] | 0.434 [0.30, 0.57] | 0.28 | 0.45 | 0.985 | 1.000 | 1.000 |

### Family `new`
| Features | Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (family) | maxT p (all) |
|---|---|---|---|---|---|---|---|---|
| `graph_alpha` | `hgb` | 0.702 [0.59, 0.81] | 0.704 [0.57, 0.84] | 0.69 | 0.71 | 0.010 | 0.060 | 0.104 |
| `graph_alpha` | `gp` | 0.677 [0.57, 0.78] | 0.667 [0.53, 0.79] | 0.76 | 0.60 | 0.005 | 0.164 | 0.229 |
| `subnet_alpha` | `gp` | 0.640 [0.54, 0.74] | 0.667 [0.54, 0.79] | 0.83 | 0.45 | 0.045 | 0.388 | 0.478 |
| `logm_alpha` | `mdm` | 0.609 [0.49, 0.72] | 0.614 [0.47, 0.74] | 0.55 | 0.67 | 0.109 | 0.642 | 0.721 |
| `graph_alpha` | `et` | 0.605 [0.49, 0.71] | 0.709 [0.57, 0.83] | 0.45 | 0.76 | 0.080 | 0.657 | 0.741 |
| `graph_alpha` | `slda` | 0.603 [0.49, 0.72] | 0.541 [0.40, 0.69] | 0.59 | 0.62 | 0.134 | 0.677 | 0.761 |
| `edges_alpha` | `gnb` | 0.597 [0.49, 0.71] | 0.618 [0.48, 0.75] | 0.55 | 0.64 | 0.184 | 0.716 | 0.786 |
| `subnet_alpha` | `et` | 0.580 [0.46, 0.70] | 0.662 [0.53, 0.78] | 0.52 | 0.64 | 0.199 | 0.796 | 0.866 |
| `graph_alpha` | `gnb` | 0.575 [0.46, 0.69] | 0.631 [0.49, 0.76] | 0.48 | 0.67 | 0.244 | 0.821 | 0.881 |
| `edges_alpha` | `pls` | 0.573 [0.45, 0.69] | 0.599 [0.46, 0.73] | 0.55 | 0.60 | 0.244 | 0.826 | 0.881 |
| `graph_alpha` | `pls` | 0.567 [0.45, 0.68] | 0.543 [0.40, 0.68] | 0.59 | 0.55 | 0.239 | 0.866 | 0.900 |
| `subnet_alpha` | `hgb` | 0.563 [0.45, 0.68] | 0.663 [0.54, 0.79] | 0.48 | 0.64 | 0.234 | 0.896 | 0.930 |
| `logm_theta` | `mdm` | 0.556 [0.44, 0.67] | 0.599 [0.46, 0.73] | 0.52 | 0.60 | 0.408 | 0.910 | 0.945 |
| `fhnn_rad` | `et` | 0.553 [0.44, 0.66] | 0.595 [0.46, 0.72] | 0.34 | 0.76 | 0.219 | 0.915 | 0.955 |
| `edges_alpha` | `slda` | 0.552 [0.44, 0.66] | 0.551 [0.40, 0.69] | 0.41 | 0.69 | 0.279 | 0.915 | 0.955 |
| `subnet_alpha` | `knn` | 0.546 [0.43, 0.66] | 0.566 [0.43, 0.69] | 0.45 | 0.64 | 0.353 | 0.930 | 0.980 |
| `graph_alpha` | `knn` | 0.530 [0.41, 0.65] | 0.641 [0.50, 0.77] | 0.66 | 0.40 | 0.413 | 0.965 | 0.990 |
| `edges_theta` | `pls` | 0.527 [0.41, 0.65] | 0.542 [0.41, 0.68] | 0.48 | 0.57 | 0.478 | 0.975 | 1.000 |
| `graph_alpha` | `l1` | 0.520 [0.43, 0.61] | 0.502 [0.38, 0.62] | 0.21 | 0.83 | 0.383 | 0.995 | 1.000 |
| `subnet_theta` | `gp` | 0.509 [0.41, 0.60] | 0.539 [0.40, 0.67] | 0.83 | 0.19 | 0.368 | 1.000 | 1.000 |
| `edges_alpha` | `l1` | 0.492 [0.42, 0.57] | 0.488 [0.39, 0.58] | 0.10 | 0.88 | 0.552 | 1.000 | 1.000 |
| `fhnn_tan` | `pls` | 0.487 [0.37, 0.61] | 0.546 [0.41, 0.68] | 0.38 | 0.60 | 0.622 | 1.000 | 1.000 |
| `fhnn_tan` | `slda` | 0.487 [0.36, 0.60] | 0.510 [0.37, 0.65] | 0.38 | 0.60 | 0.602 | 1.000 | 1.000 |
| `subnet_theta` | `slda` | 0.486 [0.37, 0.60] | 0.462 [0.31, 0.61] | 0.45 | 0.52 | 0.657 | 1.000 | 1.000 |
| `subnet_alpha` | `slda` | 0.475 [0.36, 0.59] | 0.483 [0.34, 0.62] | 0.38 | 0.57 | 0.711 | 1.000 | 1.000 |

- **The best model is `graph_alpha|hgb`**: BA 0.702 (lower CI 0.59), AUC 0.704 (lower CI 0.57), per-model p 0.010. **But its maxT p (all) is 0.104.** In about 10% of the label shuffles, the best of the 51 models reached BA 0.702 or more. So after the correction for 51 models, no model in `current` is above chance.
- **The alpha graph metrics with a nonlinear model rank highest.** Three of the four best rows use `graph_alpha` (`hgb` 0.702, `gp` 0.677, `rf` 0.634), and the four nonlinear models on `graph_alpha` (`rf`, `gp`, `et`, `hgb`) give AUC 0.67–0.71. Linear models on the same features are near chance (AUC 0.50–0.57). This pattern may be real, but the family `new` was chosen after `graph_alpha|rf` was known to be the best `base` model.
- **Raw PLV features rank above the FHNN embeddings.** The FHNN rows give BA 0.47–0.55 (best `fhnn_rad|et` 0.553, AUC 0.595). The pre-specified FHNN models give BA ≤ 0.56 and AUC ≤ 0.59.
- With only the 26 `base` models, `graph_alpha|rf` had maxT p 0.40. With the 51 models of both families, its maxT p (all) is 0.54.

## 2. Task `current_reg` (regress the 1-month score, 71 subjects)
Families `base` (26), `new` (16) and `extra` (17).

### Model types
| Model type | Family | Best features (by MAE) | MAE | R² | BA | AUC | Perm. p | maxT p (all) |
|---|---|---|---|---|---|---|---|---|
| `hgb` | new | `subnet_alpha` | 2.71 | 0.03 | 0.597 | 0.649 | 0.100 | 0.726 |
| `et` | new | `subnet_alpha` | 2.78 | 0.04 | 0.579 | 0.659 | 0.154 | 0.816 |
| `rf` | base | `subnet_alpha` | 2.79 | 0.05 | 0.596 | 0.627 | 0.109 | 0.731 |
| `svm` | base | `strength_alpha` | 2.80 | -0.02 | 0.565 | 0.625 | 0.080 | 0.881 |
| `ens` | base | `ens` | 2.83 | 0.06 | 0.544 | 0.620 | 0.264 | 0.955 |
| `knn` | new | `subnet_alpha` | 2.87 | 0.05 | 0.592 | 0.636 | 0.100 | 0.736 |
| `kridge` | extra | `subnet_alpha` | 2.87 | 0.05 | 0.550 | 0.637 | 0.179 | 0.950 |
| `lr` | base | `edges_alpha` | 2.89 | 0.02 | 0.609 | 0.592 | 0.055 | 0.657 |
| `enet` | extra | `subnet_alpha` | 2.90 | 0.04 | 0.579 | 0.599 | 0.090 | 0.816 |
| `tan_lr` | base | `tangent_alpha` | 2.91 | -0.02 | 0.522 | 0.559 | 0.418 | 0.990 |
| `pca_lr` | base | `edges_alpha` | 2.92 | 0.01 | 0.544 | 0.568 | 0.363 | 0.955 |
| `quant` | extra | `subnet_alpha` | 2.93 | -0.07 | 0.500 | 0.502 | 0.682 | 1.000 |
| `l1` | new | `edges_alpha` | 2.96 | 0.00 | 0.522 | 0.527 | 0.318 | 0.990 |
| `gp` | new | `subnet_alpha` | 2.97 | -0.07 | 0.472 | 0.524 | 0.284 | 1.000 |
| `bayes` | extra | `subnet_alpha` | 2.98 | -0.01 | 0.437 | 0.490 | 0.587 | 1.000 |
| `pls` | new | `edges_theta` | 3.00 | -0.03 | 0.568 | 0.601 | 0.259 | 0.871 |
| `cpm` | base | `edges_theta` | 3.13 | -0.12 | 0.573 | 0.587 | 0.204 | 0.851 |
| `huber` | extra | `subnet_alpha` | 3.15 | -0.20 | 0.541 | 0.548 | 0.318 | 0.955 |
| `mlp` | extra | `subnet_alpha` | 3.20 | -0.14 | 0.505 | 0.530 | 0.527 | 1.000 |

### Family `base`
| Features | Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (family) | maxT p (all) | MAE | R² |
|---|---|---|---|---|---|---|---|---|---|---|
| `graph_theta` | `lr` | 0.615 [0.50, 0.73] | 0.577 [0.44, 0.71] | 0.59 | 0.64 | 0.030 | 0.408 | 0.607 | 2.99 | 0.01 |
| `edges_alpha` | `lr` | 0.609 [0.49, 0.72] | 0.592 [0.45, 0.73] | 0.55 | 0.67 | 0.055 | 0.448 | 0.657 | 2.89 | 0.02 |
| `subnet_theta` | `lr` | 0.608 [0.48, 0.72] | 0.612 [0.48, 0.75] | 0.62 | 0.60 | 0.040 | 0.488 | 0.672 | 2.92 | 0.01 |
| `edges_alpha` | `cpm` | 0.604 [0.49, 0.72] | 0.548 [0.40, 0.69] | 0.52 | 0.69 | 0.114 | 0.522 | 0.692 | 3.20 | -0.20 |
| `subnet_alpha` | `rf` | 0.596 [0.48, 0.71] | 0.627 [0.49, 0.75] | 0.62 | 0.57 | 0.109 | 0.587 | 0.731 | 2.79 | 0.05 |
| `graph_alpha` | `rf` | 0.591 [0.47, 0.70] | 0.631 [0.49, 0.76] | 0.59 | 0.60 | 0.139 | 0.632 | 0.741 | 2.97 | -0.01 |
| `edges_ab` | `lr` | 0.587 [0.47, 0.70] | 0.577 [0.44, 0.71] | 0.48 | 0.69 | 0.100 | 0.647 | 0.761 | 2.97 | -0.05 |
| `strength_ab` | `lr` | 0.585 [0.47, 0.70] | 0.528 [0.39, 0.67] | 0.55 | 0.62 | 0.095 | 0.657 | 0.786 | 2.97 | -0.01 |
| `graph_alpha` | `lr` | 0.584 [0.47, 0.70] | 0.597 [0.45, 0.74] | 0.62 | 0.55 | 0.060 | 0.662 | 0.786 | 2.97 | 0.03 |
| `edges_theta` | `cpm` | 0.573 [0.45, 0.70] | 0.587 [0.45, 0.72] | 0.55 | 0.60 | 0.204 | 0.726 | 0.851 | 3.13 | -0.12 |
| `subnet_ab` | `lr` | 0.573 [0.45, 0.69] | 0.608 [0.47, 0.75] | 0.55 | 0.60 | 0.149 | 0.726 | 0.851 | 2.93 | 0.01 |
| `fhnn_rad+subnet_alpha` | `lr` | 0.569 [0.45, 0.68] | 0.585 [0.44, 0.72] | 0.45 | 0.69 | 0.085 | 0.736 | 0.861 | 2.89 | 0.03 |
| `tangent_theta` | `tan_lr` | 0.568 [0.45, 0.68] | 0.557 [0.42, 0.70] | 0.52 | 0.62 | 0.164 | 0.746 | 0.871 | 2.92 | -0.02 |
| `subnet_alpha` | `svm` | 0.567 [0.47, 0.66] | 0.638 [0.50, 0.76] | 0.28 | 0.86 | 0.050 | 0.756 | 0.876 | 2.87 | -0.04 |
| `strength_alpha` | `svm` | 0.565 [0.46, 0.67] | 0.625 [0.49, 0.75] | 0.34 | 0.79 | 0.080 | 0.756 | 0.881 | 2.80 | -0.02 |
| `fhnn_rad` | `rf` | 0.563 [0.45, 0.68] | 0.620 [0.48, 0.75] | 0.48 | 0.64 | 0.189 | 0.761 | 0.891 | 2.89 | 0.02 |
| `edges_theta` | `lr` | 0.563 [0.44, 0.68] | 0.565 [0.43, 0.71] | 0.48 | 0.64 | 0.184 | 0.761 | 0.891 | 2.98 | -0.02 |
| `strength_alpha` | `rf` | 0.555 [0.43, 0.67] | 0.603 [0.46, 0.73] | 0.59 | 0.52 | 0.219 | 0.796 | 0.920 | 2.96 | 0.01 |
| `edges_alpha` | `pca_lr` | 0.544 [0.42, 0.66] | 0.568 [0.43, 0.70] | 0.52 | 0.57 | 0.363 | 0.866 | 0.955 | 2.92 | 0.01 |
| `ens` | `ens` | 0.544 [0.42, 0.66] | 0.620 [0.48, 0.75] | 0.52 | 0.57 | 0.264 | 0.866 | 0.955 | 2.83 | 0.06 |
| `subnet_theta` | `rf` | 0.543 [0.42, 0.65] | 0.530 [0.39, 0.67] | 0.59 | 0.50 | 0.338 | 0.871 | 0.955 | 3.09 | -0.11 |
| `strength_alpha` | `lr` | 0.539 [0.42, 0.66] | 0.522 [0.38, 0.65] | 0.48 | 0.60 | 0.174 | 0.900 | 0.965 | 2.97 | -0.01 |
| `strength_theta` | `lr` | 0.538 [0.42, 0.66] | 0.539 [0.40, 0.67] | 0.55 | 0.52 | 0.199 | 0.900 | 0.965 | 2.97 | -0.01 |
| `tangent_alpha` | `tan_lr` | 0.522 [0.40, 0.64] | 0.559 [0.41, 0.70] | 0.45 | 0.60 | 0.418 | 0.935 | 0.990 | 2.91 | -0.02 |
| `fhnn_tan` | `lr` | 0.510 [0.39, 0.63] | 0.550 [0.41, 0.68] | 0.45 | 0.57 | 0.224 | 0.965 | 0.995 | 2.90 | 0.03 |
| `subnet_alpha` | `lr` | 0.505 [0.39, 0.62] | 0.560 [0.42, 0.69] | 0.41 | 0.60 | 0.254 | 0.975 | 1.000 | 2.93 | 0.02 |

### Family `new`
| Features | Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (family) | maxT p (all) | MAE | R² |
|---|---|---|---|---|---|---|---|---|---|---|
| `graph_alpha` | `et` | 0.679 [0.57, 0.78] | 0.689 [0.56, 0.81] | 0.62 | 0.74 | 0.010 | 0.050 | 0.080 | 2.81 | 0.08 |
| `fhnn_rad` | `et` | 0.633 [0.52, 0.74] | 0.672 [0.54, 0.80] | 0.55 | 0.71 | 0.025 | 0.219 | 0.398 | 2.86 | 0.02 |
| `subnet_alpha` | `hgb` | 0.597 [0.48, 0.71] | 0.649 [0.52, 0.78] | 0.55 | 0.64 | 0.100 | 0.557 | 0.726 | 2.71 | 0.03 |
| `subnet_alpha` | `knn` | 0.592 [0.47, 0.71] | 0.636 [0.50, 0.77] | 0.52 | 0.67 | 0.100 | 0.577 | 0.736 | 2.87 | 0.05 |
| `graph_alpha` | `hgb` | 0.591 [0.48, 0.70] | 0.569 [0.43, 0.71] | 0.59 | 0.60 | 0.104 | 0.587 | 0.741 | 3.10 | -0.12 |
| `graph_alpha` | `gp` | 0.588 [0.48, 0.69] | 0.592 [0.45, 0.73] | 0.72 | 0.45 | 0.015 | 0.592 | 0.756 | 3.00 | -0.00 |
| `subnet_alpha` | `et` | 0.579 [0.46, 0.69] | 0.659 [0.53, 0.78] | 0.59 | 0.57 | 0.154 | 0.672 | 0.816 | 2.78 | 0.04 |
| `graph_alpha` | `pls` | 0.572 [0.46, 0.69] | 0.593 [0.45, 0.74] | 0.62 | 0.52 | 0.144 | 0.721 | 0.856 | 3.03 | 0.03 |
| `edges_theta` | `pls` | 0.568 [0.45, 0.68] | 0.601 [0.47, 0.73] | 0.52 | 0.62 | 0.259 | 0.746 | 0.871 | 3.00 | -0.03 |
| `graph_alpha` | `knn` | 0.568 [0.45, 0.68] | 0.655 [0.53, 0.78] | 0.52 | 0.62 | 0.159 | 0.746 | 0.871 | 2.90 | 0.11 |
| `edges_alpha` | `pls` | 0.556 [0.44, 0.67] | 0.591 [0.45, 0.72] | 0.52 | 0.60 | 0.274 | 0.836 | 0.915 | 3.06 | -0.05 |
| `fhnn_tan` | `pls` | 0.540 [0.42, 0.66] | 0.575 [0.44, 0.70] | 0.41 | 0.67 | 0.328 | 0.896 | 0.965 | 3.06 | -0.07 |
| `edges_alpha` | `l1` | 0.522 [0.41, 0.64] | 0.527 [0.39, 0.67] | 0.45 | 0.60 | 0.318 | 0.950 | 0.990 | 2.96 | 0.00 |
| `graph_alpha` | `l1` | 0.511 [0.40, 0.62] | 0.509 [0.37, 0.65] | 0.69 | 0.33 | 0.109 | 0.975 | 0.995 | 2.99 | 0.00 |
| `subnet_alpha` | `gp` | 0.472 [0.36, 0.58] | 0.524 [0.39, 0.66] | 0.59 | 0.36 | 0.284 | 0.995 | 1.000 | 2.97 | -0.07 |
| `subnet_theta` | `gp` | 0.449 [0.33, 0.56] | 0.456 [0.32, 0.60] | 0.52 | 0.38 | 0.428 | 1.000 | 1.000 | 3.00 | -0.02 |

### Family `extra`
| Features | Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (family) | maxT p (all) | MAE | R² |
|---|---|---|---|---|---|---|---|---|---|---|
| `fhnn_tan` | `enet` | 0.625 [0.51, 0.73] | 0.634 [0.50, 0.76] | 0.66 | 0.60 | 0.020 | 0.249 | 0.483 | 2.93 | -0.01 |
| `graph_alpha` | `kridge` | 0.621 [0.51, 0.73] | 0.659 [0.52, 0.79] | 0.55 | 0.69 | 0.025 | 0.259 | 0.512 | 2.88 | 0.05 |
| `graph_alpha` | `mlp` | 0.603 [0.49, 0.72] | 0.615 [0.48, 0.75] | 0.59 | 0.62 | 0.075 | 0.398 | 0.701 | 3.43 | -0.28 |
| `fhnn_rad` | `kridge` | 0.593 [0.48, 0.71] | 0.570 [0.43, 0.70] | 0.45 | 0.74 | 0.050 | 0.463 | 0.736 | 2.92 | 0.01 |
| `graph_alpha` | `bayes` | 0.589 [0.47, 0.70] | 0.581 [0.44, 0.72] | 0.66 | 0.52 | 0.035 | 0.507 | 0.751 | 3.03 | 0.01 |
| `graph_alpha` | `enet` | 0.589 [0.47, 0.70] | 0.571 [0.43, 0.71] | 0.66 | 0.52 | 0.045 | 0.507 | 0.751 | 3.01 | 0.01 |
| `subnet_alpha` | `enet` | 0.579 [0.46, 0.70] | 0.599 [0.46, 0.74] | 0.59 | 0.57 | 0.090 | 0.607 | 0.816 | 2.90 | 0.04 |
| `graph_alpha` | `huber` | 0.559 [0.45, 0.67] | 0.572 [0.43, 0.71] | 0.38 | 0.74 | 0.254 | 0.701 | 0.905 | 3.27 | -0.29 |
| `subnet_alpha` | `kridge` | 0.550 [0.43, 0.67] | 0.637 [0.50, 0.76] | 0.55 | 0.55 | 0.179 | 0.776 | 0.950 | 2.87 | 0.05 |
| `subnet_alpha` | `huber` | 0.541 [0.43, 0.66] | 0.548 [0.41, 0.69] | 0.34 | 0.74 | 0.318 | 0.816 | 0.955 | 3.15 | -0.20 |
| `edges_alpha` | `enet` | 0.522 [0.40, 0.64] | 0.560 [0.42, 0.69] | 0.45 | 0.60 | 0.378 | 0.876 | 0.990 | 2.98 | 0.01 |
| `subnet_alpha` | `mlp` | 0.505 [0.39, 0.62] | 0.530 [0.39, 0.67] | 0.41 | 0.60 | 0.527 | 0.945 | 1.000 | 3.20 | -0.14 |
| `subnet_alpha` | `quant` | 0.500 [0.50, 0.50] | 0.502 [0.37, 0.63] | 0.00 | 1.00 | 0.682 | 0.990 | 1.000 | 2.93 | -0.07 |
| `edges_alpha` | `bayes` | 0.498 [0.38, 0.62] | 0.516 [0.38, 0.66] | 0.45 | 0.55 | 0.542 | 0.990 | 1.000 | 3.92 | -0.63 |
| `graph_alpha` | `quant` | 0.452 [0.40, 0.49] | 0.431 [0.30, 0.57] | 0.00 | 0.90 | 0.960 | 1.000 | 1.000 | 3.02 | -0.10 |
| `subnet_alpha` | `bayes` | 0.437 [0.32, 0.55] | 0.490 [0.35, 0.63] | 0.52 | 0.36 | 0.587 | 1.000 | 1.000 | 2.98 | -0.01 |
| `fhnn_tan` | `bayes` | 0.436 [0.33, 0.55] | 0.462 [0.34, 0.60] | 0.28 | 0.60 | 0.687 | 1.000 | 1.000 | 3.45 | -0.33 |

- **The best model is `graph_alpha|et`**: BA 0.679, AUC 0.689, MAE 2.81, per-model p 0.010, **maxT p (all) 0.080**. This is the lowest maxT p of all three tasks, but it does not reach 0.05.
- **The lowest MAE is `subnet_alpha|hgb`** (2.71, R² 0.03, BA 0.597). R² is between −0.63 and 0.11 over the 59 models. No model explains more than about 11% of the variance of the 1-month score, and most are at or below the mean. Any signal is in the ranking (AUC up to about 0.69), not in the score.
- **The best model changes between `current` and `current_reg`**, with the same subjects and the same class labels. `graph_alpha|hgb` gives BA 0.702 in `current` but 0.591 here. `graph_alpha|et` gives 0.605 in `current` but 0.679 here. The four nonlinear models on `graph_alpha` give AUC 0.57–0.69 here (0.67–0.71 in `current`). This instability is what a weak signal or no signal gives.
- 11 of the 59 models have a per-model p below 0.05 (about 3 are expected if there is no signal). But the models share features and labels, so these counts are not independent. Use maxT p.
- **Comparison with FHNN.** The FHNN features here give MAE 2.86–3.45 and BA 0.44–0.63 (best `fhnn_rad|et`: BA 0.633, AUC 0.672, MAE 2.86). The PLV summary features give the lowest MAE values (2.71–2.80), but the difference is about 0.15 MoCA points.

## 3. Task `moca6m` (6-month score, 52 subjects, 16 impaired)
Families `base` (30), `new` (16) and `extra` (17). `resid` takes the 1-month MoCA as an input. All other models are brain-only.

### Model types
| Model type | Family | Best features (by MAE) | MAE | R² | BA | AUC | Perm. p | maxT p (all) |
|---|---|---|---|---|---|---|---|---|
| `resid` | base | `subnet_ab` | 2.13 | 0.39 | 0.792 | 0.845 | 0.005 | 0.010 |
| `gp` | new | `subnet_alpha` | 2.62 | 0.01 | 0.573 | 0.627 | 0.025 | 0.945 |
| `et` | new | `subnet_alpha` | 2.64 | 0.03 | 0.559 | 0.639 | 0.289 | 0.970 |
| `rf` | base | `subnet_alpha` | 2.68 | 0.04 | 0.608 | 0.639 | 0.149 | 0.771 |
| `hgb` | new | `subnet_alpha` | 2.71 | -0.00 | 0.635 | 0.674 | 0.080 | 0.582 |
| `quant` | extra | `subnet_alpha` | 2.71 | -0.15 | 0.500 | 0.449 | 0.826 | 1.000 |
| `knn` | new | `subnet_alpha` | 2.72 | 0.02 | 0.615 | 0.633 | 0.045 | 0.726 |
| `kridge` | extra | `subnet_alpha` | 2.73 | 0.00 | 0.590 | 0.582 | 0.040 | 0.861 |
| `svm` | base | `subnet_alpha` | 2.74 | -0.01 | 0.566 | 0.559 | 0.045 | 0.965 |
| `pls` | new | `fhnn_tan` | 2.78 | -0.14 | 0.635 | 0.623 | 0.065 | 0.582 |
| `tan_lr` | base | `tangent_alpha` | 2.81 | 0.01 | 0.524 | 0.585 | 0.403 | 0.995 |
| `mlp` | extra | `subnet_alpha` | 2.83 | -0.06 | 0.517 | 0.611 | 0.498 | 0.995 |
| `lr` | base | `fhnn_tan` | 2.88 | -0.04 | 0.503 | 0.507 | 0.398 | 0.995 |
| `huber` | extra | `subnet_alpha` | 2.90 | -0.12 | 0.514 | 0.540 | 0.473 | 0.995 |
| `bayes` | extra | `edges_alpha` | 2.91 | -0.10 | 0.622 | 0.684 | 0.154 | 0.706 |
| `ens` | base | `ens` | 2.98 | -0.05 | 0.507 | 0.460 | 0.428 | 0.995 |
| `cpm` | base | `edges_theta` | 2.99 | -0.13 | 0.608 | 0.540 | 0.144 | 0.771 |
| `l1` | new | `edges_alpha` | 3.04 | -0.11 | 0.514 | 0.531 | 0.458 | 0.995 |
| `enet` | extra | `edges_alpha` | 3.09 | -0.14 | 0.528 | 0.526 | 0.468 | 0.990 |
| `pca_lr` | base | `edges_alpha` | 3.10 | -0.16 | 0.514 | 0.542 | 0.522 | 0.995 |

### Family `base`
| Features | Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (family) | maxT p (all) | MAE | R² |
|---|---|---|---|---|---|---|---|---|---|---|
| *Ref: linear regression on the 1-month MoCA* | linreg | 0.806 [0.68, 0.91] | 0.843 [0.70, 0.95] | 0.75 | 0.86 | — | — | — | 2.12 | 0.39 |
| `subnet_ab` | `resid` | 0.792 [0.66, 0.90] | 0.845 [0.71, 0.95] | 0.75 | 0.83 | 0.005 | 0.005 | 0.010 | 2.13 | 0.39 |
| `fhnn_tan` | `resid` | 0.792 [0.66, 0.90] | 0.852 [0.72, 0.95] | 0.75 | 0.83 | 0.005 | 0.005 | 0.010 | 2.16 | 0.38 |
| `subnet_alpha` | `resid` | 0.792 [0.66, 0.90] | 0.844 [0.70, 0.95] | 0.75 | 0.83 | 0.005 | 0.005 | 0.010 | 2.15 | 0.38 |
| `strength_alpha` | `resid` | 0.760 [0.62, 0.88] | 0.826 [0.69, 0.93] | 0.69 | 0.83 | 0.005 | 0.015 | 0.025 | 2.30 | 0.33 |
| `edges_theta` | `cpm` | 0.608 [0.48, 0.74] | 0.540 [0.36, 0.71] | 0.44 | 0.78 | 0.144 | 0.597 | 0.771 | 2.99 | -0.13 |
| `subnet_alpha` | `rf` | 0.608 [0.47, 0.76] | 0.639 [0.47, 0.80] | 0.44 | 0.78 | 0.149 | 0.597 | 0.771 | 2.68 | 0.04 |
| `subnet_alpha` | `svm` | 0.566 [0.47, 0.67] | 0.559 [0.39, 0.72] | 0.19 | 0.94 | 0.045 | 0.851 | 0.965 | 2.74 | -0.01 |
| `graph_theta` | `lr` | 0.556 [0.44, 0.68] | 0.595 [0.42, 0.75] | 0.25 | 0.86 | 0.169 | 0.905 | 0.975 | 2.90 | 0.01 |
| `fhnn_rad` | `rf` | 0.549 [0.41, 0.69] | 0.613 [0.45, 0.77] | 0.38 | 0.72 | 0.284 | 0.935 | 0.975 | 2.90 | -0.02 |
| `graph_alpha` | `lr` | 0.542 [0.43, 0.66] | 0.653 [0.50, 0.80] | 0.25 | 0.83 | 0.194 | 0.940 | 0.980 | 3.33 | -0.34 |
| `strength_alpha` | `rf` | 0.535 [0.40, 0.68] | 0.531 [0.37, 0.69] | 0.38 | 0.69 | 0.393 | 0.975 | 0.985 | 3.09 | -0.17 |
| `edges_ab` | `lr` | 0.528 [0.41, 0.65] | 0.542 [0.37, 0.71] | 0.25 | 0.81 | 0.423 | 0.985 | 0.990 | 2.98 | -0.08 |
| `edges_alpha` | `lr` | 0.524 [0.42, 0.64] | 0.576 [0.41, 0.73] | 0.19 | 0.86 | 0.403 | 0.990 | 0.995 | 3.05 | -0.15 |
| `tangent_alpha` | `tan_lr` | 0.524 [0.42, 0.63] | 0.585 [0.43, 0.74] | 0.19 | 0.86 | 0.403 | 0.990 | 0.995 | 2.81 | 0.01 |
| `graph_alpha` | `rf` | 0.517 [0.39, 0.66] | 0.542 [0.36, 0.71] | 0.31 | 0.72 | 0.493 | 0.995 | 0.995 | 3.09 | -0.09 |
| `edges_alpha` | `pca_lr` | 0.514 [0.39, 0.64] | 0.542 [0.38, 0.71] | 0.25 | 0.78 | 0.522 | 0.995 | 0.995 | 3.10 | -0.16 |
| `edges_theta` | `lr` | 0.510 [0.40, 0.63] | 0.503 [0.32, 0.67] | 0.19 | 0.83 | 0.502 | 0.995 | 0.995 | 3.00 | -0.04 |
| `subnet_theta` | `rf` | 0.507 [0.37, 0.65] | 0.431 [0.25, 0.62] | 0.38 | 0.64 | 0.557 | 0.995 | 0.995 | 3.23 | -0.20 |
| `ens` | `ens` | 0.507 [0.42, 0.61] | 0.460 [0.29, 0.63] | 0.12 | 0.89 | 0.428 | 0.995 | 0.995 | 2.98 | -0.05 |
| `fhnn_tan` | `lr` | 0.503 [0.44, 0.58] | 0.507 [0.33, 0.68] | 0.06 | 0.94 | 0.398 | 0.995 | 0.995 | 2.88 | -0.04 |
| `edges_alpha` | `cpm` | 0.503 [0.37, 0.65] | 0.580 [0.41, 0.74] | 0.31 | 0.69 | 0.592 | 0.995 | 0.995 | 3.10 | -0.22 |
| `strength_alpha` | `svm` | 0.493 [0.40, 0.60] | 0.575 [0.40, 0.74] | 0.12 | 0.86 | 0.582 | 1.000 | 1.000 | 2.79 | -0.00 |
| `strength_alpha` | `lr` | 0.490 [0.42, 0.57] | 0.488 [0.31, 0.67] | 0.06 | 0.92 | 0.652 | 1.000 | 1.000 | 3.53 | -0.47 |
| `fhnn_rad+subnet_alpha` | `lr` | 0.476 [0.40, 0.55] | 0.486 [0.32, 0.65] | 0.06 | 0.89 | 0.721 | 1.000 | 1.000 | 3.07 | -0.12 |
| `strength_theta` | `lr` | 0.476 [0.40, 0.56] | 0.392 [0.23, 0.56] | 0.06 | 0.89 | 0.706 | 1.000 | 1.000 | 3.07 | -0.07 |
| `subnet_theta` | `lr` | 0.476 [0.40, 0.56] | 0.391 [0.23, 0.56] | 0.06 | 0.89 | 0.701 | 1.000 | 1.000 | 3.11 | -0.10 |
| `subnet_ab` | `lr` | 0.472 [0.43, 0.50] | 0.429 [0.26, 0.61] | 0.00 | 0.94 | 0.726 | 1.000 | 1.000 | 3.17 | -0.15 |
| `tangent_theta` | `tan_lr` | 0.465 [0.36, 0.57] | 0.464 [0.30, 0.63] | 0.12 | 0.81 | 0.786 | 1.000 | 1.000 | 3.01 | -0.04 |
| `subnet_alpha` | `lr` | 0.458 [0.40, 0.50] | 0.429 [0.25, 0.61] | 0.00 | 0.92 | 0.826 | 1.000 | 1.000 | 3.19 | -0.16 |
| `strength_ab` | `lr` | 0.444 [0.39, 0.49] | 0.427 [0.26, 0.60] | 0.00 | 0.89 | 0.866 | 1.000 | 1.000 | 3.31 | -0.26 |

### Family `new`
| Features | Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (family) | maxT p (all) | MAE | R² |
|---|---|---|---|---|---|---|---|---|---|---|
| `fhnn_rad` | `et` | 0.649 [0.52, 0.78] | 0.637 [0.45, 0.81] | 0.44 | 0.86 | 0.050 | 0.284 | 0.473 | 2.74 | 0.05 |
| `fhnn_tan` | `pls` | 0.635 [0.51, 0.77] | 0.623 [0.45, 0.79] | 0.44 | 0.83 | 0.065 | 0.388 | 0.582 | 2.78 | -0.14 |
| `subnet_alpha` | `hgb` | 0.635 [0.50, 0.77] | 0.674 [0.51, 0.83] | 0.44 | 0.83 | 0.080 | 0.388 | 0.582 | 2.71 | -0.00 |
| `graph_alpha` | `hgb` | 0.622 [0.49, 0.76] | 0.637 [0.47, 0.80] | 0.44 | 0.81 | 0.129 | 0.498 | 0.706 | 2.99 | -0.16 |
| `subnet_alpha` | `knn` | 0.615 [0.49, 0.75] | 0.633 [0.46, 0.79] | 0.31 | 0.92 | 0.045 | 0.517 | 0.726 | 2.72 | 0.02 |
| `graph_alpha` | `knn` | 0.590 [0.45, 0.73] | 0.605 [0.43, 0.77] | 0.38 | 0.81 | 0.100 | 0.697 | 0.861 | 2.87 | -0.04 |
| `graph_alpha` | `et` | 0.587 [0.47, 0.71] | 0.608 [0.44, 0.77] | 0.31 | 0.86 | 0.154 | 0.701 | 0.871 | 2.85 | -0.06 |
| `subnet_alpha` | `gp` | 0.573 [0.45, 0.70] | 0.627 [0.45, 0.79] | 0.31 | 0.83 | 0.025 | 0.801 | 0.945 | 2.62 | 0.01 |
| `subnet_alpha` | `et` | 0.559 [0.43, 0.69] | 0.639 [0.47, 0.79] | 0.31 | 0.81 | 0.289 | 0.871 | 0.970 | 2.64 | 0.03 |
| `edges_theta` | `pls` | 0.549 [0.41, 0.69] | 0.524 [0.35, 0.69] | 0.38 | 0.72 | 0.388 | 0.910 | 0.975 | 3.04 | -0.10 |
| `graph_alpha` | `pls` | 0.545 [0.42, 0.68] | 0.615 [0.45, 0.76] | 0.31 | 0.78 | 0.303 | 0.930 | 0.980 | 3.30 | -0.30 |
| `edges_alpha` | `l1` | 0.514 [0.39, 0.65] | 0.531 [0.36, 0.69] | 0.25 | 0.78 | 0.458 | 0.975 | 0.995 | 3.04 | -0.11 |
| `graph_alpha` | `gp` | 0.493 [0.40, 0.60] | 0.451 [0.28, 0.61] | 0.12 | 0.86 | 0.498 | 1.000 | 1.000 | 3.18 | -0.22 |
| `subnet_theta` | `gp` | 0.486 [0.46, 0.50] | 0.380 [0.22, 0.55] | 0.00 | 0.97 | 0.667 | 1.000 | 1.000 | 3.09 | -0.13 |
| `edges_alpha` | `pls` | 0.483 [0.36, 0.60] | 0.562 [0.39, 0.73] | 0.19 | 0.78 | 0.736 | 1.000 | 1.000 | 3.09 | -0.23 |
| `graph_alpha` | `l1` | 0.448 [0.36, 0.54] | 0.594 [0.44, 0.75] | 0.06 | 0.83 | 0.831 | 1.000 | 1.000 | 3.39 | -0.35 |

### Family `extra`
| Features | Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (family) | maxT p (all) | MAE | R² |
|---|---|---|---|---|---|---|---|---|---|---|
| `fhnn_tan` | `bayes` | 0.674 [0.53, 0.81] | 0.719 [0.56, 0.86] | 0.62 | 0.72 | 0.025 | 0.164 | 0.289 | 3.91 | -0.68 |
| `graph_alpha` | `huber` | 0.653 [0.51, 0.79] | 0.714 [0.57, 0.85] | 0.50 | 0.81 | 0.060 | 0.274 | 0.453 | 3.55 | -0.46 |
| `graph_alpha` | `mlp` | 0.632 [0.51, 0.76] | 0.715 [0.57, 0.85] | 0.38 | 0.89 | 0.095 | 0.398 | 0.597 | 2.90 | -0.22 |
| `edges_alpha` | `bayes` | 0.622 [0.49, 0.76] | 0.684 [0.53, 0.82] | 0.44 | 0.81 | 0.154 | 0.478 | 0.706 | 2.91 | -0.10 |
| `fhnn_tan` | `enet` | 0.604 [0.47, 0.74] | 0.637 [0.47, 0.81] | 0.38 | 0.83 | 0.109 | 0.567 | 0.791 | 3.24 | -0.71 |
| `subnet_alpha` | `kridge` | 0.590 [0.45, 0.73] | 0.582 [0.40, 0.75] | 0.38 | 0.81 | 0.040 | 0.672 | 0.861 | 2.73 | 0.00 |
| `graph_alpha` | `kridge` | 0.583 [0.48, 0.70] | 0.644 [0.49, 0.79] | 0.25 | 0.92 | 0.060 | 0.711 | 0.886 | 2.73 | 0.01 |
| `edges_alpha` | `enet` | 0.528 [0.41, 0.65] | 0.526 [0.35, 0.69] | 0.25 | 0.81 | 0.468 | 0.915 | 0.990 | 3.09 | -0.14 |
| `subnet_alpha` | `mlp` | 0.517 [0.38, 0.66] | 0.611 [0.44, 0.76] | 0.31 | 0.72 | 0.498 | 0.945 | 0.995 | 2.83 | -0.06 |
| `subnet_alpha` | `huber` | 0.514 [0.38, 0.64] | 0.540 [0.36, 0.70] | 0.25 | 0.78 | 0.473 | 0.945 | 0.995 | 2.90 | -0.12 |
| `graph_alpha` | `enet` | 0.510 [0.40, 0.62] | 0.700 [0.56, 0.84] | 0.19 | 0.83 | 0.318 | 0.950 | 0.995 | 3.24 | -0.31 |
| `fhnn_rad` | `kridge` | 0.503 [0.44, 0.58] | 0.536 [0.35, 0.70] | 0.06 | 0.94 | 0.383 | 0.960 | 0.995 | 2.88 | -0.04 |
| `subnet_alpha` | `quant` | 0.500 [0.50, 0.50] | 0.449 [0.29, 0.62] | 0.00 | 1.00 | 0.826 | 0.990 | 1.000 | 2.71 | -0.15 |
| `subnet_alpha` | `enet` | 0.476 [0.40, 0.56] | 0.406 [0.24, 0.58] | 0.06 | 0.89 | 0.672 | 1.000 | 1.000 | 3.25 | -0.20 |
| `graph_alpha` | `quant` | 0.458 [0.40, 0.50] | 0.594 [0.47, 0.72] | 0.00 | 0.92 | 0.980 | 1.000 | 1.000 | 3.40 | -0.61 |
| `subnet_alpha` | `bayes` | 0.458 [0.40, 0.50] | 0.420 [0.25, 0.60] | 0.00 | 0.92 | 0.846 | 1.000 | 1.000 | 3.18 | -0.16 |
| `graph_alpha` | `bayes` | 0.451 [0.35, 0.57] | 0.613 [0.45, 0.76] | 0.12 | 0.78 | 0.891 | 1.000 | 1.000 | 3.28 | -0.29 |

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
