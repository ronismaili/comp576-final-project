---
title: "Results: Aim 2 MoCA Classification, Alpha Band"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, aim2, classification, moca, alpha]
updated: 2026-11-27
---

# Results: Aim 2 MoCA Classification, Alpha Band

Aim 2 results of the primary band (alpha encoders, frozen setting `cfg36`). The page has the same sections and tables as [[results-aim2-theta]]: embeddings, the pre-specified models with permutation tests, the metrics with 95% CIs, the exhaustive tuning (optimistic) and the nested tuning (unbiased). The tasks, models and cross-validation are defined on [[impl-aim2]] and [[impl-aim2-tune]]. All numbers are aggregate. Part of [[results-overview]].

## How to read this page
- **Tasks.** `current`: the 1-month MoCA class (impaired = MoCA ≤ 25). `moca6m`: regress the 6-month MoCA score, then call a prediction below 25.5 impaired. The input is always the visit-1 brain graph.
- **Estimates.** *Pre-specified* = `aim2_classify.py`: small fixed grids, inner 3-fold CV, 1000 within-site permutations, Holm over the 4 models of a task. This is the primary result. *Nested* = `aim2_tune.py --nested`: the full grid, with the setting chosen inside each outer training fold. This is unbiased. *Grid best* = the best setting of the full grid on the pooled out-of-fold predictions. This is optimistic (selection bias). Do not report it as a performance estimate.
- **Metrics.** Impaired is the positive class. BA = balanced accuracy (chance 0.50). AUC = ROC-AUC of the continuous score (classifier decision value or forest probability, or minus the predicted 6-month score). PPV = precision of "impaired". NPV = precision of "normal". CIs: 2000 class-stratified subject bootstraps.

## 1. Embeddings (`aim2_embed.py`)
| Item | Value |
|---|---|
| Subjects / regions | 71 / 90 |
| Encoders (one per outer fold) | 5, all status `ok` |
| Max Lorentz constraint error | 3.1e-05 |
| Mean radius per encoder | 1.83–1.97 |
| Radius range over regions | 0.034–3.27 |
| Mean radius, encoder-training vs held-out subjects (folds 1–5) | 1.97 vs 1.97 / 1.86 vs 1.87 / 1.96 vs 1.94 / 1.83 vs 1.84 / 1.91 vs 1.91 |
| Median product distance D per encoder | 38.9–43.4 |
| Correlation of region radius profiles between encoders | 0.791–0.997 (mean 0.860) |

- The constraint error is negligible. Held-out subjects have the same mean radius as the encoder-training subjects, so the encoders do not shift the test subjects.
- The 5 encoders agree less on the region radius profile (mean correlation 0.86) than the theta encoders (0.96).

## 2. Pre-specified models (`aim2_classify.py`)
### Task `current` (71 subjects, 29 impaired)
| Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Acc | F1 (imp.) | Macro-F1 | BA JHU / UTH | Perm. p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3 (primary) | 0.560 [0.455, 0.663] | 0.494 [0.351, 0.645] | 0.310 | 0.810 | 0.529 | 0.630 | 0.606 | 0.391 | 0.550 | 0.55 / 0.56 | 0.197 | 0.787 |
| M1 | 0.486 [0.404, 0.572] | 0.587 [0.450, 0.714] | 0.138 | 0.833 | 0.364 | 0.583 | 0.549 | 0.200 | 0.443 | 0.47 / 0.46 | 0.551 | 1.000 |
| M4 | 0.441 [0.330, 0.559] | 0.431 [0.296, 0.571] | 0.310 | 0.571 | 0.333 | 0.545 | 0.465 | 0.321 | 0.440 | 0.42 / 0.43 | 0.850 | 1.000 |
| M2 | 0.466 [0.350, 0.588] | 0.511 [0.363, 0.658] | 0.552 | 0.381 | 0.381 | 0.552 | 0.451 | 0.451 | 0.451 | 0.42 / 0.49 | 0.655 | 1.000 |

- No model beats chance (every Holm p ≥ 0.79). M3 and M1 call most subjects normal. M2 does the opposite.
- The AUCs agree (0.43–0.59, every CI contains 0.50). M3 has BA 0.56 but AUC 0.49, so its BA does not come from a useful ranking of the subjects.

### Task `moca6m` (52 subjects, 16 impaired)
| Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Acc | F1 (imp.) | Macro-F1 | BA JHU / UTH | Perm. p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3 (primary) | 0.458 [0.403, 0.500] | 0.566 [0.394, 0.727] | 0.000 | 0.917 | 0.000 | 0.673 | 0.635 | 0.000 | 0.388 | 0.42 / 0.50 | 0.961 | 0.961 |
| M1 | 0.653 [0.514, 0.788] | 0.689 [0.526, 0.837] | 0.500 | 0.806 | 0.533 | 0.784 | 0.712 | 0.516 | 0.655 | 0.64 / 0.59 | 0.035 | 0.105 |
| M4 | 0.681 [0.545, 0.819] | 0.691 [0.519, 0.849] | 0.500 | 0.861 | 0.615 | 0.795 | 0.750 | 0.552 | 0.689 | 0.69 / 0.59 | 0.012 | 0.048 |
| M2 | 0.517 [0.458, 0.594] | 0.505 [0.326, 0.682] | 0.062 | 0.972 | 0.500 | 0.700 | 0.692 | 0.111 | 0.463 | 0.52 / 0.50 | 0.145 | 0.290 |
| *Ref: carry forward the 1-month class* | 0.764 [0.639, 0.882] | 0.855 [0.714, 0.961] | 0.750 | 0.778 | 0.600 | 0.875 | 0.769 | 0.667 | 0.745 | 0.72 / 0.81 | — | — |
| *Ref: linear regression on the 1-month MoCA* | 0.806 [0.681, 0.913] | 0.843 [0.705, 0.951] | 0.750 | 0.861 | 0.706 | 0.886 | 0.827 | 0.727 | 0.800 | 0.78 / 0.84 | — | — |

- M4 passes Holm, but only just (Holm p 0.048). M1 is nominally significant (p 0.035) but does not pass Holm. This is weak evidence.
- AUC: M4 0.69 [0.52, 0.85] and M1 0.69 [0.53, 0.84]. Their lower CI limits are just above 0.50. The 1-month MoCA references have AUC 0.84–0.86.
- M4 has PPV 0.62 and NPV 0.80. The linear-regression reference has PPV 0.71 and NPV 0.89.
- The 1-month MoCA references are better than every brain model.
- **Caution:** the same visit-1 graph does not predict the 1-month class but weakly predicts the 6-month class. Chance is plausible. Holm covers the 4 models of one task. Across the 8 tests of both tasks, M4 (p 0.012) would not survive.

**Score regression, task `moca6m`**

The true 6-month scores have SD 4.13.

| Model | MAE | R² | Spearman | Perm. p (MAE) | SD of predictions | Prediction range |
|---|---|---|---|---|---|---|
| M3 (primary) | 2.68 | 0.01 | 0.22 | 0.154 | 0.76 | 25.1 to 28.9 |
| M1 | 2.90 | -0.07 | 0.34 | 0.148 | 1.83 | 19.3 to 28.1 |
| M4 | 2.82 | -0.06 | 0.29 | 0.057 | 2.35 | 21.0 to 37.7 |
| M2 | 2.70 | -0.04 | 0.20 | 0.162 | 0.74 | 23.9 to 28.2 |
| *Ref: linear regression on the 1-month MoCA* | 2.12 | 0.39 | 0.59 | — | 2.66 | 17.9 to 29.6 |

- R² is about 0 or negative for every model: the regressions do not predict the score better than the mean. Only the ranking carries information.
- M3 and M2 shrink their predictions to the mean (SD about 0.75, against 4.13 for the true scores). Almost every prediction is above 25.5, so they call nearly everyone normal.
- M4 predicts impossible scores (maximum 37.7 on a 0–30 scale).

## 3. Metrics with 95% CIs (`aim2_threshold_metrics.py`)
### Task `current`
| Estimate | Model | BA | AUC | Sensitivity | Specificity | PPV | NPV | F1 (imp.) |
|---|---|---|---|---|---|---|---|---|
| pre-specified | M3 (primary) | 0.560 [0.455, 0.663] | 0.494 [0.351, 0.645] | 0.310 [0.138, 0.483] | 0.810 [0.690, 0.929] | 0.529 [0.308, 0.750] | 0.630 [0.564, 0.698] | 0.391 [0.200, 0.558] |
| pre-specified | M1 | 0.486 [0.404, 0.572] | 0.587 [0.450, 0.714] | 0.138 [0.034, 0.276] | 0.833 [0.714, 0.929] | 0.364 [0.091, 0.636] | 0.583 [0.534, 0.633] | 0.200 [0.050, 0.372] |
| pre-specified | M4 | 0.441 [0.330, 0.559] | 0.431 [0.296, 0.571] | 0.310 [0.138, 0.483] | 0.571 [0.405, 0.738] | 0.333 [0.182, 0.483] | 0.545 [0.452, 0.639] | 0.321 [0.157, 0.476] |
| pre-specified | M2 | 0.466 [0.350, 0.588] | 0.511 [0.363, 0.658] | 0.552 [0.379, 0.724] | 0.381 [0.238, 0.548] | 0.381 [0.278, 0.479] | 0.552 [0.407, 0.700] | 0.451 [0.319, 0.571] |
| nested | M4 | 0.475 [0.359, 0.597] | 0.541 [0.396, 0.681] | 0.379 [0.207, 0.552] | 0.571 [0.429, 0.738] | 0.379 [0.238, 0.524] | 0.571 [0.474, 0.674] | 0.379 [0.222, 0.531] |
| nested | M2 | 0.447 [0.336, 0.564] | 0.410 [0.277, 0.547] | 0.276 [0.103, 0.448] | 0.619 [0.452, 0.762] | 0.333 [0.167, 0.500] | 0.553 [0.467, 0.638] | 0.302 [0.136, 0.456] |
| nested | M3 (primary) | 0.506 [0.396, 0.616] | 0.511 [0.377, 0.654] | 0.345 [0.172, 0.517] | 0.667 [0.524, 0.810] | 0.417 [0.250, 0.583] | 0.596 [0.512, 0.681] | 0.377 [0.204, 0.528] |
| nested | M1 | 0.519 [0.414, 0.622] | 0.568 [0.424, 0.697] | 0.276 [0.103, 0.448] | 0.762 [0.619, 0.881] | 0.444 [0.231, 0.667] | 0.604 [0.537, 0.673] | 0.340 [0.160, 0.500] |
| grid best | M4 | 0.650 [0.532, 0.761] | 0.629 [0.495, 0.755] | 0.586 [0.379, 0.759] | 0.714 [0.571, 0.857] | 0.586 [0.448, 0.733] | 0.714 [0.617, 0.814] | 0.586 [0.431, 0.721] |
| grid best | M1 | 0.633 [0.516, 0.748] | 0.618 [0.485, 0.747] | 0.552 [0.379, 0.724] | 0.714 [0.571, 0.857] | 0.571 [0.429, 0.733] | 0.698 [0.604, 0.795] | 0.561 [0.400, 0.702] |
| grid best | M2 | 0.650 [0.534, 0.761] | 0.577 [0.427, 0.721] | 0.586 [0.414, 0.759] | 0.714 [0.571, 0.857] | 0.586 [0.447, 0.750] | 0.714 [0.618, 0.816] | 0.586 [0.436, 0.721] |
| grid best | M3 (primary) | 0.616 [0.500, 0.726] | 0.531 [0.388, 0.672] | 0.517 [0.345, 0.690] | 0.714 [0.571, 0.857] | 0.556 [0.409, 0.714] | 0.682 [0.592, 0.775] | 0.536 [0.377, 0.677] |

### Task `moca6m`
| Estimate | Model | BA | AUC | Sensitivity | Specificity | PPV | NPV | F1 (imp.) |
|---|---|---|---|---|---|---|---|---|
| pre-specified | M3 (primary) | 0.458 [0.403, 0.500] | 0.566 [0.394, 0.727] | 0.000 [0.000, 0.000] | 0.917 [0.806, 1.000] | 0.000 [0.000, 0.000] | 0.673 [0.644, 0.692] | 0.000 [0.000, 0.000] |
| pre-specified | M1 | 0.653 [0.514, 0.788] | 0.689 [0.526, 0.837] | 0.500 [0.250, 0.750] | 0.806 [0.667, 0.917] | 0.533 [0.333, 0.769] | 0.784 [0.700, 0.879] | 0.516 [0.296, 0.706] |
| pre-specified | M4 | 0.681 [0.545, 0.819] | 0.691 [0.519, 0.849] | 0.500 [0.250, 0.750] | 0.861 [0.750, 0.972] | 0.615 [0.389, 0.889] | 0.795 [0.718, 0.889] | 0.552 [0.320, 0.759] |
| pre-specified | M2 | 0.517 [0.458, 0.594] | 0.505 [0.326, 0.682] | 0.062 [0.000, 0.188] | 0.972 [0.917, 1.000] | 0.500 [0.000, 1.000] | 0.700 [0.673, 0.735] | 0.111 [0.000, 0.316] |
| pre-specified | *Ref: linear regression on the 1-month MoCA* | 0.806 [0.681, 0.913] | 0.843 [0.705, 0.951] | 0.750 [0.500, 0.938] | 0.861 [0.749, 0.972] | 0.706 [0.529, 0.917] | 0.886 [0.800, 0.970] | 0.727 [0.552, 0.875] |
| pre-specified | *Ref: carry forward the 1-month class* | 0.764 [0.639, 0.882] | 0.855 [0.714, 0.961] | 0.750 [0.500, 0.938] | 0.778 [0.639, 0.917] | 0.600 [0.455, 0.778] | 0.875 [0.784, 0.968] | 0.667 [0.513, 0.811] |
| nested | M4 | 0.573 [0.427, 0.719] | 0.644 [0.462, 0.809] | 0.562 [0.312, 0.812] | 0.583 [0.417, 0.722] | 0.375 [0.238, 0.519] | 0.750 [0.633, 0.875] | 0.450 [0.278, 0.611] |
| nested | M2 | 0.635 [0.500, 0.774] | 0.672 [0.498, 0.835] | 0.438 [0.188, 0.688] | 0.833 [0.694, 0.944] | 0.538 [0.308, 0.800] | 0.769 [0.692, 0.857] | 0.483 [0.250, 0.690] |
| nested | M3 (primary) | 0.622 [0.483, 0.767] | 0.701 [0.540, 0.856] | 0.438 [0.188, 0.688] | 0.806 [0.667, 0.917] | 0.500 [0.273, 0.750] | 0.763 [0.683, 0.857] | 0.467 [0.231, 0.686] |
| nested | M1 | 0.618 [0.497, 0.750] | 0.684 [0.509, 0.837] | 0.375 [0.125, 0.625] | 0.861 [0.750, 0.972] | 0.545 [0.300, 0.818] | 0.756 [0.690, 0.838] | 0.444 [0.190, 0.667] |
| grid best | M4 | 0.684 [0.549, 0.823] | 0.696 [0.529, 0.851] | 0.562 [0.312, 0.812] | 0.806 [0.667, 0.917] | 0.562 [0.375, 0.778] | 0.806 [0.722, 0.906] | 0.562 [0.357, 0.750] |
| grid best | M1 | 0.694 [0.559, 0.823] | 0.684 [0.519, 0.832] | 0.500 [0.250, 0.750] | 0.889 [0.778, 0.972] | 0.667 [0.429, 0.909] | 0.800 [0.725, 0.889] | 0.571 [0.333, 0.769] |
| grid best | M2 | 0.729 [0.590, 0.865] | 0.688 [0.514, 0.847] | 0.625 [0.375, 0.875] | 0.833 [0.722, 0.944] | 0.625 [0.438, 0.846] | 0.833 [0.744, 0.935] | 0.625 [0.424, 0.800] |
| grid best | M3 (primary) | 0.781 [0.660, 0.899] | 0.830 [0.703, 0.939] | 0.812 [0.625, 1.000] | 0.750 [0.611, 0.889] | 0.591 [0.462, 0.765] | 0.900 [0.806, 1.000] | 0.684 [0.541, 0.824] |

- Only 16 subjects are impaired at 6 months, so the sensitivity CIs are very wide (for example 0.25–0.75 for M4 and M1).
- The CIs of M4 and of the 1-month MoCA reference overlap on every metric.

**`impairment_accuracy`** (user definition, 2026-11-26). A subject counts as correct when the predicted and the true 6-month score are on the same side of 26. The only difference from `accuracy` is the cut on the predicted score: 26 here, 25.5 in `aim2_classify.py`.

| Estimate | Model | impairment_accuracy (cut 26) [95% CI] | accuracy (cut 25.5) | Predictions in [25.5, 26) |
|---|---|---|---|---|
| pre-specified | M3 (primary) | 0.654 [0.577, 0.712] | 0.635 | 1 |
| pre-specified | M1 | 0.692 [0.577, 0.808] | 0.712 | 7 |
| pre-specified | M4 | 0.654 [0.519, 0.769] | 0.750 | 7 |
| pre-specified | M2 | 0.692 [0.615, 0.769] | 0.692 | 2 |
| pre-specified | *Ref: linear regression on the 1-month MoCA* | 0.769 [0.654, 0.865] | 0.827 | 3 |
| pre-specified | *Ref: carry forward the 1-month class* | 0.769 [0.654, 0.865] | 0.769 | 0 |
| nested | M4 | 0.519 [0.385, 0.654] | 0.577 | 3 |
| nested | M2 | 0.692 [0.577, 0.808] | 0.712 | 3 |
| nested | M3 (primary) | 0.635 [0.500, 0.769] | 0.692 | 9 |
| nested | M1 | 0.673 [0.538, 0.788] | 0.712 | 8 |
| grid best | M4 | 0.673 [0.538, 0.788] | 0.731 | 3 |
| grid best | M1 | 0.635 [0.500, 0.769] | 0.769 | 9 |
| grid best | M2 | 0.692 [0.558, 0.808] | 0.769 | 4 |
| grid best | M3 (primary) | 0.769 [0.654, 0.885] | 0.769 | 0 |

- The `nested` and `grid best` rows were added on 2026-11-27. The tune prediction files had no true 6-month score, so these rows were empty before. `aim2_threshold_metrics.py` now takes the score from `labels.csv`. No other value in the table changed.
- **The cut matters for M4 and M1.** Each has 7 predictions between 25.5 and 26. With the cut at 26 these become "impaired", and M4 drops from 0.750 to 0.654.
- The majority rule ("everyone is normal") gives 36/52 = 0.692. With the cut at 26, no pre-specified or nested model is above this value (pre-specified M1 and M2 and nested M2 equal it). Only the optimistic grid-best M3 is above it (0.769), and its predicted scores are not valid MoCA values (section 4, problem 1). Accuracy-type metrics reward the larger class, so balanced accuracy stays the main metric.

## 4. Exhaustive tuning, optimistic (`aim2_tune.py`)
### Task `current`
| Model | Settings | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Grid median BA | Settings at the best |
|---|---|---|---|---|---|---|---|---|---|
| M3 (primary) | 884 | 0.616 [0.500, 0.726] | 0.531 [0.388, 0.672] | 0.52 | 0.71 | 0.56 | 0.68 | 0.500 | 1 |
| M1 | 2880 | 0.633 [0.516, 0.748] | 0.618 [0.485, 0.747] | 0.55 | 0.71 | 0.57 | 0.70 | 0.530 | 2 |
| M4 | 2100 | 0.650 [0.532, 0.761] | 0.629 [0.495, 0.755] | 0.59 | 0.71 | 0.59 | 0.71 | 0.500 | 1 |
| M2 | 3120 | 0.650 [0.534, 0.761] | 0.577 [0.427, 0.721] | 0.59 | 0.71 | 0.59 | 0.71 | 0.500 | 1 |

Best settings: **M4** scaler standard, pca 5, est logreg, penalty elasticnet, C 0.1, l1_ratio 0.5, cw balanced; **M1** forest et, n_estimators 1000, max_features 1, min_samples_leaf 1, max_depth 3, cw balanced, criterion gini; **M2** scaler none, pca 20, C 100, gamma 0.00316, cw balanced; **M3** kernel gauss, lam 0.1, C 31.6, cw none.

### Task `moca6m`
| Model | Settings | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Grid median BA | Settings at the best | MAE | R² | Prediction range |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3 (primary) | 1768 | 0.781 [0.660, 0.899] | 0.830 [0.703, 0.939] | 0.81 | 0.75 | 0.59 | 0.90 | 0.500 | 2 | 17.99 | -30.98 | -34 to 87 |
| M1 | 960 | 0.694 [0.559, 0.823] | 0.684 [0.519, 0.832] | 0.50 | 0.89 | 0.67 | 0.80 | 0.601 | 1 | 2.93 | -0.10 | 19 to 28 |
| M4 | 1050 | 0.684 [0.549, 0.823] | 0.696 [0.529, 0.851] | 0.56 | 0.81 | 0.56 | 0.81 | 0.500 | 2 | 3.16 | -0.28 | 18 to 43 |
| M2 | 6240 | 0.729 [0.590, 0.865] | 0.688 [0.514, 0.847] | 0.62 | 0.83 | 0.62 | 0.83 | 0.500 | 3 | 3.06 | -0.21 | 14 to 30 |

Best settings: **M4** scaler standard, pca 40, est ridge, alpha 31.6; **M1** forest rf, n_estimators 300, max_features 1, min_samples_leaf 1, max_depth 3, criterion friedman_mse; **M2** scaler standard, pca 0, C 100, gamma 0.000316, epsilon 0.3; **M3** kernel gauss, lam 0.0562, C 316, epsilon 0.01.

**Problems with the optimistic values**
1. **M3 in `moca6m` does not predict valid scores.** Its predictions go from −34 to 87 on a 0–30 scale (MAE 18). The large C and small ε let the SVR extrapolate. Its order of subjects carries some information, and the cut at 25.5 falls in a useful place by chance. It is a ranking result, not a score prediction.
2. **Each best value is a narrow peak.** The grid medians are 0.50 (0.60 for M1 in `moca6m`). Only 1–3 settings reach each best value.
3. **The tasks disagree on the best model.** M3 is the worst in `current` and the best in `moca6m`.
4. **The grid-best M3 uses a kernel that is not valid** (code review, 2026-11-27). The Gauss kernel exp(−λ(D/m)²) on the summed hyperbolic distance is not positive semi-definite (smallest eigenvalue about −0.04). libsvm still fits it, but the fit is not a proper SVM. The grid-best M3 uses the Gauss kernel in both tasks, and the nested M3 picks it in 4 of 5 folds in both tasks. The Laplace kernel is valid. Treat the M3 tuning values with this in mind.

## 5. Nested tuning, unbiased (`aim2_tune.py --nested`)
### Task `current`
| Model | Settings | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Optimistic best BA | Inner BA of the choices |
|---|---|---|---|---|---|---|---|---|---|
| M3 (primary) | 884 | 0.506 [0.396, 0.616] | 0.511 [0.377, 0.654] | 0.34 | 0.67 | 0.42 | 0.60 | 0.616 | 0.57–0.64 |
| M1 | 2880 | 0.519 [0.414, 0.622] | 0.568 [0.424, 0.697] | 0.28 | 0.76 | 0.44 | 0.60 | 0.633 | 0.53–0.65 |
| M4 | 2100 | 0.475 [0.359, 0.597] | 0.541 [0.396, 0.681] | 0.38 | 0.57 | 0.38 | 0.57 | 0.650 | 0.59–0.69 |
| M2 | 3120 | 0.447 [0.336, 0.564] | 0.410 [0.277, 0.547] | 0.28 | 0.62 | 0.33 | 0.55 | 0.650 | 0.63–0.69 |

### Task `moca6m`
| Model | Settings | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Optimistic best BA | Inner BA of the choices | MAE | R² | Prediction range |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3 (primary) | 1768 | 0.622 [0.483, 0.767] | 0.701 [0.540, 0.856] | 0.44 | 0.81 | 0.50 | 0.76 | 0.781 | 0.58–0.86 | 4.10 | -1.03 | 13 to 49 |
| M1 | 960 | 0.618 [0.497, 0.750] | 0.684 [0.509, 0.837] | 0.38 | 0.86 | 0.55 | 0.76 | 0.694 | 0.57–0.72 | 2.63 | 0.07 | 22 to 28 |
| M4 | 1050 | 0.573 [0.427, 0.719] | 0.644 [0.462, 0.809] | 0.56 | 0.58 | 0.38 | 0.75 | 0.684 | 0.61–0.73 | 4.49 | -2.08 | 10 to 67 |
| M2 | 6240 | 0.635 [0.500, 0.774] | 0.672 [0.498, 0.835] | 0.44 | 0.83 | 0.54 | 0.77 | 0.729 | 0.61–0.75 | 2.88 | -0.08 | 22 to 31 |

- In every row the nested value is lower than the optimistic best (by 0.11–0.20 in `current` and 0.08–0.16 in `moca6m`).
- In `current` every nested CI contains 0.50. In `moca6m` the lower CI limits are 0.43–0.50. No nested value reaches the 1-month MoCA reference (0.806).
- The chosen setting changes from fold to fold (for example M4 `current`: L1, L2 and elastic net, with C from 0.01 to 1000). No stable best setting exists.
- The inner BA of the chosen settings is mostly above the pooled outer value. This is the same selection bias, at a smaller scale.
- With nested selection, M3 in `moca6m` still predicts invalid scores (MAE 4.1, R² −1.0).
- Nested AUC: `current` 0.41–0.57 (every CI contains 0.50). `moca6m` 0.64–0.70. M3 (0.70 [0.54, 0.86]) and M1 (0.68 [0.51, 0.84]) have lower AUC limits above 0.50.
- Nested M1 in `moca6m` (BA 0.618, AUC 0.68) is the only nested alpha model with R² above 0 (0.07, MAE 2.63, predictions 22–28; the pre-specified M3 has 0.01). It drops least from its optimistic value (0.694). It is still below the 1-month MoCA reference (R² 0.39).

## 6. Meaning
- Task `current` is at chance with every estimate.
- Task `moca6m` has a weak signal (pre-specified M4, Holm p 0.048, AUC 0.69; nested BA 0.57–0.64, AUC 0.64–0.70). It stays well below the 1-month MoCA alone (BA 0.806), and theta does not repeat it ([[results-aim2-theta]]).
- Most of the gain from the exhaustive search is selection bias. Report the pre-specified results (with p values) and the nested values. If the optimistic values appear, label them "best over N settings, optimistic".

- **Subnetwork features only** (2026-11-27, [[results-aim2-subnetworks]]): with Baker's 8 subnetworks, M4 on the 52 subnetwork ROIs gives `moca6m` BA 0.729, AUC 0.76, Holm p 0.016 (all 90 ROIs: 0.681, Holm p 0.048). It is the same model and task, and with all 24 alpha tests it would not pass Bonferroni. `current` stays at chance.

## Related
[[results-overview]] · [[results-aim2-theta]] · [[results-aim1-alpha]] · [[impl-aim2]] · [[impl-aim2-tune]] · [[final-project-simplified-report]] · [[small-sample-evaluation]] · [[results-aim2-subnetworks]]

## Sources
[[fhnn-vci-code]]
