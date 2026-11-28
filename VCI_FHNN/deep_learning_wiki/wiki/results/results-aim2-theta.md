---
title: "Results: Aim 2 MoCA Classification, Theta Band"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, aim2, classification, moca, theta]
updated: 2026-11-27
---

# Results: Aim 2 MoCA Classification, Theta Band

Aim 2 results of the first alternative band (theta encoders, frozen setting `cfg97`). The page has the same sections and tables as [[results-aim2-alpha]]: embeddings, the pre-specified models with permutation tests, the metrics with 95% CIs, the exhaustive tuning (optimistic) and the nested tuning (unbiased). The tasks, models and cross-validation are defined on [[impl-aim2]] and [[impl-aim2-tune]]. The theta commands are on [[impl-theta-band]]. All numbers are aggregate. Part of [[results-overview]].

## How to read this page
- **Tasks.** `current`: the 1-month MoCA class (impaired = MoCA ≤ 25). `moca6m`: regress the 6-month MoCA score, then call a prediction below 25.5 impaired. The input is always the visit-1 brain graph.
- **Estimates.** *Pre-specified* = `aim2_classify.py`: small fixed grids, inner 3-fold CV, 1000 within-site permutations, Holm over the 4 models of a task. This is the primary result. *Nested* = `aim2_tune.py --nested`: the full grid, with the setting chosen inside each outer training fold. This is unbiased. *Grid best* = the best setting of the full grid on the pooled out-of-fold predictions. This is optimistic (selection bias). Do not report it as a performance estimate.
- **Metrics.** Impaired is the positive class. BA = balanced accuracy (chance 0.50). AUC = ROC-AUC of the continuous score (classifier decision value or forest probability, or minus the predicted 6-month score). PPV = precision of "impaired". NPV = precision of "normal". CIs: 2000 class-stratified subject bootstraps.

## 1. Embeddings (`aim2_embed.py --band Theta`)
| Item | Value |
|---|---|
| Subjects / regions | 71 / 90 |
| Encoders (one per outer fold) | 5, all status `ok` |
| Max Lorentz constraint error | 6.1e-05 |
| Mean radius per encoder | 2.20–2.44 |
| Radius range over regions | 0.014–3.73 |
| Mean radius, encoder-training vs held-out subjects (folds 1–5) | 2.20 vs 2.20 / 2.30 vs 2.33 / 2.31 vs 2.28 / 2.35 vs 2.35 / 2.44 vs 2.42 |
| Median product distance D per encoder | 46.5–52.0 |
| Correlation of region radius profiles between encoders | 0.912–0.987 (mean 0.956) |

- The constraint error is negligible. Held-out subjects have the same mean radius as the encoder-training subjects, so the encoders do not shift the test subjects.
- The theta radii are larger than the alpha radii (mean 2.20–2.44 against 1.83–1.97). The 5 encoders agree more on the region radius profile (mean correlation 0.96, alpha 0.86).

## 2. Pre-specified models (`aim2_classify.py --band Theta`)
### Task `current` (71 subjects, 29 impaired)
| Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Acc | F1 (imp.) | Macro-F1 | BA JHU / UTH | Perm. p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3 (primary) | 0.490 [0.372, 0.607] | 0.484 [0.350, 0.626] | 0.552 | 0.429 | 0.400 | 0.581 | 0.479 | 0.464 | 0.478 | 0.42 / 0.53 | 0.527 | 1.000 |
| M1 | 0.515 [0.433, 0.602] | 0.456 [0.313, 0.594] | 0.172 | 0.857 | 0.455 | 0.600 | 0.577 | 0.250 | 0.478 | 0.50 / 0.48 | 0.333 | 0.998 |
| M4 | 0.452 [0.334, 0.575] | 0.390 [0.259, 0.529] | 0.379 | 0.524 | 0.355 | 0.550 | 0.465 | 0.367 | 0.452 | 0.39 / 0.45 | 0.783 | 1.000 |
| M2 | 0.539 [0.435, 0.639] | 0.531 [0.391, 0.672] | 0.793 | 0.286 | 0.434 | 0.667 | 0.493 | 0.561 | 0.480 | 0.53 / 0.50 | 0.237 | 0.947 |

- No model beats chance (every Holm p ≥ 0.94). M2 calls most subjects impaired (sensitivity 0.79, specificity 0.29). M1 calls most subjects normal (sensitivity 0.17).
- The AUCs agree (0.39–0.53, every CI contains 0.50). M4 has AUC 0.39 [0.26, 0.53]: below chance, but inside the noise.

### Task `moca6m` (52 subjects, 16 impaired)
| Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Acc | F1 (imp.) | Macro-F1 | BA JHU / UTH | Perm. p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3 (primary) | 0.486 [0.458, 0.500] | 0.352 [0.200, 0.523] | 0.000 | 0.972 | 0.000 | 0.686 | 0.673 | 0.000 | 0.402 | 0.47 / 0.50 | 0.825 | 1.000 |
| M1 | 0.580 [0.441, 0.719] | 0.590 [0.425, 0.741] | 0.438 | 0.722 | 0.412 | 0.743 | 0.635 | 0.424 | 0.578 | 0.57 / 0.53 | 0.172 | 0.515 |
| M4 | 0.608 [0.472, 0.743] | 0.580 [0.410, 0.752] | 0.438 | 0.778 | 0.467 | 0.757 | 0.673 | 0.452 | 0.609 | 0.57 / 0.59 | 0.096 | 0.384 |
| M2 | 0.472 [0.431, 0.500] | 0.543 [0.378, 0.707] | 0.000 | 0.944 | 0.000 | 0.680 | 0.654 | 0.000 | 0.395 | 0.45 / 0.50 | 0.904 | 1.000 |
| *Ref: carry forward the 1-month class* | 0.764 [0.639, 0.882] | 0.855 [0.714, 0.961] | 0.750 | 0.778 | 0.600 | 0.875 | 0.769 | 0.667 | 0.745 | 0.72 / 0.81 | — | — |
| *Ref: linear regression on the 1-month MoCA* | 0.806 [0.681, 0.913] | 0.843 [0.705, 0.951] | 0.750 | 0.861 | 0.706 | 0.886 | 0.827 | 0.727 | 0.800 | 0.78 / 0.84 | — | — |

- No model is significant. The best is M4 (p 0.096, Holm p 0.38). The alpha M4 result (BA 0.681, Holm p 0.048) does not repeat in theta.
- M3 and M2 call no subject impaired (sensitivity 0).
- AUC 0.35–0.59, every CI contains 0.50. M3 has AUC 0.35 [0.20, 0.52]: its predicted scores rank the subjects slightly in the wrong direction. The 1-month MoCA references have AUC 0.84–0.86.
- The 1-month MoCA references are better than every brain model.

**Score regression, task `moca6m`**

The true 6-month scores have SD 4.13.

| Model | MAE | R² | Spearman | Perm. p (MAE) | SD of predictions | Prediction range |
|---|---|---|---|---|---|---|
| M3 (primary) | 2.77 | -0.13 | -0.07 | 0.468 | 0.41 | 25.3 to 28.3 |
| M1 | 2.87 | -0.01 | 0.29 | 0.115 | 1.35 | 22.7 to 28.0 |
| M4 | 3.00 | -0.08 | 0.16 | 0.185 | 1.71 | 21.9 to 30.9 |
| M2 | 2.78 | -0.13 | 0.20 | 0.539 | 0.64 | 24.1 to 28.5 |
| *Ref: linear regression on the 1-month MoCA* | 2.12 | 0.39 | 0.59 | — | 2.66 | 17.9 to 29.6 |

- R² is 0 or negative for every model: the regressions do not predict the score better than the mean. The best rank correlation is M1 (Spearman 0.29), and its permutation p (0.115) is not significant.
- M3 and M2 shrink their predictions to the mean (SD 0.41 and 0.64, against 4.13 for the true scores). This is why they call nobody impaired.

## 3. Metrics with 95% CIs (`aim2_threshold_metrics.py --band Theta`)
### Task `current`
| Estimate | Model | BA | AUC | Sensitivity | Specificity | PPV | NPV | F1 (imp.) |
|---|---|---|---|---|---|---|---|---|
| pre-specified | M3 (primary) | 0.490 [0.372, 0.607] | 0.484 [0.350, 0.626] | 0.552 [0.379, 0.724] | 0.429 [0.286, 0.571] | 0.400 [0.300, 0.500] | 0.581 [0.444, 0.714] | 0.464 [0.338, 0.583] |
| pre-specified | M1 | 0.515 [0.433, 0.602] | 0.456 [0.313, 0.594] | 0.172 [0.034, 0.310] | 0.857 [0.738, 0.952] | 0.455 [0.167, 0.750] | 0.600 [0.552, 0.655] | 0.250 [0.057, 0.426] |
| pre-specified | M4 | 0.452 [0.334, 0.575] | 0.390 [0.259, 0.529] | 0.379 [0.207, 0.552] | 0.524 [0.381, 0.667] | 0.355 [0.219, 0.500] | 0.550 [0.442, 0.656] | 0.367 [0.214, 0.515] |
| pre-specified | M2 | 0.539 [0.435, 0.639] | 0.531 [0.391, 0.672] | 0.793 [0.621, 0.931] | 0.286 [0.167, 0.429] | 0.434 [0.367, 0.500] | 0.667 [0.467, 0.850] | 0.561 [0.469, 0.642] |
| nested | M4 | 0.575 [0.462, 0.686] | 0.527 [0.386, 0.673] | 0.483 [0.310, 0.655] | 0.667 [0.524, 0.810] | 0.500 [0.360, 0.645] | 0.651 [0.561, 0.750] | 0.491 [0.340, 0.633] |
| nested | M2 | 0.491 [0.369, 0.612] | 0.449 [0.317, 0.588] | 0.483 [0.310, 0.655] | 0.500 [0.357, 0.643] | 0.400 [0.276, 0.516] | 0.583 [0.464, 0.700] | 0.438 [0.290, 0.571] |
| nested | M3 (primary) | 0.461 [0.361, 0.564] | 0.367 [0.240, 0.504] | 0.207 [0.069, 0.345] | 0.714 [0.571, 0.857] | 0.333 [0.133, 0.538] | 0.566 [0.500, 0.635] | 0.255 [0.091, 0.417] |
| nested | M1 | 0.466 [0.367, 0.575] | 0.444 [0.308, 0.582] | 0.241 [0.103, 0.414] | 0.690 [0.548, 0.833] | 0.350 [0.167, 0.539] | 0.569 [0.500, 0.642] | 0.286 [0.128, 0.441] |
| grid best | M4 | 0.626 [0.512, 0.736] | 0.583 [0.444, 0.714] | 0.586 [0.414, 0.759] | 0.667 [0.524, 0.810] | 0.548 [0.423, 0.680] | 0.700 [0.600, 0.810] | 0.567 [0.426, 0.697] |
| grid best | M1 | 0.597 [0.516, 0.683] | 0.456 [0.305, 0.608] | 0.241 [0.103, 0.414] | 0.952 [0.881, 1.000] | 0.778 [0.500, 1.000] | 0.645 [0.600, 0.702] | 0.368 [0.171, 0.558] |
| grid best | M2 | 0.644 [0.532, 0.750] | 0.562 [0.421, 0.695] | 0.621 [0.448, 0.793] | 0.667 [0.524, 0.810] | 0.562 [0.441, 0.696] | 0.718 [0.619, 0.824] | 0.590 [0.456, 0.712] |
| grid best | M3 (primary) | 0.567 [0.468, 0.665] | 0.527 [0.389, 0.665] | 0.276 [0.138, 0.448] | 0.857 [0.738, 0.952] | 0.571 [0.333, 0.818] | 0.632 [0.574, 0.694] | 0.372 [0.186, 0.542] |

### Task `moca6m`
| Estimate | Model | BA | AUC | Sensitivity | Specificity | PPV | NPV | F1 (imp.) |
|---|---|---|---|---|---|---|---|---|
| pre-specified | M3 (primary) | 0.486 [0.458, 0.500] | 0.352 [0.200, 0.523] | 0.000 [0.000, 0.000] | 0.972 [0.917, 1.000] | 0.000 [0.000, 0.000] | 0.686 [0.673, 0.692] | 0.000 [0.000, 0.000] |
| pre-specified | M1 | 0.580 [0.441, 0.719] | 0.590 [0.425, 0.741] | 0.438 [0.188, 0.688] | 0.722 [0.583, 0.861] | 0.412 [0.222, 0.611] | 0.743 [0.656, 0.838] | 0.424 [0.214, 0.611] |
| pre-specified | M4 | 0.608 [0.472, 0.743] | 0.580 [0.410, 0.752] | 0.438 [0.188, 0.688] | 0.778 [0.639, 0.917] | 0.467 [0.267, 0.692] | 0.757 [0.676, 0.844] | 0.452 [0.231, 0.645] |
| pre-specified | M2 | 0.472 [0.431, 0.500] | 0.543 [0.378, 0.707] | 0.000 [0.000, 0.000] | 0.944 [0.861, 1.000] | 0.000 [0.000, 0.000] | 0.680 [0.660, 0.692] | 0.000 [0.000, 0.000] |
| pre-specified | *Ref: linear regression on the 1-month MoCA* | 0.806 [0.681, 0.913] | 0.843 [0.705, 0.951] | 0.750 [0.500, 0.938] | 0.861 [0.749, 0.972] | 0.706 [0.529, 0.917] | 0.886 [0.800, 0.970] | 0.727 [0.552, 0.875] |
| pre-specified | *Ref: carry forward the 1-month class* | 0.764 [0.639, 0.882] | 0.855 [0.714, 0.961] | 0.750 [0.500, 0.938] | 0.778 [0.639, 0.917] | 0.600 [0.455, 0.778] | 0.875 [0.784, 0.968] | 0.667 [0.513, 0.811] |
| nested | M4 | 0.569 [0.420, 0.708] | 0.622 [0.462, 0.780] | 0.500 [0.250, 0.750] | 0.639 [0.472, 0.806] | 0.381 [0.222, 0.550] | 0.742 [0.633, 0.846] | 0.432 [0.250, 0.600] |
| nested | M2 | 0.517 [0.385, 0.653] | 0.451 [0.273, 0.637] | 0.312 [0.125, 0.562] | 0.722 [0.583, 0.861] | 0.333 [0.133, 0.538] | 0.703 [0.625, 0.788] | 0.323 [0.129, 0.516] |
| nested | M3 (primary) | 0.417 [0.285, 0.556] | 0.427 [0.246, 0.608] | 0.250 [0.062, 0.500] | 0.583 [0.417, 0.750] | 0.211 [0.056, 0.369] | 0.636 [0.536, 0.731] | 0.229 [0.059, 0.412] |
| nested | M1 | 0.455 [0.337, 0.576] | 0.528 [0.354, 0.691] | 0.188 [0.000, 0.375] | 0.722 [0.583, 0.861] | 0.231 [0.000, 0.455] | 0.667 [0.595, 0.737] | 0.207 [0.000, 0.400] |
| grid best | M4 | 0.642 [0.503, 0.778] | 0.635 [0.465, 0.811] | 0.562 [0.312, 0.812] | 0.722 [0.583, 0.861] | 0.474 [0.312, 0.667] | 0.788 [0.694, 0.893] | 0.514 [0.323, 0.686] |
| grid best | M1 | 0.615 [0.503, 0.740] | 0.536 [0.345, 0.726] | 0.312 [0.125, 0.562] | 0.917 [0.833, 1.000] | 0.625 [0.333, 1.000] | 0.750 [0.694, 0.821] | 0.417 [0.174, 0.643] |
| grid best | M2 | 0.719 [0.583, 0.844] | 0.684 [0.502, 0.842] | 0.688 [0.438, 0.875] | 0.750 [0.611, 0.889] | 0.550 [0.391, 0.722] | 0.844 [0.750, 0.938] | 0.611 [0.438, 0.765] |
| grid best | M3 (primary) | 0.625 [0.483, 0.753] | 0.592 [0.429, 0.741] | 0.750 [0.500, 0.938] | 0.500 [0.333, 0.667] | 0.400 [0.292, 0.517] | 0.818 [0.678, 0.952] | 0.522 [0.383, 0.650] |

- Only 16 subjects are impaired at 6 months, so the sensitivity CIs are very wide.

**`impairment_accuracy`** (user definition, 2026-11-26). A subject counts as correct when the predicted and the true 6-month score are on the same side of 26. The only difference from `accuracy` is the cut on the predicted score: 26 here, 25.5 in `aim2_classify.py`.

| Estimate | Model | impairment_accuracy (cut 26) [95% CI] | accuracy (cut 25.5) | Predictions in [25.5, 26) |
|---|---|---|---|---|
| pre-specified | M3 (primary) | 0.673 [0.635, 0.692] | 0.673 | 0 |
| pre-specified | M1 | 0.538 [0.404, 0.673] | 0.635 | 5 |
| pre-specified | M4 | 0.577 [0.442, 0.712] | 0.673 | 5 |
| pre-specified | M2 | 0.654 [0.596, 0.692] | 0.654 | 0 |
| pre-specified | *Ref: linear regression on the 1-month MoCA* | 0.769 [0.654, 0.865] | 0.827 | 3 |
| pre-specified | *Ref: carry forward the 1-month class* | 0.769 [0.654, 0.865] | 0.769 | 0 |
| nested | M4 | 0.615 [0.481, 0.750] | 0.596 | 1 |
| nested | M2 | 0.558 [0.423, 0.673] | 0.596 | 6 |
| nested | M3 (primary) | 0.462 [0.327, 0.596] | 0.481 | 1 |
| nested | M1 | 0.558 [0.423, 0.692] | 0.558 | 10 |
| grid best | M4 | 0.654 [0.538, 0.769] | 0.673 | 1 |
| grid best | M1 | 0.635 [0.500, 0.750] | 0.731 | 9 |
| grid best | M2 | 0.673 [0.538, 0.788] | 0.731 | 5 |
| grid best | M3 (primary) | 0.577 [0.442, 0.712] | 0.577 | 0 |

- The `nested` and `grid best` rows were added on 2026-11-27. The tune prediction files had no true 6-month score, so these rows were empty before. `aim2_threshold_metrics.py` now takes the score from `labels.csv`. No other value in the table changed.
- **The cut matters for M1 and M4.** Each has 5 predictions between 25.5 and 26. With the cut at 26 these become "impaired": M1 drops from 0.635 to 0.538 and M4 from 0.673 to 0.577.
- The majority rule ("everyone is normal") gives 36/52 = 0.692. No pre-specified or nested model is above this value with either cut. Only the optimistic grid-best M1 and M2 are above it, with the cut at 25.5 (0.731).

## 4. Exhaustive tuning, optimistic (`aim2_tune.py --band Theta`)
### Task `current`
| Model | Settings | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Grid median BA | Settings at the best |
|---|---|---|---|---|---|---|---|---|---|
| M3 (primary) | 884 | 0.567 [0.468, 0.665] | 0.527 [0.389, 0.665] | 0.28 | 0.86 | 0.57 | 0.63 | 0.500 | 1 |
| M1 | 2880 | 0.597 [0.516, 0.683] | 0.456 [0.305, 0.608] | 0.24 | 0.95 | 0.78 | 0.65 | 0.496 | 1 |
| M4 | 2100 | 0.626 [0.512, 0.736] | 0.583 [0.444, 0.714] | 0.59 | 0.67 | 0.55 | 0.70 | 0.500 | 1 |
| M2 | 3120 | 0.644 [0.532, 0.750] | 0.562 [0.421, 0.695] | 0.62 | 0.67 | 0.56 | 0.72 | 0.500 | 1 |

Best settings: **M4** scaler none, pca 10, est logreg, penalty elasticnet, C 0.316, l1_ratio 0.5, cw balanced; **M1** forest et, n_estimators 1000, max_features log2, min_samples_leaf 2, max_depth 5, cw none, criterion entropy; **M2** scaler none, pca 10, C 10, gamma 0.001, cw balanced; **M3** kernel laplace, lam 3.16, C 1, cw balanced.

### Task `moca6m`
| Model | Settings | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Grid median BA | Settings at the best | MAE | R² | Prediction range |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3 (primary) | 1768 | 0.625 [0.483, 0.753] | 0.592 [0.429, 0.741] | 0.75 | 0.50 | 0.40 | 0.82 | 0.500 | 2 | 199.85 | -4011.62 | -736 to 463 |
| M1 | 960 | 0.615 [0.503, 0.740] | 0.536 [0.345, 0.726] | 0.31 | 0.92 | 0.62 | 0.75 | 0.521 | 1 | 2.82 | -0.02 | 24 to 28 |
| M4 | 1050 | 0.642 [0.503, 0.778] | 0.635 [0.465, 0.811] | 0.56 | 0.72 | 0.47 | 0.79 | 0.500 | 2 | 3.36 | -0.51 | 17 to 41 |
| M2 | 6240 | 0.719 [0.583, 0.844] | 0.684 [0.502, 0.842] | 0.69 | 0.75 | 0.55 | 0.84 | 0.500 | 1 | 3.13 | -0.30 | 18 to 33 |

Best settings: **M4** scaler standard, pca 0, est enet, alpha 0.0316, l1_ratio 0.9; **M1** forest et, n_estimators 300, max_features 0.3, min_samples_leaf 2, max_depth 3, criterion friedman_mse; **M2** scaler none, pca 0, C 1e+03, gamma 0.001, epsilon 0.01; **M3** kernel gauss, lam 0.562, C 1e+03, epsilon 0.3.

**Problems with the optimistic values**
1. **M3 in `moca6m` does not predict valid scores.** Its predictions go from −736 to 463 (MAE 200). The large C lets the SVR extrapolate. It is a ranking result, not a score prediction.
2. **Each best value is a narrow peak.** The grid medians are 0.50–0.52. Only 1–2 settings reach each best value.
3. M2 has the highest optimistic value in both tasks, but its nested value is near chance in both (section 5).
4. **The Gauss kernel of M3 is not valid** (code review, 2026-11-27). exp(−λ(D/m)²) on the summed hyperbolic distance is not positive semi-definite. libsvm still fits it, but the fit is not a proper SVM. The grid-best M3 uses it in `moca6m` (Laplace in `current`). The nested M3 picks it in 4 of 5 folds in `current` and in all 5 folds in `moca6m`.

## 5. Nested tuning, unbiased (`aim2_tune.py --nested --band Theta`)
### Task `current`
| Model | Settings | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Optimistic best BA | Inner BA of the choices |
|---|---|---|---|---|---|---|---|---|---|
| M3 (primary) | 884 | 0.461 [0.361, 0.564] | 0.367 [0.240, 0.504] | 0.21 | 0.71 | 0.33 | 0.57 | 0.567 | 0.54–0.65 |
| M1 | 2880 | 0.466 [0.367, 0.575] | 0.444 [0.308, 0.582] | 0.24 | 0.69 | 0.35 | 0.57 | 0.597 | 0.56–0.68 |
| M4 | 2100 | 0.575 [0.462, 0.686] | 0.527 [0.386, 0.673] | 0.48 | 0.67 | 0.50 | 0.65 | 0.626 | 0.60–0.70 |
| M2 | 3120 | 0.491 [0.369, 0.612] | 0.449 [0.317, 0.588] | 0.48 | 0.50 | 0.40 | 0.58 | 0.644 | 0.60–0.69 |

### Task `moca6m`
| Model | Settings | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Optimistic best BA | Inner BA of the choices | MAE | R² | Prediction range |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3 (primary) | 1768 | 0.417 [0.285, 0.556] | 0.427 [0.246, 0.608] | 0.25 | 0.58 | 0.21 | 0.64 | 0.625 | 0.55–0.86 | 31.78 | -193.15 | -141 to 201 |
| M1 | 960 | 0.455 [0.337, 0.576] | 0.528 [0.354, 0.691] | 0.19 | 0.72 | 0.23 | 0.67 | 0.615 | 0.58–0.67 | 2.95 | -0.04 | 22 to 28 |
| M4 | 1050 | 0.569 [0.420, 0.708] | 0.622 [0.462, 0.780] | 0.50 | 0.64 | 0.38 | 0.74 | 0.642 | 0.58–0.74 | 3.61 | -0.57 | 16 to 40 |
| M2 | 6240 | 0.517 [0.385, 0.653] | 0.451 [0.273, 0.637] | 0.31 | 0.72 | 0.33 | 0.70 | 0.719 | 0.58–0.75 | 3.52 | -0.70 | 21 to 31 |

- In every row the nested value is lower than the optimistic best (by 0.05–0.15 in `current` and 0.07–0.21 in `moca6m`).
- Every nested CI contains 0.50. No nested value reaches the 1-month MoCA reference (0.806).
- M4 is the only model above 0.55 in both tasks. It is also the model with the smallest drop from the optimistic value.
- With nested selection, M3 in `moca6m` still predicts invalid scores (range −141 to 201).
- Nested AUC: `current` 0.37–0.53, `moca6m` 0.43–0.62. Every AUC CI contains 0.50.

## 6. Meaning
- Theta gives no Aim 2 signal: no estimate of any model is clearly above chance in either task, by BA or by AUC.
- The best theta model is M4 (nested BA 0.575 in `current`, 0.569 in `moca6m`), but its CIs contain 0.50.
- Theta does not repeat the weak alpha `moca6m` signal ([[results-aim2-alpha]]). This supports the reading that the alpha result may be chance.
- Theta is an alternative band. A choice of the band by its Aim 2 result needs the nested selection of the plan's selection protocol.

- **Subnetwork features only** (2026-11-27, [[results-aim2-subnetworks]]): with Baker's 8 subnetworks, theta stays at chance in both tasks (every Holm p 1.0).

## Related
[[results-overview]] · [[results-aim2-alpha]] · [[results-aim1-theta]] · [[impl-theta-band]] · [[impl-aim2]] · [[impl-aim2-tune]] · [[small-sample-evaluation]] · [[results-aim2-subnetworks]]

## Sources
[[fhnn-vci-code]]
