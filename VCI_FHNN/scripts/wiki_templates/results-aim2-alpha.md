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
{{embeddings}}

- The constraint error is negligible. Held-out subjects have the same mean radius as the encoder-training subjects, so the encoders do not shift the test subjects.
- The 5 encoders agree less on the region radius profile (mean correlation 0.86) than the theta encoders (0.96).

## 2. Pre-specified models (`aim2_classify.py`)
### Task `current` ({{n_current}})
{{protocol_current}}

- No model beats chance (every Holm p ≥ 0.79). M3 and M1 call most subjects normal. M2 does the opposite.
- The AUCs agree (0.43–0.59, every CI contains 0.50). M3 has BA 0.56 but AUC 0.49, so its BA does not come from a useful ranking of the subjects.

### Task `moca6m` ({{n_moca6m}})
{{protocol_moca6m}}

- M4 passes Holm, but only just (Holm p 0.048). M1 is nominally significant (p 0.035) but does not pass Holm. This is weak evidence.
- AUC: M4 0.69 [0.52, 0.85] and M1 0.69 [0.53, 0.84]. Their lower CI limits are just above 0.50. The 1-month MoCA references have AUC 0.84–0.86.
- M4 has PPV 0.62 and NPV 0.80. The linear-regression reference has PPV 0.71 and NPV 0.89.
- The 1-month MoCA references are better than every brain model.
- **Caution:** the same visit-1 graph does not predict the 1-month class but weakly predicts the 6-month class. Chance is plausible. Holm covers the 4 models of one task. Across the 8 tests of both tasks, M4 (p 0.012) would not survive.

**Score regression, task `moca6m`**

{{regression_moca6m}}

- R² is about 0 or negative for every model: the regressions do not predict the score better than the mean. Only the ranking carries information.
- M3 and M2 shrink their predictions to the mean (SD about 0.75, against 4.13 for the true scores). Almost every prediction is above 25.5, so they call nearly everyone normal.
- M4 predicts impossible scores (maximum 37.7 on a 0–30 scale).

## 3. Metrics with 95% CIs (`aim2_threshold_metrics.py`)
### Task `current`
{{ci_current}}

### Task `moca6m`
{{ci_moca6m}}

- Only 16 subjects are impaired at 6 months, so the sensitivity CIs are very wide (for example 0.25–0.75 for M4 and M1).
- The CIs of M4 and of the 1-month MoCA reference overlap on every metric.

**`impairment_accuracy`** (user definition, 2026-11-26). A subject counts as correct when the predicted and the true 6-month score are on the same side of 26. The only difference from `accuracy` is the cut on the predicted score: 26 here, 25.5 in `aim2_classify.py`.

{{impacc_moca6m}}

- The `nested` and `grid best` rows were added on 2026-11-27. The tune prediction files had no true 6-month score, so these rows were empty before. `aim2_threshold_metrics.py` now takes the score from `labels.csv`. No other value in the table changed.
- **The cut matters for M4 and M1.** Each has 7 predictions between 25.5 and 26. With the cut at 26 these become "impaired", and M4 drops from 0.750 to 0.654.
- The majority rule ("everyone is normal") gives 36/52 = 0.692. With the cut at 26, no pre-specified or nested model is above this value (pre-specified M1 and M2 and nested M2 equal it). Only the optimistic grid-best M3 is above it (0.769), and its predicted scores are not valid MoCA values (section 4, problem 1). Accuracy-type metrics reward the larger class, so balanced accuracy stays the main metric.

## 4. Exhaustive tuning, optimistic (`aim2_tune.py`)
### Task `current`
{{grid_current}}

{{grid_settings_current}}

### Task `moca6m`
{{grid_moca6m}}

{{grid_settings_moca6m}}

**Problems with the optimistic values**
1. **M3 in `moca6m` does not predict valid scores.** Its predictions go from −34 to 87 on a 0–30 scale (MAE 18). The large C and small ε let the SVR extrapolate. Its order of subjects carries some information, and the cut at 25.5 falls in a useful place by chance. It is a ranking result, not a score prediction.
2. **Each best value is a narrow peak.** The grid medians are 0.50 (0.60 for M1 in `moca6m`). Only 1–3 settings reach each best value.
3. **The tasks disagree on the best model.** M3 is the worst in `current` and the best in `moca6m`.
4. **The grid-best M3 uses a kernel that is not valid** (code review, 2026-11-27). The Gauss kernel exp(−λ(D/m)²) on the summed hyperbolic distance is not positive semi-definite (smallest eigenvalue about −0.04). libsvm still fits it, but the fit is not a proper SVM. The grid-best M3 uses the Gauss kernel in both tasks, and the nested M3 picks it in 4 of 5 folds in both tasks. The Laplace kernel is valid. Treat the M3 tuning values with this in mind.

## 5. Nested tuning, unbiased (`aim2_tune.py --nested`)
### Task `current`
{{nested_current}}

### Task `moca6m`
{{nested_moca6m}}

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
