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
{{embeddings}}

- The constraint error is negligible. Held-out subjects have the same mean radius as the encoder-training subjects, so the encoders do not shift the test subjects.
- The theta radii are larger than the alpha radii (mean 2.20–2.44 against 1.83–1.97). The 5 encoders agree more on the region radius profile (mean correlation 0.96, alpha 0.86).

## 2. Pre-specified models (`aim2_classify.py --band Theta`)
### Task `current` ({{n_current}})
{{protocol_current}}

- No model beats chance (every Holm p ≥ 0.94). M2 calls most subjects impaired (sensitivity 0.79, specificity 0.29). M1 calls most subjects normal (sensitivity 0.17).
- The AUCs agree (0.39–0.53, every CI contains 0.50). M4 has AUC 0.39 [0.26, 0.53]: below chance, but inside the noise.

### Task `moca6m` ({{n_moca6m}})
{{protocol_moca6m}}

- No model is significant. The best is M4 (p 0.096, Holm p 0.38). The alpha M4 result (BA 0.681, Holm p 0.048) does not repeat in theta.
- M3 and M2 call no subject impaired (sensitivity 0).
- AUC 0.35–0.59, every CI contains 0.50. M3 has AUC 0.35 [0.20, 0.52]: its predicted scores rank the subjects slightly in the wrong direction. The 1-month MoCA references have AUC 0.84–0.86.
- The 1-month MoCA references are better than every brain model.

**Score regression, task `moca6m`**

{{regression_moca6m}}

- R² is 0 or negative for every model: the regressions do not predict the score better than the mean. The best rank correlation is M1 (Spearman 0.29), and its permutation p (0.115) is not significant.
- M3 and M2 shrink their predictions to the mean (SD 0.41 and 0.64, against 4.13 for the true scores). This is why they call nobody impaired.

## 3. Metrics with 95% CIs (`aim2_threshold_metrics.py --band Theta`)
### Task `current`
{{ci_current}}

### Task `moca6m`
{{ci_moca6m}}

- Only 16 subjects are impaired at 6 months, so the sensitivity CIs are very wide.

**`impairment_accuracy`** (user definition, 2026-11-26). A subject counts as correct when the predicted and the true 6-month score are on the same side of 26. The only difference from `accuracy` is the cut on the predicted score: 26 here, 25.5 in `aim2_classify.py`.

{{impacc_moca6m}}

- The `nested` and `grid best` rows were added on 2026-11-27. The tune prediction files had no true 6-month score, so these rows were empty before. `aim2_threshold_metrics.py` now takes the score from `labels.csv`. No other value in the table changed.
- **The cut matters for M1 and M4.** Each has 5 predictions between 25.5 and 26. With the cut at 26 these become "impaired": M1 drops from 0.635 to 0.538 and M4 from 0.673 to 0.577.
- The majority rule ("everyone is normal") gives 36/52 = 0.692. No pre-specified or nested model is above this value with either cut. Only the optimistic grid-best M1 and M2 are above it, with the cut at 25.5 (0.731).

## 4. Exhaustive tuning, optimistic (`aim2_tune.py --band Theta`)
### Task `current`
{{grid_current}}

{{grid_settings_current}}

### Task `moca6m`
{{grid_moca6m}}

{{grid_settings_moca6m}}

**Problems with the optimistic values**
1. **M3 in `moca6m` does not predict valid scores.** Its predictions go from −736 to 463 (MAE 200). The large C lets the SVR extrapolate. It is a ranking result, not a score prediction.
2. **Each best value is a narrow peak.** The grid medians are 0.50–0.52. Only 1–2 settings reach each best value.
3. M2 has the highest optimistic value in both tasks, but its nested value is near chance in both (section 5).
4. **The Gauss kernel of M3 is not valid** (code review, 2026-11-27). exp(−λ(D/m)²) on the summed hyperbolic distance is not positive semi-definite. libsvm still fits it, but the fit is not a proper SVM. The grid-best M3 uses it in `moca6m` (Laplace in `current`). The nested M3 picks it in 4 of 5 folds in `current` and in all 5 folds in `moca6m`.

## 5. Nested tuning, unbiased (`aim2_tune.py --nested --band Theta`)
### Task `current`
{{nested_current}}

### Task `moca6m`
{{nested_moca6m}}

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
