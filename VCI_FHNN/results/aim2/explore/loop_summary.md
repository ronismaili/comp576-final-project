# Aim 2 exploratory model search: loop summary

Date: 2026-11-27. Script: `scripts/aim2_explore.py` (families `base`, `new`, `extra`). Ledger: `loop_ledger.csv`.

**This search is exploratory.** It was planned after the main Aim 2 results (`aim2_classify.py`, `aim2_tune.py`) were known. It tests many models on the same 71 (`current_reg`) and 52 (`moca6m`) subjects. Report only the max-T p values as evidence, and treat every best value as optimistic.

## Method
- Same subjects, outer 5 folds, inner 3-fold CV (scoring MAE), standardised target, and metrics as `aim2_classify.py`. Fold k of the `fhnn_*` features uses encoder k.
- A model type = one estimator name. Each table row is the best feature set of that type, by MAE.
- `current_reg`: regress the 1-month MoCA; impaired if the prediction is < 25.5; scored against the 1-month class. `moca6m`: the same with the 6-month MoCA.
- BA = balanced accuracy (chance 0.50). AUC = ROC-AUC of minus the predicted score. R² = 0 means no better than the training mean.
- **perm_p** = per-model p of BA (200 within-site label shuffles, whole pipeline refitted). **maxT_p** = family-wise p of BA over ALL models of the task in all three families: for each shuffle, the null value is the best BA of all models. The three families use the same seeds (20000 + i), so shuffle i has the same labels in every null file. The p values test BA, not MAE.

## Task `current_reg` (1-month MoCA score, 71 subjects, 29 impaired)
19 model types, 59 (feature, model) pairs, 200 shuffles. Sorted by MAE.

| Model type | Family | Best features (by MAE) | MAE | R² | BA | AUC | perm_p | maxT_p (all families) |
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

- **Best MAE:** `hgb` on `subnet_alpha`, MAE 2.71, R² 0.03, BA 0.597, AUC 0.649, maxT p 0.73.
- **Best BA of all 59 models:** `et` on `graph_alpha` (family `new`), BA 0.679, AUC 0.689, MAE 2.81, perm p 0.010, **maxT p 0.080**. This is the lowest maxT p of the search, but it does not reach 0.05.
- R² is between −0.63 and 0.11 over the 59 models. No model explains more than about 11% of the variance of the 1-month score, and most are at or below the mean. Any signal is in the ranking (AUC up to about 0.69), not in the score.
- **Comparison with FHNN.** The pre-specified FHNN models of task `current` (classification) give BA 0.44–0.56 and AUC 0.43–0.59, all at chance. The FHNN features in this search give MAE 2.86–3.45 and BA 0.44–0.63 (best `fhnn_rad|et`: MAE 2.86, BA 0.633, AUC 0.672). The PLV summary features give the lowest MAE values (2.71–2.80), but the difference is about 0.15 MoCA points and no model passes max-T.

## Task `moca6m` (6-month MoCA score, 52 subjects, 16 impaired)
20 model types, 63 (feature, model) pairs, 200 shuffles. Sorted by MAE. `resid` uses the 1-month MoCA as an input.

| Model type | Family | Best features (by MAE) | MAE | R² | BA | AUC | perm_p | maxT_p (all families) |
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

| Reference | MAE | R² | BA | AUC |
|---|---|---|---|---|
| `ref_linreg_1m_moca` (linear regression on the 1-month MoCA) | 2.12 | 0.39 | 0.806 | 0.843 |
| FHNN pre-specified M4 (`aim2_classify.py`, Holm p 0.048) | 2.82 | −0.06 | 0.681 | 0.691 |
| FHNN pre-specified M3 (lowest pre-specified FHNN MAE) | 2.68 | 0.01 | 0.458 | 0.566 |
| FHNN nested M1 (`aim2_tune.py --nested`) | 2.63 | 0.07 | 0.618 | 0.684 |

- **Best MAE overall:** `resid` on `subnet_ab`, MAE 2.13, BA 0.792, AUC 0.845, maxT p 0.010. But `resid` takes the 1-month MoCA as an input. It does not beat `ref_linreg_1m_moca` (MAE 2.12, BA 0.806, AUC 0.843). Its small maxT p comes from the 1-month MoCA, not from the brain: the shuffles of the 6-month labels also break the link with the 1-month MoCA. The brain features add nothing to the 1-month MoCA.
- **Best brain-only MAE:** `gp` on `subnet_alpha`, MAE 2.62, R² 0.01, BA 0.573, AUC 0.627, maxT p 0.95. This is about 0.5 MoCA points worse than the 1-month MoCA reference, and about the same as the FHNN models (nested M1 2.63, pre-specified M3 2.68).
- **Best brain-only BA:** 0.674 (`bayes` on `fhnn_tan`, AUC 0.719, but MAE 3.91 and R² −0.68: a good cut by chance, not a good score prediction), then 0.653 (`huber` on `graph_alpha`) and 0.649 (`et` on `fhnn_rad`). No brain-only model is above the pre-specified M4 (BA 0.681). The lowest brain-only maxT p is 0.29.
- Every brain-only R² is between −0.71 and 0.05. No brain model predicts the 6-month score better than the mean.

## Conclusion
- 19 model types (`current_reg`) and 20 model types (`moca6m`) were tested, 59 and 63 (feature, model) pairs.
- No brain-only model passes the family-wise max-T test in either task. The closest is `graph_alpha|et` in `current_reg` (BA 0.679, maxT p 0.080).
- No brain-only model predicts either MoCA score well (R² at most 0.11 for the 1-month score and 0.05 for the 6-month score; the 1-month MoCA reference has R² 0.39 for the 6-month score).
- No model beats the 1-month MoCA reference for the 6-month score, and the brain features add nothing to it.
- The FHNN embeddings and the plain PLV summaries perform about the same. The lowest MAE values come from the subnetwork PLV blocks with tree or kernel models, but the differences are small.
- A possible confirmatory step: name one model (for example `graph_alpha|et` for the 1-month class) before any new run, and test it alone with repeated CV and 1000 shuffles. A cohort that is not in this data would be a stronger test.
