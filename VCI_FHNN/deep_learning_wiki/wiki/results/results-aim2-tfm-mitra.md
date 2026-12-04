---
title: "Results: Aim 2 Tabular Foundation Model — Mitra regressor v1 (Amazon, AutoGluon)"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, aim2, moca, exploratory, tabular-foundation-model, mitra, maxT]
updated: 2026-11-29
---

# Results: Aim 2 TFM — Mitra regressor v1 (Amazon, AutoGluon)

A 72 M-parameter tabular foundation model pretrained on a mix of synthetic priors. This page tests it on the two MoCA score tasks of Aim 2, with the protocol of [[results-aim2-explore]]: the same subjects, outer folds, metrics and permutation seeds. **This analysis is exploratory and post hoc.** It was planned after the Aim 2 and explore results were known (user request, 2026-11-29). Code: `scripts/aim2_tfm.py` with the adapter `scripts/tfm_models/mitra.py` ([[impl-aim2-explore]]). Hub of all TFMs: [[results-aim2-tfm]]. All numbers are aggregate. Part of [[results-overview]].

## Model and settings
- **package**: autogluon.tabular[mitra]
- **version**: 1.5.0
- **checkpoint**: autogluon/mitra-regressor
- **checkpoint_revision**: 5f277aa8f69042d39d6ac3612aed18bb9279bd95
- **license**: Apache-2.0
- **n_estimators**: 1
- **fine_tune**: False
- **mode**: in-context only: Tab2D.from_pretrained + Preprocessor fitted on all training rows + TrainerFinetune.predict with all training rows as support; no fine-tuning, no bagging, no holdout split, no time limit
- **settings**: library defaults otherwise: random_mirror_regression=True, random_mirror_x=True, use_quantile_transformer=False, shuffle_features=False, use_random_transforms=False, precision bfloat16 autocast, max_samples_support 8192, max_samples_query 1024
- **non_default**: fine_tune=False (library default True); preprocessor fitted on all training rows instead of a random 80% split; np.random seeded with seed before each fit
- **run**: Python 3.11.18, torch 2.6.0+cu124, GPU Quadro RTX 5000, device cuda, 2 permutation worker(s), seed 0.
- **runtime** (6 models shared one GPU): `current_reg` 2.0 h, `moca6m` 1.2 h.
- autogluon.tabular 1.5.0, not the newest 1.6.3: 1.6.3 needs torch 2.10 or later, and no CUDA build of that torch exists for this setup.
- Pure in-context mode: no fine-tuning, no AutoGluon bagging, no holdout split. The adapter calls the Mitra classes directly. It fits the target preprocessor on all training rows (the library wrapper uses a random 80% subset with no seed).
- No fine-tuning and no hyperparameter search: the library defaults with a fixed seed. Every PCA and target standardisation is fitted inside the training part of each fold.

## Task `current_reg` (1-month MoCA score, 71 subjects, 29 impaired)
200 within-site shuffles, whole pipeline refitted. Sorted by MAE.

| Features | MAE | R² | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (model) | maxT p (all) | maxT p (brain-only) |
|---|---|---|---|---|---|---|---|---|---|---|
| `pca20_edges_alpha` | 2.83 | 0.02 | 0.605 [0.50, 0.72] | 0.622 [0.49, 0.76] | 0.45 | 0.76 | 0.035 | 0.114 | 0.716 | 0.716 |
| `fhnn_tan` | 2.93 | 0.01 | 0.562 [0.45, 0.68] | 0.600 [0.46, 0.73] | 0.55 | 0.57 | 0.209 | 0.353 | 0.940 | 0.940 |
| `graph_alpha` | 2.96 | 0.01 | 0.638 [0.52, 0.75] | 0.590 [0.44, 0.73] | 0.59 | 0.69 | 0.005 | 0.045 | 0.413 | 0.413 |
| `subnet_alpha` | 3.00 | -0.05 | 0.516 [0.40, 0.63] | 0.506 [0.36, 0.64] | 0.41 | 0.62 | 0.174 | 0.602 | 1.000 | 1.000 |
| `subnet_ab` | 3.00 | -0.05 | 0.585 [0.46, 0.70] | 0.542 [0.40, 0.68] | 0.55 | 0.62 | 0.055 | 0.199 | 0.821 | 0.821 |

### Comparison with the current results
Each input next to the best explore model (by MAE) on the same input. `pca20_edges_alpha` is compared with the models on the raw `edges_alpha`.

| Input | This TFM: MAE / R² / BA / AUC | Best explore model on this input | Its MAE / R² / BA / AUC |
|---|---|---|---|
| `pca20_edges_alpha` | 2.83 / 0.02 / 0.605 / 0.622 | `edges_alpha + lr` (base) | 2.89 / 0.02 / 0.609 / 0.592 |
| `fhnn_tan` | 2.93 / 0.01 / 0.562 / 0.600 | `fhnn_tan + lr` (base) | 2.90 / 0.03 / 0.510 / 0.550 |
| `graph_alpha` | 2.96 / 0.01 / 0.638 / 0.590 | `graph_alpha + et` (new) | 2.81 / 0.08 / 0.679 / 0.689 |
| `subnet_alpha` | 3.00 / -0.05 / 0.516 / 0.506 | `subnet_alpha + hgb` (new) | 2.71 / 0.03 / 0.597 / 0.649 |
| `subnet_ab` | 3.00 / -0.05 / 0.585 / 0.542 | `subnet_ab + lr` (base) | 2.93 / 0.01 / 0.573 / 0.608 |
| **Best brain-only explore model** |  | `subnet_alpha + hgb` (new) | 2.71 / 0.03 / 0.597 / 0.649 |

- Best MAE of this TFM: `pca20_edges_alpha`, MAE 2.83, R² 0.02. Best brain-only explore model: `subnet_alpha + hgb`, MAE 2.71, R² 0.03. Difference +0.12 MoCA points.
- The difference is smaller than about 0.15 MoCA points, so it is within noise for 52–71 subjects.
- Lowest brain-only max-T p of this TFM: 0.413. No feature set passes 0.05.

## Task `moca6m` (6-month MoCA score, 52 subjects, 16 impaired)
200 within-site shuffles, whole pipeline refitted. Sorted by MAE.

| Features | MAE | R² | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (model) | maxT p (all) | maxT p (brain-only) |
|---|---|---|---|---|---|---|---|---|---|---|
| `subnet_alpha` | 2.77 | 0.01 | 0.556 [0.43, 0.68] | 0.550 [0.37, 0.72] | 0.25 | 0.86 | 0.159 | 0.562 | 0.985 | 0.985 |
| `pca20_edges_alpha` | 2.79 | -0.10 | 0.524 [0.42, 0.64] | 0.561 [0.39, 0.72] | 0.19 | 0.86 | 0.299 | 0.786 | 0.995 | 0.995 |
| `fhnn_tan` | 2.81 | -0.01 | 0.542 [0.42, 0.67] | 0.631 [0.47, 0.80] | 0.25 | 0.83 | 0.373 | 0.647 | 0.985 | 0.985 |
| `subnet_ab` | 2.88 | -0.05 | 0.535 [0.46, 0.63] | 0.479 [0.31, 0.65] | 0.12 | 0.94 | 0.269 | 0.706 | 0.990 | 0.990 |
| `graph_alpha` | 2.96 | -0.07 | 0.448 [0.36, 0.54] | 0.590 [0.42, 0.76] | 0.06 | 0.83 | 0.821 | 0.985 | 1.000 | 1.000 |

### Comparison with the current results
Each input next to the best explore model (by MAE) on the same input. `pca20_edges_alpha` is compared with the models on the raw `edges_alpha`.

| Input | This TFM: MAE / R² / BA / AUC | Best explore model on this input | Its MAE / R² / BA / AUC |
|---|---|---|---|
| `subnet_alpha` | 2.77 / 0.01 / 0.556 / 0.550 | `subnet_alpha + gp` (new) | 2.62 / 0.01 / 0.573 / 0.627 |
| `pca20_edges_alpha` | 2.79 / -0.10 / 0.524 / 0.561 | `edges_alpha + bayes` (extra) | 2.91 / -0.10 / 0.622 / 0.684 |
| `fhnn_tan` | 2.81 / -0.01 / 0.542 / 0.631 | `fhnn_tan + pls` (new) | 2.78 / -0.14 / 0.635 / 0.623 |
| `subnet_ab` | 2.88 / -0.05 / 0.535 / 0.479 | `subnet_ab + lr` (base) | 3.17 / -0.15 / 0.472 / 0.429 |
| `graph_alpha` | 2.96 / -0.07 / 0.448 / 0.590 | `graph_alpha + kridge` (extra) | 2.73 / 0.01 / 0.583 / 0.644 |
| **Best brain-only explore model** |  | `subnet_alpha + gp` (new) | 2.62 / 0.01 / 0.573 / 0.627 |
| *Reference: linear regression on the 1-month MoCA* |  |  | 2.12 / 0.39 / 0.806 / 0.843 |
| *FHNN pre-specified M4 (Holm p 0.048)* |  |  | 2.82 / -0.06 / 0.681 / 0.691 |
| *FHNN pre-specified M3* |  |  | 2.68 / 0.01 / 0.458 / 0.566 |
| *FHNN nested M1* |  |  | 2.63 / 0.07 / 0.618 / 0.684 |

- Best MAE of this TFM: `subnet_alpha`, MAE 2.77, R² 0.01. Best brain-only explore model: `subnet_alpha + gp`, MAE 2.62, R² 0.01. Difference +0.15 MoCA points.
- This TFM does not beat the best explore model.
- Lowest brain-only max-T p of this TFM: 0.985. No feature set passes 0.05.
- The 1-month MoCA alone gives MAE 2.12 and R² 0.39. No brain-only model reaches it.

## How to read this page
- **MAE** in MoCA points. **R²** = 0 means no better than the training mean. **BA**: a predicted score < 25.5 is called impaired (chance 0.50). **AUC** of minus the predicted score.
- **maxT p (model)** corrects over the 5 feature sets of this model. **maxT p (all)** corrects over every model of the task: the explore families `base`, `new`, `extra` and every TFM. **maxT p (brain-only)** is the same without the `resid` models, which use the 1-month MoCA. Use the brain-only value for a brain-only claim. The p values test BA, not MAE.
- Joined null files: base, new, extra, tfm_tabpfn, tfm_tabicl, tfm_mitra, tfm_tabdpt, tfm_limix, tfm_tabfm (`current_reg`); base, new, extra, tfm_tabpfn, tfm_tabicl, tfm_mitra, tfm_tabdpt, tfm_limix, tfm_tabfm (`moca6m`).

## Related
- [[results-aim2-tfm]] · [[results-aim2-explore]] · [[impl-aim2-explore]] · [[results-aim2-alpha]] · [[results-overview]]
