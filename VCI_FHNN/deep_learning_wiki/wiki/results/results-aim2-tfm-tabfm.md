---
title: "Results: Aim 2 Tabular Foundation Model — TabFM 1.0 (Google Research)"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, aim2, moca, exploratory, tabular-foundation-model, tabfm, maxT]
updated: 2026-11-29
---

# Results: Aim 2 TFM — TabFM 1.0 (Google Research)

A 1.65 B-parameter zero-shot tabular foundation model. Its preprint reports the first rank among default tabular foundation models on TabArena (self-reported). This page tests it on the two MoCA score tasks of Aim 2, with the protocol of [[results-aim2-explore]]: the same subjects, outer folds, metrics and permutation seeds. **This analysis is exploratory and post hoc.** It was planned after the Aim 2 and explore results were known (user request, 2026-11-29). Code: `scripts/aim2_tfm.py` with the adapter `scripts/tfm_models/tabfm.py` ([[impl-aim2-explore]]). Hub of all TFMs: [[results-aim2-tfm]]. All numbers are aggregate. Part of [[results-overview]].

## Model and settings
- **package**: tabfm
- **version**: 1.0.1
- **code**: PyPI wheel tabfm 1.0.1 (github.com/google-research/tabfm, Apache-2.0; GitHub main dc64ff2 is newer)
- **checkpoint**: google/tabfm-1.0.0-pytorch (subfolder regression, revision 77cb9cc1b4fd3a9c77fbb9552c218200bb4dab83)
- **license**: weights: TabFM Non-Commercial License v1.0 (non-commercial use only); code: Apache-2.0
- **estimator**: tabfm.TabFMRegressor
- **n_estimators**: 2
- **n_estimators_reason**: default 32 lowered for runtime: shared GPU (6 concurrent runs), target about 5 h per task with --jobs 1 and 200 shuffles
- **batch_size**: 2
- **dtype**: bfloat16 (default of tabfm_v1_0_0_pytorch.load); float16 gives NaN
- **random_state**: seed of the harness (0); library default is 42
- **non_default**: n_estimators, batch_size = n_estimators, random_state = 0; the main process moves the model to the CPU after each predict()
- **inference**: local only (no BigQuery / cloud API)
- **run**: Python 3.11.18, torch 2.6.0+cu124, GPU Quadro RTX 5000, device cuda, 1 permutation worker(s), seed 0.
- **runtime** (6 models shared one GPU): `current_reg` 6.7 h, `moca6m` 1.7 h.
- **The ensemble size is 2, not the default 32.** The GPU was shared with 5 other runs and was full, and 200 permutations with 32 members would take days. These results therefore probably understate TabFM.
- Weights: TabFM Non-Commercial License v1.0, local inference only (no BigQuery, no cloud API).
- Workers: `current_reg` ran with 1 permutation worker (6.7 h, GPU memory). `moca6m` ran later, in parallel, with 2 workers when the GPU had free memory. The worker count does not change the results (the same seeds and settings).
- No fine-tuning and no hyperparameter search: the library defaults with a fixed seed. Every PCA and target standardisation is fitted inside the training part of each fold.

## Task `current_reg` (1-month MoCA score, 71 subjects, 29 impaired)
200 within-site shuffles, whole pipeline refitted. Sorted by MAE.

| Features | MAE | R² | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (model) | maxT p (all) | maxT p (brain-only) |
|---|---|---|---|---|---|---|---|---|---|---|
| `fhnn_tan` | 2.78 | 0.09 | 0.563 [0.45, 0.68] | 0.647 [0.51, 0.77] | 0.48 | 0.64 | 0.134 | 0.438 | 0.930 | 0.930 |
| `pca20_edges_alpha` | 2.86 | 0.02 | 0.581 [0.47, 0.69] | 0.632 [0.50, 0.77] | 0.45 | 0.71 | 0.045 | 0.343 | 0.836 | 0.836 |
| `subnet_alpha` | 2.89 | 0.02 | 0.617 [0.51, 0.72] | 0.669 [0.54, 0.79] | 0.76 | 0.48 | 0.090 | 0.174 | 0.627 | 0.627 |
| `graph_alpha` | 2.92 | 0.00 | 0.600 [0.49, 0.71] | 0.656 [0.52, 0.78] | 0.72 | 0.48 | 0.050 | 0.239 | 0.741 | 0.741 |
| `subnet_ab` | 3.07 | -0.10 | 0.543 [0.43, 0.65] | 0.558 [0.42, 0.69] | 0.59 | 0.50 | 0.284 | 0.587 | 0.980 | 0.980 |

### Comparison with the current results
Each input next to the best explore model (by MAE) on the same input. `pca20_edges_alpha` is compared with the models on the raw `edges_alpha`.

| Input | This TFM: MAE / R² / BA / AUC | Best explore model on this input | Its MAE / R² / BA / AUC |
|---|---|---|---|
| `fhnn_tan` | 2.78 / 0.09 / 0.563 / 0.647 | `fhnn_tan + lr` (base) | 2.90 / 0.03 / 0.510 / 0.550 |
| `pca20_edges_alpha` | 2.86 / 0.02 / 0.581 / 0.632 | `edges_alpha + lr` (base) | 2.89 / 0.02 / 0.609 / 0.592 |
| `subnet_alpha` | 2.89 / 0.02 / 0.617 / 0.669 | `subnet_alpha + hgb` (new) | 2.71 / 0.03 / 0.597 / 0.649 |
| `graph_alpha` | 2.92 / 0.00 / 0.600 / 0.656 | `graph_alpha + et` (new) | 2.81 / 0.08 / 0.679 / 0.689 |
| `subnet_ab` | 3.07 / -0.10 / 0.543 / 0.558 | `subnet_ab + lr` (base) | 2.93 / 0.01 / 0.573 / 0.608 |
| **Best brain-only explore model** |  | `subnet_alpha + hgb` (new) | 2.71 / 0.03 / 0.597 / 0.649 |

- Best MAE of this TFM: `fhnn_tan`, MAE 2.78, R² 0.09. Best brain-only explore model: `subnet_alpha + hgb`, MAE 2.71, R² 0.03. Difference +0.07 MoCA points.
- The difference is smaller than about 0.15 MoCA points, so it is within noise for 52–71 subjects.
- Lowest brain-only max-T p of this TFM: 0.627. No feature set passes 0.05.

## Task `moca6m` (6-month MoCA score, 52 subjects, 16 impaired)
200 within-site shuffles, whole pipeline refitted. Sorted by MAE.

| Features | MAE | R² | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (model) | maxT p (all) | maxT p (brain-only) |
|---|---|---|---|---|---|---|---|---|---|---|
| `fhnn_tan` | 2.67 | 0.04 | 0.569 [0.46, 0.69] | 0.646 [0.48, 0.81] | 0.25 | 0.89 | 0.144 | 0.468 | 0.960 | 0.960 |
| `pca20_edges_alpha` | 2.73 | 0.04 | 0.535 [0.46, 0.63] | 0.599 [0.43, 0.77] | 0.12 | 0.94 | 0.144 | 0.677 | 0.990 | 0.990 |
| `subnet_ab` | 2.87 | -0.02 | 0.510 [0.40, 0.63] | 0.488 [0.31, 0.66] | 0.19 | 0.83 | 0.428 | 0.816 | 0.995 | 0.995 |
| `graph_alpha` | 2.94 | -0.12 | 0.573 [0.45, 0.70] | 0.604 [0.44, 0.77] | 0.31 | 0.83 | 0.179 | 0.433 | 0.955 | 0.955 |
| `subnet_alpha` | 2.94 | -0.03 | 0.469 [0.35, 0.59] | 0.462 [0.29, 0.64] | 0.19 | 0.75 | 0.662 | 0.970 | 1.000 | 1.000 |

### Comparison with the current results
Each input next to the best explore model (by MAE) on the same input. `pca20_edges_alpha` is compared with the models on the raw `edges_alpha`.

| Input | This TFM: MAE / R² / BA / AUC | Best explore model on this input | Its MAE / R² / BA / AUC |
|---|---|---|---|
| `fhnn_tan` | 2.67 / 0.04 / 0.569 / 0.646 | `fhnn_tan + pls` (new) | 2.78 / -0.14 / 0.635 / 0.623 |
| `pca20_edges_alpha` | 2.73 / 0.04 / 0.535 / 0.599 | `edges_alpha + bayes` (extra) | 2.91 / -0.10 / 0.622 / 0.684 |
| `subnet_ab` | 2.87 / -0.02 / 0.510 / 0.488 | `subnet_ab + lr` (base) | 3.17 / -0.15 / 0.472 / 0.429 |
| `graph_alpha` | 2.94 / -0.12 / 0.573 / 0.604 | `graph_alpha + kridge` (extra) | 2.73 / 0.01 / 0.583 / 0.644 |
| `subnet_alpha` | 2.94 / -0.03 / 0.469 / 0.462 | `subnet_alpha + gp` (new) | 2.62 / 0.01 / 0.573 / 0.627 |
| **Best brain-only explore model** |  | `subnet_alpha + gp` (new) | 2.62 / 0.01 / 0.573 / 0.627 |
| *Reference: linear regression on the 1-month MoCA* |  |  | 2.12 / 0.39 / 0.806 / 0.843 |
| *FHNN pre-specified M4 (Holm p 0.048)* |  |  | 2.82 / -0.06 / 0.681 / 0.691 |
| *FHNN pre-specified M3* |  |  | 2.68 / 0.01 / 0.458 / 0.566 |
| *FHNN nested M1* |  |  | 2.63 / 0.07 / 0.618 / 0.684 |

- Best MAE of this TFM: `fhnn_tan`, MAE 2.67, R² 0.04. Best brain-only explore model: `subnet_alpha + gp`, MAE 2.62, R² 0.01. Difference +0.05 MoCA points.
- The difference is smaller than about 0.15 MoCA points, so it is within noise for 52–71 subjects.
- Lowest brain-only max-T p of this TFM: 0.955. No feature set passes 0.05.
- The 1-month MoCA alone gives MAE 2.12 and R² 0.39. No brain-only model reaches it.

## How to read this page
- **MAE** in MoCA points. **R²** = 0 means no better than the training mean. **BA**: a predicted score < 25.5 is called impaired (chance 0.50). **AUC** of minus the predicted score.
- **maxT p (model)** corrects over the 5 feature sets of this model. **maxT p (all)** corrects over every model of the task: the explore families `base`, `new`, `extra` and every TFM. **maxT p (brain-only)** is the same without the `resid` models, which use the 1-month MoCA. Use the brain-only value for a brain-only claim. The p values test BA, not MAE.
- Joined null files: base, new, extra, tfm_tabpfn, tfm_tabicl, tfm_mitra, tfm_tabdpt, tfm_limix, tfm_tabfm (`current_reg`); base, new, extra, tfm_tabpfn, tfm_tabicl, tfm_mitra, tfm_tabdpt, tfm_limix, tfm_tabfm (`moca6m`).

## Related
- [[results-aim2-tfm]] · [[results-aim2-explore]] · [[impl-aim2-explore]] · [[results-aim2-alpha]] · [[results-overview]]
