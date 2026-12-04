---
title: "Results: Aim 2 Tabular Foundation Model — TabICL v2 (INRIA, soda-inria)"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, aim2, moca, exploratory, tabular-foundation-model, tabicl, maxT]
updated: 2026-11-29
---

# Results: Aim 2 TFM — TabICL v2 (INRIA, soda-inria)

A tabular in-context-learning transformer. Its authors report the best TabArena rank among open tabular foundation models (self-reported). This page tests it on the two MoCA score tasks of Aim 2, with the protocol of [[results-aim2-explore]]: the same subjects, outer folds, metrics and permutation seeds. **This analysis is exploratory and post hoc.** It was planned after the Aim 2 and explore results were known (user request, 2026-11-29). Code: `scripts/aim2_tfm.py` with the adapter `scripts/tfm_models/tabicl.py` ([[impl-aim2-explore]]). Hub of all TFMs: [[results-aim2-tfm]]. All numbers are aggregate. Part of [[results-overview]].

## Model and settings
- **package**: tabicl
- **version**: 2.2.0
- **model**: TabICL v2 regressor (TabICLRegressor)
- **checkpoint**: hf://jingang/TabICL/tabicl-regressor-v2-20260212.ckpt
- **license**: BSD-3-Clause (code and checkpoint, soda-inria/tabicl)
- **n_estimators**: 8
- **settings**: library defaults; random_state=seed; device from --device; weights cached once per process
- **run**: Python 3.11.18, torch 2.6.0+cu124, GPU Quadro RTX 5000, device cuda, 2 permutation worker(s), seed 0.
- **runtime** (6 models shared one GPU): `current_reg` 1.8 h, `moca6m` 1.2 h.
- The checkpoint is the package default from the official Hugging Face repo `jingang/TabICL`. It is not gated.
- No fine-tuning and no hyperparameter search: the library defaults with a fixed seed. Every PCA and target standardisation is fitted inside the training part of each fold.

## Task `current_reg` (1-month MoCA score, 71 subjects, 29 impaired)
200 within-site shuffles, whole pipeline refitted. Sorted by MAE.

| Features | MAE | R² | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (model) | maxT p (all) | maxT p (brain-only) |
|---|---|---|---|---|---|---|---|---|---|---|
| `pca20_edges_alpha` | 2.69 | 0.13 | 0.580 [0.46, 0.70] | 0.704 [0.57, 0.82] | 0.52 | 0.64 | 0.114 | 0.403 | 0.846 | 0.846 |
| `graph_alpha` | 2.80 | 0.07 | 0.638 [0.52, 0.75] | 0.697 [0.56, 0.82] | 0.59 | 0.69 | 0.030 | 0.090 | 0.413 | 0.413 |
| `subnet_ab` | 3.13 | -0.19 | 0.584 [0.47, 0.69] | 0.571 [0.43, 0.70] | 0.62 | 0.55 | 0.149 | 0.383 | 0.826 | 0.826 |
| `subnet_alpha` | 3.17 | -0.18 | 0.538 [0.42, 0.66] | 0.593 [0.46, 0.72] | 0.55 | 0.52 | 0.363 | 0.706 | 0.985 | 0.985 |
| `fhnn_tan` | 3.19 | -0.12 | 0.559 [0.45, 0.67] | 0.602 [0.47, 0.73] | 0.69 | 0.43 | 0.219 | 0.572 | 0.940 | 0.940 |

### Comparison with the current results
Each input next to the best explore model (by MAE) on the same input. `pca20_edges_alpha` is compared with the models on the raw `edges_alpha`.

| Input | This TFM: MAE / R² / BA / AUC | Best explore model on this input | Its MAE / R² / BA / AUC |
|---|---|---|---|
| `pca20_edges_alpha` | 2.69 / 0.13 / 0.580 / 0.704 | `edges_alpha + lr` (base) | 2.89 / 0.02 / 0.609 / 0.592 |
| `graph_alpha` | 2.80 / 0.07 / 0.638 / 0.697 | `graph_alpha + et` (new) | 2.81 / 0.08 / 0.679 / 0.689 |
| `subnet_ab` | 3.13 / -0.19 / 0.584 / 0.571 | `subnet_ab + lr` (base) | 2.93 / 0.01 / 0.573 / 0.608 |
| `subnet_alpha` | 3.17 / -0.18 / 0.538 / 0.593 | `subnet_alpha + hgb` (new) | 2.71 / 0.03 / 0.597 / 0.649 |
| `fhnn_tan` | 3.19 / -0.12 / 0.559 / 0.602 | `fhnn_tan + lr` (base) | 2.90 / 0.03 / 0.510 / 0.550 |
| **Best brain-only explore model** |  | `subnet_alpha + hgb` (new) | 2.71 / 0.03 / 0.597 / 0.649 |

- Best MAE of this TFM: `pca20_edges_alpha`, MAE 2.69, R² 0.13. Best brain-only explore model: `subnet_alpha + hgb`, MAE 2.71, R² 0.03. Difference -0.02 MoCA points.
- The difference is smaller than about 0.15 MoCA points, so it is within noise for 52–71 subjects.
- Lowest brain-only max-T p of this TFM: 0.413. No feature set passes 0.05.

## Task `moca6m` (6-month MoCA score, 52 subjects, 16 impaired)
200 within-site shuffles, whole pipeline refitted. Sorted by MAE.

| Features | MAE | R² | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (model) | maxT p (all) | maxT p (brain-only) |
|---|---|---|---|---|---|---|---|---|---|---|
| `pca20_edges_alpha` | 2.70 | -0.08 | 0.528 [0.41, 0.65] | 0.630 [0.46, 0.78] | 0.25 | 0.81 | 0.383 | 0.846 | 0.995 | 0.995 |
| `subnet_alpha` | 2.85 | -0.05 | 0.490 [0.35, 0.63] | 0.575 [0.39, 0.74] | 0.31 | 0.67 | 0.617 | 0.945 | 1.000 | 1.000 |
| `graph_alpha` | 3.01 | -0.25 | 0.622 [0.49, 0.76] | 0.665 [0.49, 0.82] | 0.44 | 0.81 | 0.114 | 0.318 | 0.731 | 0.726 |
| `subnet_ab` | 3.04 | -0.09 | 0.490 [0.35, 0.62] | 0.495 [0.32, 0.67] | 0.31 | 0.67 | 0.647 | 0.945 | 1.000 | 1.000 |
| `fhnn_tan` | 3.26 | -0.17 | 0.646 [0.51, 0.78] | 0.595 [0.41, 0.77] | 0.62 | 0.67 | 0.040 | 0.189 | 0.527 | 0.522 |

### Comparison with the current results
Each input next to the best explore model (by MAE) on the same input. `pca20_edges_alpha` is compared with the models on the raw `edges_alpha`.

| Input | This TFM: MAE / R² / BA / AUC | Best explore model on this input | Its MAE / R² / BA / AUC |
|---|---|---|---|
| `pca20_edges_alpha` | 2.70 / -0.08 / 0.528 / 0.630 | `edges_alpha + bayes` (extra) | 2.91 / -0.10 / 0.622 / 0.684 |
| `subnet_alpha` | 2.85 / -0.05 / 0.490 / 0.575 | `subnet_alpha + gp` (new) | 2.62 / 0.01 / 0.573 / 0.627 |
| `graph_alpha` | 3.01 / -0.25 / 0.622 / 0.665 | `graph_alpha + kridge` (extra) | 2.73 / 0.01 / 0.583 / 0.644 |
| `subnet_ab` | 3.04 / -0.09 / 0.490 / 0.495 | `subnet_ab + lr` (base) | 3.17 / -0.15 / 0.472 / 0.429 |
| `fhnn_tan` | 3.26 / -0.17 / 0.646 / 0.595 | `fhnn_tan + pls` (new) | 2.78 / -0.14 / 0.635 / 0.623 |
| **Best brain-only explore model** |  | `subnet_alpha + gp` (new) | 2.62 / 0.01 / 0.573 / 0.627 |
| *Reference: linear regression on the 1-month MoCA* |  |  | 2.12 / 0.39 / 0.806 / 0.843 |
| *FHNN pre-specified M4 (Holm p 0.048)* |  |  | 2.82 / -0.06 / 0.681 / 0.691 |
| *FHNN pre-specified M3* |  |  | 2.68 / 0.01 / 0.458 / 0.566 |
| *FHNN nested M1* |  |  | 2.63 / 0.07 / 0.618 / 0.684 |

- Best MAE of this TFM: `pca20_edges_alpha`, MAE 2.70, R² -0.08. Best brain-only explore model: `subnet_alpha + gp`, MAE 2.62, R² 0.01. Difference +0.08 MoCA points.
- The difference is smaller than about 0.15 MoCA points, so it is within noise for 52–71 subjects.
- Lowest brain-only max-T p of this TFM: 0.522. No feature set passes 0.05.
- The 1-month MoCA alone gives MAE 2.12 and R² 0.39. No brain-only model reaches it.

## How to read this page
- **MAE** in MoCA points. **R²** = 0 means no better than the training mean. **BA**: a predicted score < 25.5 is called impaired (chance 0.50). **AUC** of minus the predicted score.
- **maxT p (model)** corrects over the 5 feature sets of this model. **maxT p (all)** corrects over every model of the task: the explore families `base`, `new`, `extra` and every TFM. **maxT p (brain-only)** is the same without the `resid` models, which use the 1-month MoCA. Use the brain-only value for a brain-only claim. The p values test BA, not MAE.
- Joined null files: base, new, extra, tfm_tabpfn, tfm_tabicl, tfm_mitra, tfm_tabdpt, tfm_limix, tfm_tabfm (`current_reg`); base, new, extra, tfm_tabpfn, tfm_tabicl, tfm_mitra, tfm_tabdpt, tfm_limix, tfm_tabfm (`moca6m`).

## Related
- [[results-aim2-tfm]] · [[results-aim2-explore]] · [[impl-aim2-explore]] · [[results-aim2-alpha]] · [[results-overview]]
