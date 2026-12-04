---
title: "Results: Aim 2 Tabular Foundation Model — TabPFN v2 (Prior Labs)"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, aim2, moca, exploratory, tabular-foundation-model, tabpfn, maxT]
updated: 2026-11-29
---

# Results: Aim 2 TFM — TabPFN v2 (Prior Labs)

A transformer pretrained on synthetic tabular tasks (prior-data fitted network). It predicts by in-context learning: the training rows are its context, and one forward pass gives the predictions. This page tests it on the two MoCA score tasks of Aim 2, with the protocol of [[results-aim2-explore]]: the same subjects, outer folds, metrics and permutation seeds. **This analysis is exploratory and post hoc.** It was planned after the Aim 2 and explore results were known (user request, 2026-11-29). Code: `scripts/aim2_tfm.py` with the adapter `scripts/tfm_models/tabpfn.py` ([[impl-aim2-explore]]). Hub of all TFMs: [[results-aim2-tfm]]. All numbers are aggregate. Part of [[results-overview]].

## Model and settings
- **package**: tabpfn
- **version**: 10.3.0
- **class**: tabpfn.TabPFNRegressor (local inference)
- **checkpoint**: Prior-Labs/TabPFN-v2-reg (tabpfn-v2-regressor.ckpt, HF revision 02a4470, not gated)
- **model_version**: v2 (TabPFNRegressor.create_default_for_version(ModelVersion.V2))
- **license**: weights: Prior Labs License 1.1 (priorlabs-1-1, Apache 2.0 with an attribution requirement); package: Apache-2.0
- **n_estimators**: auto (library default; resolves to 8 for these feature sets)
- **non_default**: model version v2 instead of the gated package default; random_state=seed; device from harness; TABPFN_MODEL_CACHE_SIZE=1 (built-model cache, no effect on predictions)
- **cloud_api**: False
- **run**: Python 3.11.18, torch 2.6.0+cu124, GPU Quadro RTX 5000, device cuda, 2 permutation worker(s), seed 0.
- **runtime** (6 models shared one GPU): `current_reg` 1.8 h, `moca6m` 1.3 h.
- The package default checkpoints (TabPFN 2.5, 2.6, 3, 3.5) are gated and need a license acceptance on Hugging Face. This machine has no token, so the run uses the ungated v2 regression checkpoint.
- Local inference only. The cloud client `tabpfn-client` was not installed or used.
- No fine-tuning and no hyperparameter search: the library defaults with a fixed seed. Every PCA and target standardisation is fitted inside the training part of each fold.

## Task `current_reg` (1-month MoCA score, 71 subjects, 29 impaired)
200 within-site shuffles, whole pipeline refitted. Sorted by MAE.

| Features | MAE | R² | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (model) | maxT p (all) | maxT p (brain-only) |
|---|---|---|---|---|---|---|---|---|---|---|
| `graph_alpha` | 2.81 | -0.03 | 0.517 [0.50, 0.55] | 0.622 [0.49, 0.75] | 0.03 | 1.00 | 0.194 | 0.512 | 1.000 | 1.000 |
| `pca20_edges_alpha` | 2.82 | -0.01 | 0.534 [0.50, 0.59] | 0.617 [0.48, 0.75] | 0.07 | 1.00 | 0.065 | 0.373 | 0.985 | 0.985 |
| `fhnn_tan` | 2.83 | -0.00 | 0.516 [0.45, 0.58] | 0.560 [0.43, 0.70] | 0.10 | 0.93 | 0.204 | 0.542 | 1.000 | 1.000 |
| `subnet_alpha` | 2.91 | -0.06 | 0.589 [0.48, 0.69] | 0.653 [0.52, 0.78] | 0.34 | 0.83 | 0.040 | 0.090 | 0.806 | 0.806 |
| `subnet_ab` | 2.94 | -0.10 | 0.533 [0.46, 0.61] | 0.629 [0.49, 0.76] | 0.14 | 0.93 | 0.164 | 0.393 | 0.985 | 0.985 |

### Comparison with the current results
Each input next to the best explore model (by MAE) on the same input. `pca20_edges_alpha` is compared with the models on the raw `edges_alpha`.

| Input | This TFM: MAE / R² / BA / AUC | Best explore model on this input | Its MAE / R² / BA / AUC |
|---|---|---|---|
| `graph_alpha` | 2.81 / -0.03 / 0.517 / 0.622 | `graph_alpha + et` (new) | 2.81 / 0.08 / 0.679 / 0.689 |
| `pca20_edges_alpha` | 2.82 / -0.01 / 0.534 / 0.617 | `edges_alpha + lr` (base) | 2.89 / 0.02 / 0.609 / 0.592 |
| `fhnn_tan` | 2.83 / -0.00 / 0.516 / 0.560 | `fhnn_tan + lr` (base) | 2.90 / 0.03 / 0.510 / 0.550 |
| `subnet_alpha` | 2.91 / -0.06 / 0.589 / 0.653 | `subnet_alpha + hgb` (new) | 2.71 / 0.03 / 0.597 / 0.649 |
| `subnet_ab` | 2.94 / -0.10 / 0.533 / 0.629 | `subnet_ab + lr` (base) | 2.93 / 0.01 / 0.573 / 0.608 |
| **Best brain-only explore model** |  | `subnet_alpha + hgb` (new) | 2.71 / 0.03 / 0.597 / 0.649 |

- Best MAE of this TFM: `graph_alpha`, MAE 2.81, R² -0.03. Best brain-only explore model: `subnet_alpha + hgb`, MAE 2.71, R² 0.03. Difference +0.10 MoCA points.
- The difference is smaller than about 0.15 MoCA points, so it is within noise for 52–71 subjects.
- Lowest brain-only max-T p of this TFM: 0.806. No feature set passes 0.05.

## Task `moca6m` (6-month MoCA score, 52 subjects, 16 impaired)
200 within-site shuffles, whole pipeline refitted. Sorted by MAE.

| Features | MAE | R² | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (model) | maxT p (all) | maxT p (brain-only) |
|---|---|---|---|---|---|---|---|---|---|---|
| `fhnn_tan` | 2.74 | -0.06 | 0.517 [0.46, 0.59] | 0.637 [0.48, 0.80] | 0.06 | 0.97 | 0.328 | 0.652 | 0.995 | 0.995 |
| `subnet_ab` | 2.75 | -0.04 | 0.549 [0.47, 0.64] | 0.490 [0.32, 0.66] | 0.12 | 0.97 | 0.139 | 0.403 | 0.985 | 0.985 |
| `subnet_alpha` | 2.79 | -0.00 | 0.476 [0.40, 0.56] | 0.582 [0.40, 0.75] | 0.06 | 0.89 | 0.667 | 0.985 | 1.000 | 1.000 |
| `pca20_edges_alpha` | 2.82 | -0.07 | 0.517 [0.46, 0.59] | 0.566 [0.40, 0.72] | 0.06 | 0.97 | 0.164 | 0.652 | 0.995 | 0.995 |
| `graph_alpha` | 2.85 | -0.13 | 0.538 [0.43, 0.65] | 0.674 [0.50, 0.83] | 0.19 | 0.89 | 0.189 | 0.453 | 0.985 | 0.985 |

### Comparison with the current results
Each input next to the best explore model (by MAE) on the same input. `pca20_edges_alpha` is compared with the models on the raw `edges_alpha`.

| Input | This TFM: MAE / R² / BA / AUC | Best explore model on this input | Its MAE / R² / BA / AUC |
|---|---|---|---|
| `fhnn_tan` | 2.74 / -0.06 / 0.517 / 0.637 | `fhnn_tan + pls` (new) | 2.78 / -0.14 / 0.635 / 0.623 |
| `subnet_ab` | 2.75 / -0.04 / 0.549 / 0.490 | `subnet_ab + lr` (base) | 3.17 / -0.15 / 0.472 / 0.429 |
| `subnet_alpha` | 2.79 / -0.00 / 0.476 / 0.582 | `subnet_alpha + gp` (new) | 2.62 / 0.01 / 0.573 / 0.627 |
| `pca20_edges_alpha` | 2.82 / -0.07 / 0.517 / 0.566 | `edges_alpha + bayes` (extra) | 2.91 / -0.10 / 0.622 / 0.684 |
| `graph_alpha` | 2.85 / -0.13 / 0.538 / 0.674 | `graph_alpha + kridge` (extra) | 2.73 / 0.01 / 0.583 / 0.644 |
| **Best brain-only explore model** |  | `subnet_alpha + gp` (new) | 2.62 / 0.01 / 0.573 / 0.627 |
| *Reference: linear regression on the 1-month MoCA* |  |  | 2.12 / 0.39 / 0.806 / 0.843 |
| *FHNN pre-specified M4 (Holm p 0.048)* |  |  | 2.82 / -0.06 / 0.681 / 0.691 |
| *FHNN pre-specified M3* |  |  | 2.68 / 0.01 / 0.458 / 0.566 |
| *FHNN nested M1* |  |  | 2.63 / 0.07 / 0.618 / 0.684 |

- Best MAE of this TFM: `fhnn_tan`, MAE 2.74, R² -0.06. Best brain-only explore model: `subnet_alpha + gp`, MAE 2.62, R² 0.01. Difference +0.12 MoCA points.
- The difference is smaller than about 0.15 MoCA points, so it is within noise for 52–71 subjects.
- Lowest brain-only max-T p of this TFM: 0.985. No feature set passes 0.05.
- The 1-month MoCA alone gives MAE 2.12 and R² 0.39. No brain-only model reaches it.

## How to read this page
- **MAE** in MoCA points. **R²** = 0 means no better than the training mean. **BA**: a predicted score < 25.5 is called impaired (chance 0.50). **AUC** of minus the predicted score.
- **maxT p (model)** corrects over the 5 feature sets of this model. **maxT p (all)** corrects over every model of the task: the explore families `base`, `new`, `extra` and every TFM. **maxT p (brain-only)** is the same without the `resid` models, which use the 1-month MoCA. Use the brain-only value for a brain-only claim. The p values test BA, not MAE.
- Joined null files: base, new, extra, tfm_tabpfn, tfm_tabicl, tfm_mitra, tfm_tabdpt, tfm_limix, tfm_tabfm (`current_reg`); base, new, extra, tfm_tabpfn, tfm_tabicl, tfm_mitra, tfm_tabdpt, tfm_limix, tfm_tabfm (`moca6m`).

## Related
- [[results-aim2-tfm]] · [[results-aim2-explore]] · [[impl-aim2-explore]] · [[results-aim2-alpha]] · [[results-overview]]
