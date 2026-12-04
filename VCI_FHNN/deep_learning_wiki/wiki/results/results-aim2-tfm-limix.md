---
title: "Results: Aim 2 Tabular Foundation Model — LimiX-1_16M (Stable AI / Tsinghua)"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, aim2, moca, exploratory, tabular-foundation-model, limix, maxT]
updated: 2026-11-29
---

# Results: Aim 2 TFM — LimiX-1_16M (Stable AI / Tsinghua)

A 16 M-parameter tabular foundation model for classification, regression and imputation. This page tests it on the two MoCA score tasks of Aim 2, with the protocol of [[results-aim2-explore]]: the same subjects, outer folds, metrics and permutation seeds. **This analysis is exploratory and post hoc.** It was planned after the Aim 2 and explore results were known (user request, 2026-11-29). Code: `scripts/aim2_tfm.py` with the adapter `scripts/tfm_models/limix.py` ([[impl-aim2-explore]]). Hub of all TFMs: [[results-aim2-tfm]]. All numbers are aggregate. Part of [[results-overview]].

## Model and settings
- **package**: LimiX (ldm-limix 2.0.0 source, github.com/limix-ldm-ai/LimiX, v1_0 inference path)
- **code_commit**: 2fb28fb727859f3f3e558e6632c068491e9097b8
- **checkpoint**: stable-ai/LimiX-1_16M/LimiX-1_16M.ckpt @ 3a7c18ac7876fa0f4418cc077abc12630c4fefbf
- **checkpoint_sha256**: 0862b8aacc4669ead009ad418c83d33c143396b7aeec069e7d0d667aa70a168a
- **license**: Stable AI Technology Co., Ltd. License v1.0 (Apache-2.0 derived, plus Section 10 attribution and model-naming terms; HF card license_name limix-1-16m-license-v1.0). Internal research use does not trigger Section 10.
- **config**: ldm_limix/config/reg_default_noretrieval.json (no retrieval, 8 ensemble members)
- **settings**: LimiXPredictor defaults: mix_precision=True, outlier_remove_std=12, softmax_temperature=0.9, regression_decoder_type set by the checkpoint, seed=0 (harness SEED), task_type='Regression'
- **non_default**: triton stub + plain-PyTorch RMSNorm (same math as the triton kernel); torch SDPA attention (no flash-attn); disk-cache folder creation disabled; Python 3.11 / torch 2.6.0+cu124 instead of the recommended 3.12 / 2.9.1; checkpoint = 2026 re-release LimiX-1_16M (see docstring)
- **target**: the harness passes a standardised y; LimiX v1_0 regression predicts on the y scale it is given
- **speed**: ensemble size kept at the default 8. The Yeo-Johnson lambda search of the 4 power members (about 2/3 of the time) is memoised by exact column bytes; outputs are bit-identical (checked). Timing check (current_reg, 4 shuffles, 2 jobs, shared GPU): 124 s for the 5 feature sets, about 1 min per warm shuffle and worker, so about 1.5-2 h per task with 200 shuffles; no need to lower the ensemble size
- **run**: Python 3.11.18, torch 2.6.0+cu124, GPU Quadro RTX 5000, device cuda, 2 permutation worker(s), seed 0.
- **runtime** (6 models shared one GPU): `current_reg` 1.9 h, `moca6m` 1.2 h.
- The code is the official GitHub clone (not pip-installed: its package needs Python 3.12 and torch 2.9). It runs on Python 3.11 and torch 2.6 with small Windows work-arounds: a stub for the Triton import, plain-PyTorch attention, and no disk-cache folder. The math is unchanged.
- The checkpoint is the 2026 re-release `LimiX-1_16M`. The current loader rejects the 2025 file `LimiX-16M` (old config).
- Regression config without retrieval, 8 ensemble members. To save time, the adapter caches the Yeo-Johnson power-transform parameters of each feature column. The check gave identical predictions.
- No fine-tuning and no hyperparameter search: the library defaults with a fixed seed. Every PCA and target standardisation is fitted inside the training part of each fold.

## Task `current_reg` (1-month MoCA score, 71 subjects, 29 impaired)
200 within-site shuffles, whole pipeline refitted. Sorted by MAE.

| Features | MAE | R² | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (model) | maxT p (all) | maxT p (brain-only) |
|---|---|---|---|---|---|---|---|---|---|---|
| `pca20_edges_alpha` | 2.78 | 0.01 | 0.617 [0.51, 0.73] | 0.671 [0.54, 0.80] | 0.45 | 0.79 | 0.030 | 0.144 | 0.627 | 0.627 |
| `subnet_alpha` | 2.82 | -0.04 | 0.580 [0.46, 0.70] | 0.663 [0.53, 0.79] | 0.52 | 0.64 | 0.119 | 0.368 | 0.846 | 0.846 |
| `graph_alpha` | 2.92 | -0.02 | 0.644 [0.53, 0.75] | 0.635 [0.50, 0.77] | 0.62 | 0.67 | 0.025 | 0.065 | 0.378 | 0.378 |
| `fhnn_tan` | 2.92 | -0.00 | 0.516 [0.40, 0.63] | 0.585 [0.45, 0.72] | 0.41 | 0.62 | 0.368 | 0.761 | 1.000 | 1.000 |
| `subnet_ab` | 2.96 | -0.10 | 0.638 [0.52, 0.75] | 0.666 [0.54, 0.79] | 0.59 | 0.69 | 0.035 | 0.095 | 0.413 | 0.413 |

### Comparison with the current results
Each input next to the best explore model (by MAE) on the same input. `pca20_edges_alpha` is compared with the models on the raw `edges_alpha`.

| Input | This TFM: MAE / R² / BA / AUC | Best explore model on this input | Its MAE / R² / BA / AUC |
|---|---|---|---|
| `pca20_edges_alpha` | 2.78 / 0.01 / 0.617 / 0.671 | `edges_alpha + lr` (base) | 2.89 / 0.02 / 0.609 / 0.592 |
| `subnet_alpha` | 2.82 / -0.04 / 0.580 / 0.663 | `subnet_alpha + hgb` (new) | 2.71 / 0.03 / 0.597 / 0.649 |
| `graph_alpha` | 2.92 / -0.02 / 0.644 / 0.635 | `graph_alpha + et` (new) | 2.81 / 0.08 / 0.679 / 0.689 |
| `fhnn_tan` | 2.92 / -0.00 / 0.516 / 0.585 | `fhnn_tan + lr` (base) | 2.90 / 0.03 / 0.510 / 0.550 |
| `subnet_ab` | 2.96 / -0.10 / 0.638 / 0.666 | `subnet_ab + lr` (base) | 2.93 / 0.01 / 0.573 / 0.608 |
| **Best brain-only explore model** |  | `subnet_alpha + hgb` (new) | 2.71 / 0.03 / 0.597 / 0.649 |

- Best MAE of this TFM: `pca20_edges_alpha`, MAE 2.78, R² 0.01. Best brain-only explore model: `subnet_alpha + hgb`, MAE 2.71, R² 0.03. Difference +0.06 MoCA points.
- The difference is smaller than about 0.15 MoCA points, so it is within noise for 52–71 subjects.
- Lowest brain-only max-T p of this TFM: 0.378. No feature set passes 0.05.

## Task `moca6m` (6-month MoCA score, 52 subjects, 16 impaired)
200 within-site shuffles, whole pipeline refitted. Sorted by MAE.

| Features | MAE | R² | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (model) | maxT p (all) | maxT p (brain-only) |
|---|---|---|---|---|---|---|---|---|---|---|
| `subnet_alpha` | 2.59 | 0.04 | 0.538 [0.44, 0.65] | 0.592 [0.41, 0.76] | 0.19 | 0.89 | 0.308 | 0.617 | 0.985 | 0.985 |
| `fhnn_tan` | 2.65 | 0.08 | 0.597 [0.49, 0.72] | 0.677 [0.51, 0.84] | 0.25 | 0.94 | 0.065 | 0.239 | 0.836 | 0.831 |
| `pca20_edges_alpha` | 2.71 | -0.00 | 0.549 [0.47, 0.64] | 0.594 [0.41, 0.76] | 0.12 | 0.97 | 0.080 | 0.572 | 0.985 | 0.985 |
| `graph_alpha` | 2.75 | 0.01 | 0.583 [0.48, 0.70] | 0.622 [0.46, 0.77] | 0.25 | 0.92 | 0.154 | 0.333 | 0.910 | 0.900 |
| `subnet_ab` | 2.80 | -0.04 | 0.538 [0.43, 0.65] | 0.457 [0.28, 0.64] | 0.19 | 0.89 | 0.299 | 0.617 | 0.985 | 0.985 |

### Comparison with the current results
Each input next to the best explore model (by MAE) on the same input. `pca20_edges_alpha` is compared with the models on the raw `edges_alpha`.

| Input | This TFM: MAE / R² / BA / AUC | Best explore model on this input | Its MAE / R² / BA / AUC |
|---|---|---|---|
| `subnet_alpha` | 2.59 / 0.04 / 0.538 / 0.592 | `subnet_alpha + gp` (new) | 2.62 / 0.01 / 0.573 / 0.627 |
| `fhnn_tan` | 2.65 / 0.08 / 0.597 / 0.677 | `fhnn_tan + pls` (new) | 2.78 / -0.14 / 0.635 / 0.623 |
| `pca20_edges_alpha` | 2.71 / -0.00 / 0.549 / 0.594 | `edges_alpha + bayes` (extra) | 2.91 / -0.10 / 0.622 / 0.684 |
| `graph_alpha` | 2.75 / 0.01 / 0.583 / 0.622 | `graph_alpha + kridge` (extra) | 2.73 / 0.01 / 0.583 / 0.644 |
| `subnet_ab` | 2.80 / -0.04 / 0.538 / 0.457 | `subnet_ab + lr` (base) | 3.17 / -0.15 / 0.472 / 0.429 |
| **Best brain-only explore model** |  | `subnet_alpha + gp` (new) | 2.62 / 0.01 / 0.573 / 0.627 |
| *Reference: linear regression on the 1-month MoCA* |  |  | 2.12 / 0.39 / 0.806 / 0.843 |
| *FHNN pre-specified M4 (Holm p 0.048)* |  |  | 2.82 / -0.06 / 0.681 / 0.691 |
| *FHNN pre-specified M3* |  |  | 2.68 / 0.01 / 0.458 / 0.566 |
| *FHNN nested M1* |  |  | 2.63 / 0.07 / 0.618 / 0.684 |

- Best MAE of this TFM: `subnet_alpha`, MAE 2.59, R² 0.04. Best brain-only explore model: `subnet_alpha + gp`, MAE 2.62, R² 0.01. Difference -0.03 MoCA points.
- The difference is smaller than about 0.15 MoCA points, so it is within noise for 52–71 subjects.
- Lowest brain-only max-T p of this TFM: 0.831. No feature set passes 0.05.
- The 1-month MoCA alone gives MAE 2.12 and R² 0.39. No brain-only model reaches it.

## How to read this page
- **MAE** in MoCA points. **R²** = 0 means no better than the training mean. **BA**: a predicted score < 25.5 is called impaired (chance 0.50). **AUC** of minus the predicted score.
- **maxT p (model)** corrects over the 5 feature sets of this model. **maxT p (all)** corrects over every model of the task: the explore families `base`, `new`, `extra` and every TFM. **maxT p (brain-only)** is the same without the `resid` models, which use the 1-month MoCA. Use the brain-only value for a brain-only claim. The p values test BA, not MAE.
- Joined null files: base, new, extra, tfm_tabpfn, tfm_tabicl, tfm_mitra, tfm_tabdpt, tfm_limix, tfm_tabfm (`current_reg`); base, new, extra, tfm_tabpfn, tfm_tabicl, tfm_mitra, tfm_tabdpt, tfm_limix, tfm_tabfm (`moca6m`).

## Related
- [[results-aim2-tfm]] · [[results-aim2-explore]] · [[impl-aim2-explore]] · [[results-aim2-alpha]] · [[results-overview]]
