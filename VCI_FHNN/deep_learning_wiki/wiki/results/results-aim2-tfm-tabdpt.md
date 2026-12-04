---
title: "Results: Aim 2 Tabular Foundation Model — TabDPT 1.3 (Layer 6)"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, aim2, moca, exploratory, tabular-foundation-model, tabdpt, maxT]
updated: 2026-11-29
---

# Results: Aim 2 TFM — TabDPT 1.3 (Layer 6)

A tabular foundation model pretrained on real tables with in-context retrieval. Our training folds (at most 57 rows) are smaller than its context, so retrieval has no effect here. This page tests it on the two MoCA score tasks of Aim 2, with the protocol of [[results-aim2-explore]]: the same subjects, outer folds, metrics and permutation seeds. **This analysis is exploratory and post hoc.** It was planned after the Aim 2 and explore results were known (user request, 2026-11-29). Code: `scripts/aim2_tfm.py` with the adapter `scripts/tfm_models/tabdpt.py` ([[impl-aim2-explore]]). Hub of all TFMs: [[results-aim2-tfm]]. All numbers are aggregate. Part of [[results-overview]].

## Model and settings
- **package**: tabdpt
- **version**: 1.3.2
- **source**: https://github.com/layer6ai-labs/TabDPT
- **checkpoint**: Layer6/TabDPT/tabdpt1_3.safetensors
- **hf_revision_note**: downloaded by tabdpt.TabDPTEstimator.download_weights (hf_hub_download, latest revision)
- **license**: Apache-2.0 (code and weights; HF model card license: apache-2.0, not gated)
- **n_ensembles**: 8
- **context_size**: None (all training rows; <= 57 rows, model max features 128)
- **context_reduction**: subsample (default; inactive because context_size=None)
- **normalizer**: standard (default)
- **non_default**: {"use_flash": false, "compile": false, "verbose": false}
- **non_default_reason**: FlashAttention SDPA kernel unavailable on Turing sm 7.5; torch.compile needs Triton (not on Windows); verbose off only hides tqdm
- **seed**: predict(seed=0); harness seed
- **run**: Python 3.11.18, torch 2.6.0+cu124, GPU Quadro RTX 5000, device cuda, 2 permutation worker(s), seed 0.
- **runtime** (6 models shared one GPU): `current_reg` 3.0 h, `moca6m` 1.0 h.
- Three settings differ from the defaults because of the hardware and the OS: `use_flash=False` (no FlashAttention kernel on the Turing GPU), `compile=False` (torch.compile needs Triton, which Windows does not have) and `verbose=False`. They do not change the method.
- No fine-tuning and no hyperparameter search: the library defaults with a fixed seed. Every PCA and target standardisation is fitted inside the training part of each fold.

## Task `current_reg` (1-month MoCA score, 71 subjects, 29 impaired)
200 within-site shuffles, whole pipeline refitted. Sorted by MAE.

| Features | MAE | R² | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (model) | maxT p (all) | maxT p (brain-only) |
|---|---|---|---|---|---|---|---|---|---|---|
| `pca20_edges_alpha` | 2.78 | 0.06 | 0.612 [0.50, 0.72] | 0.663 [0.52, 0.79] | 0.41 | 0.81 | 0.045 | 0.109 | 0.672 | 0.672 |
| `subnet_alpha` | 3.04 | -0.05 | 0.583 [0.47, 0.69] | 0.587 [0.45, 0.72] | 0.69 | 0.48 | 0.139 | 0.254 | 0.826 | 0.826 |
| `fhnn_tan` | 3.04 | -0.00 | 0.451 [0.35, 0.54] | 0.507 [0.36, 0.65] | 0.76 | 0.14 | 0.706 | 0.980 | 1.000 | 1.000 |
| `graph_alpha` | 3.08 | -0.01 | 0.507 [0.46, 0.55] | 0.639 [0.50, 0.78] | 0.97 | 0.05 | 0.398 | 0.816 | 1.000 | 1.000 |
| `subnet_ab` | 3.08 | -0.05 | 0.564 [0.46, 0.68] | 0.567 [0.43, 0.71] | 0.72 | 0.40 | 0.119 | 0.358 | 0.920 | 0.920 |

### Comparison with the current results
Each input next to the best explore model (by MAE) on the same input. `pca20_edges_alpha` is compared with the models on the raw `edges_alpha`.

| Input | This TFM: MAE / R² / BA / AUC | Best explore model on this input | Its MAE / R² / BA / AUC |
|---|---|---|---|
| `pca20_edges_alpha` | 2.78 / 0.06 / 0.612 / 0.663 | `edges_alpha + lr` (base) | 2.89 / 0.02 / 0.609 / 0.592 |
| `subnet_alpha` | 3.04 / -0.05 / 0.583 / 0.587 | `subnet_alpha + hgb` (new) | 2.71 / 0.03 / 0.597 / 0.649 |
| `fhnn_tan` | 3.04 / -0.00 / 0.451 / 0.507 | `fhnn_tan + lr` (base) | 2.90 / 0.03 / 0.510 / 0.550 |
| `graph_alpha` | 3.08 / -0.01 / 0.507 / 0.639 | `graph_alpha + et` (new) | 2.81 / 0.08 / 0.679 / 0.689 |
| `subnet_ab` | 3.08 / -0.05 / 0.564 / 0.567 | `subnet_ab + lr` (base) | 2.93 / 0.01 / 0.573 / 0.608 |
| **Best brain-only explore model** |  | `subnet_alpha + hgb` (new) | 2.71 / 0.03 / 0.597 / 0.649 |

- Best MAE of this TFM: `pca20_edges_alpha`, MAE 2.78, R² 0.06. Best brain-only explore model: `subnet_alpha + hgb`, MAE 2.71, R² 0.03. Difference +0.07 MoCA points.
- The difference is smaller than about 0.15 MoCA points, so it is within noise for 52–71 subjects.
- Lowest brain-only max-T p of this TFM: 0.672. No feature set passes 0.05.

## Task `moca6m` (6-month MoCA score, 52 subjects, 16 impaired)
200 within-site shuffles, whole pipeline refitted. Sorted by MAE.

| Features | MAE | R² | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | maxT p (model) | maxT p (all) | maxT p (brain-only) |
|---|---|---|---|---|---|---|---|---|---|---|
| `pca20_edges_alpha` | 2.68 | 0.02 | 0.472 [0.43, 0.50] | 0.616 [0.45, 0.77] | 0.00 | 0.94 | 0.751 | 0.950 | 1.000 | 1.000 |
| `subnet_alpha` | 2.94 | -0.02 | 0.531 [0.40, 0.67] | 0.575 [0.41, 0.73] | 0.31 | 0.75 | 0.428 | 0.731 | 0.995 | 0.995 |
| `fhnn_tan` | 3.09 | -0.05 | 0.490 [0.35, 0.63] | 0.540 [0.37, 0.70] | 0.31 | 0.67 | 0.453 | 0.925 | 1.000 | 1.000 |
| `subnet_ab` | 3.17 | -0.12 | 0.486 [0.36, 0.62] | 0.514 [0.33, 0.69] | 0.25 | 0.72 | 0.701 | 0.925 | 1.000 | 1.000 |
| `graph_alpha` | 3.47 | -0.18 | 0.549 [0.40, 0.69] | 0.530 [0.36, 0.69] | 0.62 | 0.47 | 0.219 | 0.622 | 0.985 | 0.985 |

### Comparison with the current results
Each input next to the best explore model (by MAE) on the same input. `pca20_edges_alpha` is compared with the models on the raw `edges_alpha`.

| Input | This TFM: MAE / R² / BA / AUC | Best explore model on this input | Its MAE / R² / BA / AUC |
|---|---|---|---|
| `pca20_edges_alpha` | 2.68 / 0.02 / 0.472 / 0.616 | `edges_alpha + bayes` (extra) | 2.91 / -0.10 / 0.622 / 0.684 |
| `subnet_alpha` | 2.94 / -0.02 / 0.531 / 0.575 | `subnet_alpha + gp` (new) | 2.62 / 0.01 / 0.573 / 0.627 |
| `fhnn_tan` | 3.09 / -0.05 / 0.490 / 0.540 | `fhnn_tan + pls` (new) | 2.78 / -0.14 / 0.635 / 0.623 |
| `subnet_ab` | 3.17 / -0.12 / 0.486 / 0.514 | `subnet_ab + lr` (base) | 3.17 / -0.15 / 0.472 / 0.429 |
| `graph_alpha` | 3.47 / -0.18 / 0.549 / 0.530 | `graph_alpha + kridge` (extra) | 2.73 / 0.01 / 0.583 / 0.644 |
| **Best brain-only explore model** |  | `subnet_alpha + gp` (new) | 2.62 / 0.01 / 0.573 / 0.627 |
| *Reference: linear regression on the 1-month MoCA* |  |  | 2.12 / 0.39 / 0.806 / 0.843 |
| *FHNN pre-specified M4 (Holm p 0.048)* |  |  | 2.82 / -0.06 / 0.681 / 0.691 |
| *FHNN pre-specified M3* |  |  | 2.68 / 0.01 / 0.458 / 0.566 |
| *FHNN nested M1* |  |  | 2.63 / 0.07 / 0.618 / 0.684 |

- Best MAE of this TFM: `pca20_edges_alpha`, MAE 2.68, R² 0.02. Best brain-only explore model: `subnet_alpha + gp`, MAE 2.62, R² 0.01. Difference +0.06 MoCA points.
- The difference is smaller than about 0.15 MoCA points, so it is within noise for 52–71 subjects.
- Lowest brain-only max-T p of this TFM: 0.985. No feature set passes 0.05.
- The 1-month MoCA alone gives MAE 2.12 and R² 0.39. No brain-only model reaches it.

## How to read this page
- **MAE** in MoCA points. **R²** = 0 means no better than the training mean. **BA**: a predicted score < 25.5 is called impaired (chance 0.50). **AUC** of minus the predicted score.
- **maxT p (model)** corrects over the 5 feature sets of this model. **maxT p (all)** corrects over every model of the task: the explore families `base`, `new`, `extra` and every TFM. **maxT p (brain-only)** is the same without the `resid` models, which use the 1-month MoCA. Use the brain-only value for a brain-only claim. The p values test BA, not MAE.
- Joined null files: base, new, extra, tfm_tabpfn, tfm_tabicl, tfm_mitra, tfm_tabdpt, tfm_limix, tfm_tabfm (`current_reg`); base, new, extra, tfm_tabpfn, tfm_tabicl, tfm_mitra, tfm_tabdpt, tfm_limix, tfm_tabfm (`moca6m`).

## Related
- [[results-aim2-tfm]] · [[results-aim2-explore]] · [[impl-aim2-explore]] · [[results-aim2-alpha]] · [[results-overview]]
