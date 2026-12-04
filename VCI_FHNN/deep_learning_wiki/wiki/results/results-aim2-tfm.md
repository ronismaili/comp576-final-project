---
title: "Results: Aim 2 Tabular Foundation Models (TFM Hub)"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, aim2, moca, exploratory, tabular-foundation-model, maxT]
updated: 2026-11-29
---

# Results: Aim 2 Tabular Foundation Models

Six pretrained tabular foundation models (TFMs) predict the 1-month and 6-month MoCA scores from the visit-1 PLV features and the FHNN tangent features. They use in-context learning, so they do no training on our 52–71 subjects. The protocol is the one of [[results-aim2-explore]]. **This analysis is exploratory and post hoc** (user request, 2026-11-29, after a literature search of tabular foundation models). One page for each model is linked below. Code: `scripts/aim2_tfm.py` and `scripts/tfm_models/` ([[impl-aim2-explore]]). All numbers are aggregate. Part of [[results-overview]].

## Main findings
- **`current_reg`** (6 of 6 TFMs done): the best TFM is `pca20_edges_alpha + tabicl`, MAE 2.69; the best brain-only explore model is `subnet_alpha + hgb`, MAE 2.71 (difference -0.02). 0 TFM(s) beat the best explore model by 0.15 MoCA points or more. Most common best input: `pca20_edges_alpha` (4 of 6 TFMs). Lowest brain-only max-T p over all TFM rows: 0.378 (`graph_alpha + limix`, BA 0.644).
- **`moca6m`** (6 of 6 TFMs done): the best TFM is `subnet_alpha + limix`, MAE 2.59; the best brain-only explore model is `subnet_alpha + gp`, MAE 2.62 (difference -0.03). 0 TFM(s) beat the best explore model by 0.15 MoCA points or more. Most common best input: `subnet_alpha` and `fhnn_tan` and `pca20_edges_alpha` (2 of 6 TFMs each). Lowest brain-only max-T p over all TFM rows: 0.522 (`fhnn_tan + tabicl`, BA 0.646). The 1-month MoCA alone gives MAE 2.12; no brain-only model reaches it.
- In short: the TFMs give about the same error as the tuned classical models of [[results-aim2-explore]]. None gives a significant BA after correction for all brain-only models of the task.

## Task `current_reg` (1-month MoCA score, 71 subjects, 29 impaired)
One row for each TFM: its best feature set by MAE. The p values are of that row. maxT p (brain-only) corrects over all brain-only models of the task, explore and TFM.

| Model | Best features (by MAE) | MAE | R² | BA | AUC | Perm. p | maxT p (brain-only) |
|---|---|---|---|---|---|---|---|
| [[results-aim2-tfm-tabpfn]] | `graph_alpha` | 2.81 | -0.03 | 0.517 | 0.622 | 0.194 | 1.000 |
| [[results-aim2-tfm-tabicl]] | `pca20_edges_alpha` | 2.69 | 0.13 | 0.580 | 0.704 | 0.114 | 0.846 |
| [[results-aim2-tfm-mitra]] | `pca20_edges_alpha` | 2.83 | 0.02 | 0.605 | 0.622 | 0.035 | 0.716 |
| [[results-aim2-tfm-tabdpt]] | `pca20_edges_alpha` | 2.78 | 0.06 | 0.612 | 0.663 | 0.045 | 0.672 |
| [[results-aim2-tfm-limix]] | `pca20_edges_alpha` | 2.78 | 0.01 | 0.617 | 0.671 | 0.030 | 0.627 |
| [[results-aim2-tfm-tabfm]] | `fhnn_tan` | 2.78 | 0.09 | 0.563 | 0.647 | 0.134 | 0.930 |
| *Explore: `hgb`* (new) | `subnet_alpha` | 2.71 | 0.03 | 0.597 | 0.649 | 0.100 | 0.761 |
| *Explore: `et`* (new) | `subnet_alpha` | 2.78 | 0.04 | 0.579 | 0.659 | 0.154 | 0.856 |

- Best BA of all brain-only models (explore and TFM): `graph_alpha + et`, BA 0.679, brain-only max-T p 0.100.

## Task `moca6m` (6-month MoCA score, 52 subjects, 16 impaired)
One row for each TFM: its best feature set by MAE. The p values are of that row. maxT p (brain-only) corrects over all brain-only models of the task, explore and TFM.

| Model | Best features (by MAE) | MAE | R² | BA | AUC | Perm. p | maxT p (brain-only) |
|---|---|---|---|---|---|---|---|
| [[results-aim2-tfm-tabpfn]] | `fhnn_tan` | 2.74 | -0.06 | 0.517 | 0.637 | 0.328 | 0.995 |
| [[results-aim2-tfm-tabicl]] | `pca20_edges_alpha` | 2.70 | -0.08 | 0.528 | 0.630 | 0.383 | 0.995 |
| [[results-aim2-tfm-mitra]] | `subnet_alpha` | 2.77 | 0.01 | 0.556 | 0.550 | 0.159 | 0.985 |
| [[results-aim2-tfm-tabdpt]] | `pca20_edges_alpha` | 2.68 | 0.02 | 0.472 | 0.616 | 0.751 | 1.000 |
| [[results-aim2-tfm-limix]] | `subnet_alpha` | 2.59 | 0.04 | 0.538 | 0.592 | 0.308 | 0.985 |
| [[results-aim2-tfm-tabfm]] | `fhnn_tan` | 2.67 | 0.04 | 0.569 | 0.646 | 0.144 | 0.960 |
| *Explore: `gp`* (new) | `subnet_alpha` | 2.62 | 0.01 | 0.573 | 0.627 | 0.025 | 0.955 |
| *Explore: `et`* (new) | `subnet_alpha` | 2.64 | 0.03 | 0.559 | 0.639 | 0.289 | 0.980 |
| *Reference: linear regression on the 1-month MoCA* |  | 2.12 | 0.39 | 0.806 | 0.843 |  |  |
| *FHNN pre-specified M4 (Holm p 0.048)* |  | 2.82 | -0.06 | 0.681 | 0.691 |  |  |
| *FHNN pre-specified M3* |  | 2.68 | 0.01 | 0.458 | 0.566 |  |  |
| *FHNN nested M1* |  | 2.63 | 0.07 | 0.618 | 0.684 |  |  |

- Best BA of all brain-only models (explore and TFM): `fhnn_tan + bayes`, BA 0.674, brain-only max-T p 0.333.

## Notes
- TabFM ran with 2 ensemble members instead of 32 (memory and time limits on a shared GPU), so its results probably understate it ([[results-aim2-tfm-tabfm]]).
- TabPFN ran as v2: the newer checkpoints are gated ([[results-aim2-tfm-tabpfn]]).
- The p values test BA, not MAE. With 200 shuffles the smallest possible p is 0.005.

## Related
- [[results-aim2-tfm-tabpfn]] · [[results-aim2-tfm-tabicl]] · [[results-aim2-tfm-mitra]] · [[results-aim2-tfm-tabdpt]] · [[results-aim2-tfm-limix]] · [[results-aim2-tfm-tabfm]]
- [[results-aim2-explore]] · [[impl-aim2-explore]] · [[results-aim2-alpha]] · [[results-overview]]
