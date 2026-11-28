---
title: "Implementation: Aim 1 Reference AUCs"
type: implementation
sources: [fhnn-vci-code]
tags: [final-project, implementation, link-prediction, baselines]
updated: 2026-11-27
---

# Implementation: Aim 1 Reference AUCs

`scripts/aim1_reference_auc.py` scores three link predictors that need **no training**. They score the same pairs as the sweep objective, so they show how much room FHNN has. They are diagnostics; whether they appear as baselines in the report is a team decision ([[final-project-study-design]] § 8). Part of [[impl-overview]].

## Method
For each fold k, score the stored validation pairs (held-out edges + fixed non-edges, from `split_edges`) of the validation subjects. Average AUC and AP over graphs.

| Reference | Score for pair (i, j) |
|---|---|
| Group template | The fraction of fold-k **training** subjects (validation subjects excluded) whose training-edge graph has edge (i, j). Visits of one subject are averaged first |
| Common neighbours (CN) | Shared neighbours of i and j in the graph's own training-edge graph |
| Adamic–Adar (AA) | Σ over shared neighbours z of 1 / log(deg z) |

Output: `results/aim1/reference_auc.csv` (reference × fold, plus the mean).

## Results
Moved to [[results-aim1-alpha]] § Reference AUCs (alpha) and [[results-aim1-theta]] (theta).

## Command
```
conda run -n vci-fhnn python scripts/aim1_reference_auc.py
```
Run it again after Step 0 changes the folds.

## Related
[[impl-overview]] · [[impl-aim1-training]] · [[impl-aim1-sweep]] · [[link-prediction]]

## Sources
[[fhnn-vci-code]]
