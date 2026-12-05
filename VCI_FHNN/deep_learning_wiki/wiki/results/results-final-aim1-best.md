---
title: "Results: Final Summary, Aim 1 Best Models"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, aim1, link-prediction, final, alpha, theta]
updated: 2026-12-04
---

# Results: Final Summary, Aim 1 Best Models

This page gives only the best Aim 1 (link prediction) models of each band, with all their test statistics. Two models are "best". The **tuned FHNN** is the best FHNN setting (`cfg36` alpha, `cfg97` theta). The **group template** is the best method overall. The values come from [[results-aim1-alpha]] and [[results-aim1-theta]], and the CIs come from `results/aim1[/theta]/aim1_fhnn_summary.csv`, `aim1_threshold_metrics.csv` and `aim1_paired_differences.csv`. All numbers are aggregate. Part of [[results-overview]]. The Aim 2 summary is [[results-final-aim2-above-chance]].

## How to read this page
- **Test set:** 257 test graphs (185 subjects; 151 VCI graphs, 106 MCI graphs). Each recording is a test graph in exactly one of 5 folds.
- **Test ROC-AUC** = the mean of the per-graph ROC-AUCs. "One AUC, all pairs" is one AUC over all test pairs together (a check).
- **CI (graph)** = 95% bootstrap CI over graphs. **CI (subject)** = 95% bootstrap CI over subjects. They are almost the same.
- **Threshold metrics** use the cut 0.5 on the edge probability. This cut is not tuned. Edge = positive class.
- **Group template** = the edge frequency in the training subjects of the fold. It has no trainable parameters.

## Best models

| Item | Alpha: tuned FHNN (`cfg36`) | Alpha: group template | Theta: tuned FHNN (`cfg97`) | Theta: group template |
|---|---|---|---|---|
| Test ROC-AUC, mean over 257 graphs | 0.9609 | **0.9922** | 0.9661 | **0.9910** |
| 95% CI (graph) | [0.9569, 0.9648] | [0.9892, 0.9946] | [0.9624, 0.9697] | [0.9870, 0.9943] |
| 95% CI (subject) | [0.9568, 0.9650] | [0.9893, 0.9948] | [0.9620, 0.9701] | [0.9872, 0.9942] |
| Test ROC-AUC, one AUC over all pairs | 0.9610 | 0.9918 | 0.9642 | 0.9909 |
| Test ROC-AUC, VCI (151) / MCI (106) | 0.9563 / 0.9674 | 0.9894 / 0.9961 | 0.9609 / 0.9735 | 0.9866 / 0.9974 |
| Test AP [95% CI (graph)] | 0.9590 [0.9539, 0.9639] | 0.9923 [0.9893, 0.9947] | 0.9613 [0.9561, 0.9662] | 0.9906 [0.9865, 0.9940] |
| Sensitivity at 0.5 [95% CI] | 0.744 [0.729, 0.757] | 0.766 [0.754, 0.779] | 0.847 [0.837, 0.857] | 0.795 [0.782, 0.808] |
| Specificity at 0.5 [95% CI] | 0.966 [0.961, 0.971] | 0.996 [0.995, 0.998] | 0.948 [0.942, 0.954] | 0.996 [0.993, 0.998] |
| Accuracy at 0.5 [95% CI] | 0.855 [0.847, 0.862] | 0.881 [0.875, 0.888] | 0.897 [0.891, 0.903] | 0.895 [0.888, 0.902] |
| Precision at 0.5 [95% CI] | 0.958 [0.952, 0.964] | 0.995 [0.993, 0.997] | 0.944 [0.938, 0.951] | 0.994 [0.991, 0.997] |
| F1 at 0.5 [95% CI] | 0.832 [0.822, 0.842] | 0.862 [0.853, 0.871] | **0.890** [0.883, 0.897] | 0.879 [0.869, 0.889] |
| Test ROC-AUC by site: VCI JHU / VCI UTH / MCI UTH / MCI UTSW | 0.948 / 0.969 / 0.975 / 0.958 | | 0.952 / 0.975 / 0.977 / 0.969 | |
| Mean validation ROC-AUC, sweep S2 (5 folds) | 0.9705 | 0.989 (validation pairs) | 0.9692 (SE 0.0017) | 0.987 (validation pairs) |
| Trainable parameters | 12169 | 0 | 12169 | 0 |

## Paired differences in test ROC-AUC (all 257 graphs)

| Comparison | Alpha: difference [95% CI] | Alpha: graphs where A is better | Theta: difference [95% CI] | Theta: graphs where A is better |
|---|---|---|---|---|
| tuned FHNN − `cfg00` (default FHNN) | +0.0041 [0.0008, 0.0073] | 139 | +0.0090 [0.0061, 0.0117] | 155 |
| tuned FHNN − group template | −0.0313 [−0.0355, −0.0272] | 19 | −0.0250 [−0.0287, −0.0209] | 17 |
| tuned FHNN − Adamic–Adar | +0.0426 [0.0380, 0.0473] | 226 | +0.0431 [0.0377, 0.0482] | 220 |
| tuned FHNN − common neighbours | +0.0438 [0.0392, 0.0483] | 230 | +0.0443 [0.0390, 0.0495] | 224 |

- Every CI in this table excludes 0.
- In alpha, the tuned − `cfg00` CI includes 0 inside VCI alone and inside MCI alone. In theta, it excludes 0 in both cohorts ([[results-aim1-theta]]).

## Settings of the tuned FHNN

| Setting | Alpha `cfg36` | Theta `cfg97` |
|---|---|---|
| Learning rate | 0.005 | 0.01 (reduced every 50 epochs) |
| Dropout | 0.1 | 0.25 |
| Weight decay | 0.001 | 0.01 |
| Loss | margin (margin 0.25) | BCE |
| Negative ratio | 5 | 5 |
| r, t (Fermi–Dirac decoder) | 1.0, 0.5, learned | 1, 2, learned |
| Hidden size, activation | 128, ReLU | 128, none |
| Gradient clip | 1.0 | 0.1 |
| Epochs, patience, minimum epochs | 500, 50, 100 | not given on [[results-aim1-theta]] |

## Meaning
- **The group template is the best Aim 1 method in both bands** (test ROC-AUC 0.992 alpha, 0.991 theta). It is better than the tuned FHNN on 238 of 257 graphs (alpha) and 240 of 257 graphs (theta).
- **The tuned FHNN is the best FHNN** in both bands. It beats the default FHNN (`cfg00`), Adamic–Adar and common neighbours, and every CI of these differences excludes 0.
- Theta gives a slightly higher FHNN test AUC than alpha (0.966 against 0.961). The two bands have different graphs and test edges, so this is not a paired comparison.
- At the cut 0.5, the theta tuned FHNN has the highest F1 (0.890) and accuracy (0.897), above the theta template. The template still has the higher ROC-AUC. The cut is not tuned, so this ranking can change with the cut.

## Related
[[results-overview]] · [[results-aim1-alpha]] · [[results-aim1-theta]] · [[results-final-aim2-above-chance]] · [[impl-aim1-eval]] · [[impl-aim1-sweep]]

## Sources
[[fhnn-vci-code]]
