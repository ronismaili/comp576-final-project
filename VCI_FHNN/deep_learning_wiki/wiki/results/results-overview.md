---
title: "Results: Overview"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, overview]
updated: 2026-12-05
---

# Results: Overview

This folder holds the **results** of the FHNN arm, split by aim and band. The implementation pages ([[impl-overview]]) hold the code, methods and commands. The plan ([[final-project-implementation-plan]]) and the short report ([[final-project-simplified-report]]) keep brief summaries. All numbers are aggregate. Subject-level data stays on the local machine.

## Pages

| Aim | Alpha (primary) | Theta (alternative) |
|---|---|---|
| Aim 1: link prediction | [[results-aim1-alpha]] | [[results-aim1-theta]] |
| Aim 2: MoCA classification | [[results-aim2-alpha]] | [[results-aim2-theta]] |
| Aim 2 with subnetwork features only | [[results-aim2-subnetworks]] (both bands) | |
| Aim 2 exploratory models (PLV features, other classifiers) | [[results-aim2-explore]] (both bands) | |
| Aim 2 tabular foundation models (exploratory) | [[results-aim2-tfm]] (alpha + FHNN features) | |
| **Final summary, Aim 1:** best models with all statistics | [[results-final-aim1-best]] (both bands) | |
| **Final summary, Aim 2:** every model with a BA or AUC 95% CI above 0.5 | [[results-final-aim2-above-chance]] (both bands) | |
| **Final model** (M4, 52 subnetwork ROIs, 6-month MoCA): pipeline, all test metrics, reproduction | [[final-model-report]] (alpha) | |

## Headline numbers

| Result | Alpha | Theta |
|---|---|---|
| Frozen sweep winner | `cfg36` | `cfg97` |
| Aim 1 test ROC-AUC, tuned FHNN, mean over 257 graphs [95% CI] | 0.9609 [0.9569, 0.9648] | 0.9661 [0.9624, 0.9697] |
| Aim 1 test ROC-AUC, tuned FHNN, one AUC over all pairs (check) | 0.9610 | 0.9642 |
| Aim 1 tuned − `cfg00` | +0.0041 [0.0008, 0.0073] | +0.0090 [0.0061, 0.0117] |
| Aim 1 group template | 0.9922 | 0.9910 |
| Aim 1 Run 0 (original pipeline, not held-out), `rerun` test ROC | 0.973 | 0.948 |
| Aim 1 F1 at threshold 0.5, tuned FHNN / template | 0.832 / 0.862 | 0.890 / 0.879 |
| Aim 2 embeddings: correlation of region radius profiles between encoders (mean) | 0.86 | 0.96 |
| Aim 2 task `current`, best pre-specified model (BA) | M3 0.560 (p 0.20) | M2 0.539 (p 0.24) |
| Aim 2 task `current`, pre-specified AUC range | 0.43–0.59 | 0.39–0.53 |
| Aim 2 task `moca6m`, best pre-specified model (BA) | M4 0.681 (p 0.012, Holm 0.048) | M4 0.608 (p 0.096) |
| Aim 2 task `moca6m`, best pre-specified AUC [95% CI] | M4 0.69 [0.52, 0.85] | M1 0.59 [0.43, 0.74] |
| Aim 2 nested BA, range over the 4 models (`current` / `moca6m`) | 0.45–0.52 / 0.57–0.64 | 0.46–0.58 / 0.42–0.57 |
| Aim 2 nested AUC, range over the 4 models (`current` / `moca6m`) | 0.41–0.57 / 0.64–0.70 | 0.37–0.53 / 0.43–0.62 |
| Aim 2 reference: 1-month MoCA, linear regression (`moca6m`), BA / AUC | 0.806 / 0.84 | 0.806 / 0.84 |
| Aim 2 subnetwork features only, best `moca6m` model | M4 on the 52 subnetwork ROIs: BA 0.729, AUC 0.76, Holm 0.016 | none (every Holm p 1.0) |
| Aim 2 subnetwork features only, task `current` | at chance (every Holm p ≥ 0.31) | at chance |
| Aim 2 exploratory, task `current`, best of 51 (16 model types) | `graph_alpha` + `hgb`: BA 0.702 [0.59, 0.81], AUC 0.704 [0.57, 0.84]; per-model p 0.010, **max-T p 0.10** (at chance) | (alpha and theta in one table) |
| Aim 2 exploratory, task `current_reg`, best of 59 (19 model types) | `graph_alpha` + `et`: BA 0.679, AUC 0.689; per-model p 0.010, **max-T p 0.080**; R² −0.63 to 0.11 | |
| Aim 2 exploratory, task `moca6m`, best brain-only of 63 (20 model types) | `fhnn_tan` + `bayes`: BA 0.674, AUC 0.719, **max-T p 0.29**; lowest MAE 2.62 (`subnet_alpha` + `gp`) | |
| Aim 2 exploratory, task `moca6m`, 1-month MoCA + brain (residual) | BA 0.79, AUC 0.85, MAE 2.13 (1-month MoCA alone: 0.806, 0.843, 2.12) | |

- Aim 1: the FHNN beats common neighbours and Adamic–Adar in both bands, but not the group template (by ROC-AUC).
- Aim 2: task `current` is at chance in both bands, by BA and by AUC. Task `moca6m` has a weak alpha signal (M4) that theta does not repeat. No model reaches the 1-month MoCA reference.
- Aim 2 with Baker's subnetworks only ([[results-aim2-subnetworks]]): the alpha `moca6m` M4 signal is stronger on the 52 subnetwork ROIs, but it is the same model and task, and with all 24 alpha tests it would not pass a Bonferroni correction. Theta and task `current` stay at chance.
- Aim 2 exploratory ([[results-aim2-explore]], 20 model types in three families): no brain-only model passes the family-wise test in any task (lowest max-T p 0.080, `current_reg`). For the 1-month class, the alpha graph metrics with a nonlinear model rank highest, and simple PLV summaries rank above the FHNN embeddings. This is not evidence that PLV beats FHNN, and the best model changes between `current` and `current_reg`. For `moca6m` nothing beats M4, and M4 depends on its ridge grid (BA 0.50 when the grid also has alpha 10³ and 10⁴). No brain model predicts a MoCA score (R² ≤ 0.11), and the brain adds nothing to the 1-month MoCA. Sensitivity, specificity and F1 of the best models, and the bar chart `figures/aim2_best_results_bars.png`: [[results-aim2-explore]] § Best models with all metrics.
- Aim 2 tabular foundation models ([[results-aim2-tfm]], 6 pretrained models with in-context learning, exploratory): about the same MAE as the best classical models of [[results-aim2-explore]] (no difference ≥ 0.15 MoCA points), and no brain-only row passes the joint max-T test. For `moca6m`, no model reaches the 1-month MoCA alone (MAE 2.12).
- The two band pages of each aim have the same sections and tables, so they can be compared line by line.
- **Code review (2026-11-27).** No bug changes a reported number, and no data leak was found. Method notes: the sweep ranking used fixed 0.002 bins, which changed the S1 top 8 but not the winners ([[results-aim1-alpha]] § Sweep); the Aim 1 metric is a mean over graphs, not one AUC over all pairs; the M3 tuning mostly used a Gauss kernel that is not a valid kernel ([[results-aim2-alpha]] § 4).

## Related
[[impl-overview]] · [[final-project]] · [[final-project-implementation-plan]] · [[final-project-simplified-report]]
