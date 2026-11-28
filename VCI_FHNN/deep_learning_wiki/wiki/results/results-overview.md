---
title: "Results: Overview"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, overview]
updated: 2026-11-27
---

# Results: Overview

This folder holds the **results** of the FHNN arm, split by aim and band. The implementation pages ([[impl-overview]]) hold the code, methods and commands. The plan ([[final-project-implementation-plan]]) and the short report ([[final-project-simplified-report]]) keep brief summaries. All numbers are aggregate. Subject-level data stays on the local machine.

## Pages

| Aim | Alpha (primary) | Theta (alternative) |
|---|---|---|
| Aim 1: link prediction | [[results-aim1-alpha]] | [[results-aim1-theta]] |
| Aim 2: MoCA classification | [[results-aim2-alpha]] | [[results-aim2-theta]] |
| Aim 2 with subnetwork features only | [[results-aim2-subnetworks]] (both bands) | |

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

- Aim 1: the FHNN beats common neighbours and Adamic–Adar in both bands, but not the group template (by ROC-AUC).
- Aim 2: task `current` is at chance in both bands, by BA and by AUC. Task `moca6m` has a weak alpha signal (M4) that theta does not repeat. No model reaches the 1-month MoCA reference.
- Aim 2 with Baker's subnetworks only ([[results-aim2-subnetworks]]): the alpha `moca6m` M4 signal is stronger on the 52 subnetwork ROIs, but it is the same model and task, and with all 24 alpha tests it would not pass a Bonferroni correction. Theta and task `current` stay at chance.
- The two band pages of each aim have the same sections and tables, so they can be compared line by line.
- **Code review (2026-11-27).** No bug changes a reported number, and no data leak was found. Method notes: the sweep ranking used fixed 0.002 bins, which changed the S1 top 8 but not the winners ([[results-aim1-alpha]] § Sweep); the Aim 1 metric is a mean over graphs, not one AUC over all pairs; the M3 tuning mostly used a Gauss kernel that is not a valid kernel ([[results-aim2-alpha]] § 4).

## Related
[[impl-overview]] · [[final-project]] · [[final-project-implementation-plan]] · [[final-project-simplified-report]]
