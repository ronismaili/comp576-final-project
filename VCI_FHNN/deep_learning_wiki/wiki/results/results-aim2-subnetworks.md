---
title: "Results: Aim 2 with Subnetwork Features Only (Alpha and Theta)"
type: results
sources: [fhnn-vci-code, baker-2024-hyperbolic-meg-scd]
tags: [final-project, results, aim2, subnetworks, moca, alpha, theta]
updated: 2026-11-27
---

# Results: Aim 2 with Subnetwork Features Only

The Aim 2 models of [[impl-aim2]], with features from the 8 functional subnetworks of [[functional-subnetwork-definitions]] only (Baker 2024), for both bands and both tasks (1-month and 6-month MoCA). The 90-ROI results of [[results-aim2-alpha]] and [[results-aim2-theta]] are repeated in each table as the reference. Run 2026-11-27, pre-specified protocol (inner 3-fold CV, 1000 within-site permutations, Holm over the 4 models of one task and feature set). All numbers are aggregate. Part of [[results-overview]].

## How to read this page
- **BA = balanced accuracy** = (sensitivity + specificity) / 2. Chance is 0.50; 1.00 is perfect. It gives the impaired and the normal class the same weight, so a model that calls everyone normal gets 0.50, although its plain accuracy can be 0.69 (36 of 52 normal in `moca6m`).
- **Sens** (sensitivity) = fraction of impaired subjects called impaired. **Spec** (specificity) = fraction of normal subjects called normal. Impaired is the positive class.
- **AUC** = ROC-AUC of the continuous score (classifier decision value or forest probability; minus the predicted 6-month score for `moca6m`). Chance 0.50.
- **Perm. p** = permutation p value (1000 label shuffles within site, whole pipeline refitted). **Holm p** = Holm-corrected over the 4 models of one task and one feature set.
- `moca6m` also: **MAE** (mean absolute error of the predicted 6-month score, in MoCA points), **R²** (0 = no better than the mean), **Spearman** (rank correlation), **Perm. p (MAE)**.
- The rows "90 ROIs (reference)" are the earlier results of [[results-aim2-alpha]] and [[results-aim2-theta]].

## Method
- **Map:** Baker's 8 subnetworks as the supplement states them (SN with 12 ROIs; the main text says 10, an open discrepancy). Overlaps are kept. Sizes: pDMN 10, aDMN 6, DAN 6, FPN 10, VN 10, VAN 14, SN 12, SMN 2 ROIs; 52 distinct ROIs, 38 in no subnetwork.
- **ROI order checked:** the VCI `roi_labels.txt` is the standard AAL1 order, left and right alternating. All 26 region names of the map match exactly one left and one right ROI.
- **Same encoders, same folds.** Only the features change. The frozen encoders (`cfg36` alpha, `cfg97` theta) saw all 90 regions; the subnetwork selection is applied to their output.
- **Feature set "subnetwork means"** (Baker's readout): M1 and M2 use the 8 mean radii. M4 uses the 8 subnetwork centroids in the tangent space (16 values). M3 uses a subnetwork product distance: for each subnetwork, the mean geodesic distance between the two subjects' regions, summed over the 8 subnetworks.
- **Feature set "subnetwork regions":** the usual features restricted to the 52 ROIs: 52 radii (M1, M2), 104 tangent values (M4), and the product distance over the 52 ROIs (M3).
- The distances use the saved region coordinates and the hyperboloid distance with curvature −1. On all 90 ROIs this reproduces the saved distance matrix to within float32 rounding (max difference 0.02 on values up to 88).
- Code: `src/subnetworks.py`, `scripts/aim2_classify.py --features {subnet_means, subnet_regions}` ([[impl-aim2]]). Output: `results/aim2[/theta]/<features>/`.

## Alpha
### Task `current` (1-month class, 71 subjects, 29 impaired)
| Features | Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | Holm p |
|---|---|---|---|---|---|---|---|
| 90 ROIs (reference) | M3 (primary) | 0.560 [0.46, 0.66] | 0.494 [0.35, 0.65] | 0.31 | 0.81 | 0.197 | 0.787 |
| 90 ROIs (reference) | M1 | 0.486 [0.40, 0.57] | 0.587 [0.45, 0.71] | 0.14 | 0.83 | 0.551 | 1.000 |
| 90 ROIs (reference) | M4 | 0.441 [0.33, 0.56] | 0.431 [0.30, 0.57] | 0.31 | 0.57 | 0.850 | 1.000 |
| 90 ROIs (reference) | M2 | 0.466 [0.35, 0.59] | 0.511 [0.36, 0.66] | 0.55 | 0.38 | 0.655 | 1.000 |
| subnetwork means | M3 (primary) | 0.468 [0.34, 0.58] | 0.483 [0.35, 0.61] | 0.48 | 0.45 | 0.709 | 1.000 |
| subnetwork means | M1 | 0.589 [0.49, 0.69] | 0.560 [0.42, 0.69] | 0.34 | 0.83 | 0.079 | 0.316 |
| subnetwork means | M4 | 0.481 [0.36, 0.60] | 0.485 [0.35, 0.63] | 0.41 | 0.55 | 0.724 | 1.000 |
| subnetwork means | M2 | 0.519 [0.40, 0.64] | 0.498 [0.35, 0.63] | 0.59 | 0.45 | 0.375 | 1.000 |
| subnetwork regions (52 ROIs) | M3 (primary) | 0.525 [0.43, 0.62] | 0.579 [0.44, 0.71] | 0.24 | 0.81 | 0.376 | 0.794 |
| subnetwork regions (52 ROIs) | M1 | 0.531 [0.43, 0.63] | 0.563 [0.42, 0.70] | 0.28 | 0.79 | 0.265 | 0.794 |
| subnetwork regions (52 ROIs) | M4 | 0.610 [0.49, 0.72] | 0.591 [0.45, 0.73] | 0.48 | 0.74 | 0.081 | 0.324 |
| subnetwork regions (52 ROIs) | M2 | 0.535 [0.42, 0.64] | 0.574 [0.44, 0.70] | 0.38 | 0.69 | 0.271 | 0.794 |

### Task `moca6m` (6-month class from the predicted score, 52 subjects, 16 impaired)
| Features | Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | Holm p | MAE | R² | Spearman | Perm. p (MAE) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 90 ROIs (reference) | M3 (primary) | 0.458 [0.40, 0.50] | 0.566 [0.39, 0.73] | 0.00 | 0.92 | 0.961 | 0.961 | 2.68 | 0.01 | 0.22 | 0.154 |
| 90 ROIs (reference) | M1 | 0.653 [0.51, 0.79] | 0.689 [0.53, 0.84] | 0.50 | 0.81 | 0.035 | 0.105 | 2.90 | -0.07 | 0.34 | 0.148 |
| 90 ROIs (reference) | M4 | 0.681 [0.55, 0.82] | 0.691 [0.52, 0.85] | 0.50 | 0.86 | 0.012 | 0.048 | 2.82 | -0.06 | 0.29 | 0.057 |
| 90 ROIs (reference) | M2 | 0.517 [0.46, 0.59] | 0.505 [0.33, 0.68] | 0.06 | 0.97 | 0.145 | 0.290 | 2.70 | -0.04 | 0.20 | 0.162 |
| subnetwork means | M3 (primary) | 0.500 [0.50, 0.50] | 0.630 [0.46, 0.79] | 0.00 | 1.00 | 0.660 | 1.000 | 2.63 | -0.05 | 0.24 | 0.077 |
| subnetwork means | M1 | 0.622 [0.49, 0.76] | 0.625 [0.44, 0.80] | 0.44 | 0.81 | 0.062 | 0.248 | 2.79 | 0.02 | 0.31 | 0.028 |
| subnetwork means | M4 | 0.524 [0.42, 0.63] | 0.632 [0.47, 0.78] | 0.19 | 0.86 | 0.367 | 1.000 | 2.73 | 0.07 | 0.37 | 0.014 |
| subnetwork means | M2 | 0.486 [0.46, 0.50] | 0.484 [0.32, 0.65] | 0.00 | 0.97 | 0.789 | 1.000 | 2.62 | -0.10 | 0.16 | 0.034 |
| subnetwork regions (52 ROIs) | M3 (primary) | 0.531 [0.50, 0.59] | 0.656 [0.48, 0.81] | 0.06 | 1.00 | 0.116 | 0.348 | 2.60 | 0.03 | 0.26 | 0.052 |
| subnetwork regions (52 ROIs) | M1 | 0.576 [0.44, 0.71] | 0.632 [0.47, 0.78] | 0.38 | 0.78 | 0.203 | 0.406 | 2.94 | -0.08 | 0.27 | 0.227 |
| subnetwork regions (52 ROIs) | M4 | 0.729 [0.59, 0.86] | 0.759 [0.60, 0.89] | 0.62 | 0.83 | 0.004 | 0.016 | 2.61 | 0.09 | 0.44 | 0.010 |
| subnetwork regions (52 ROIs) | M2 | 0.503 [0.44, 0.58] | 0.535 [0.36, 0.71] | 0.06 | 0.94 | 0.222 | 0.406 | 2.71 | -0.05 | 0.17 | 0.250 |

- **`current`:** no model beats chance (every Holm p ≥ 0.31). The best values (subnetwork means M1 0.589, subnetwork regions M4 0.610) have p ≈ 0.08.
- **`moca6m`, subnetwork regions, M4:** BA 0.729 [0.59, 0.86], AUC 0.76 [0.60, 0.89], p 0.004, **Holm p 0.016**. It is also the best regression (MAE 2.61, R² 0.09, Spearman 0.44, MAE permutation p 0.010). This is the strongest Aim 2 result so far, above M4 on all 90 ROIs (BA 0.681, Holm p 0.048).
- **`moca6m`, subnetwork means:** no classifier passes Holm (best M1 0.622, p 0.062). But the score regressions of M4, M2 and M1 beat their permutation null on MAE (p 0.014, 0.034, 0.028), with R² near 0 (−0.11 to 0.07). The 8 means carry a weak ranking signal that the cut at 25.5 does not turn into classes.

## Theta
### Task `current` (1-month class, 71 subjects, 29 impaired)
| Features | Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | Holm p |
|---|---|---|---|---|---|---|---|
| 90 ROIs (reference) | M3 (primary) | 0.490 [0.37, 0.61] | 0.484 [0.35, 0.63] | 0.55 | 0.43 | 0.527 | 1.000 |
| 90 ROIs (reference) | M1 | 0.515 [0.43, 0.60] | 0.456 [0.31, 0.59] | 0.17 | 0.86 | 0.333 | 0.998 |
| 90 ROIs (reference) | M4 | 0.452 [0.33, 0.57] | 0.390 [0.26, 0.53] | 0.38 | 0.52 | 0.783 | 1.000 |
| 90 ROIs (reference) | M2 | 0.539 [0.43, 0.64] | 0.531 [0.39, 0.67] | 0.79 | 0.29 | 0.237 | 0.947 |
| subnetwork means | M3 (primary) | 0.506 [0.39, 0.62] | 0.477 [0.35, 0.62] | 0.66 | 0.36 | 0.428 | 1.000 |
| subnetwork means | M1 | 0.500 [0.39, 0.61] | 0.421 [0.27, 0.56] | 0.31 | 0.69 | 0.442 | 1.000 |
| subnetwork means | M4 | 0.515 [0.40, 0.64] | 0.494 [0.36, 0.64] | 0.48 | 0.55 | 0.503 | 1.000 |
| subnetwork means | M2 | 0.405 [0.29, 0.52] | 0.386 [0.25, 0.52] | 0.31 | 0.50 | 0.936 | 1.000 |
| subnetwork regions (52 ROIs) | M3 (primary) | 0.484 [0.36, 0.59] | 0.501 [0.36, 0.64] | 0.59 | 0.38 | 0.564 | 1.000 |
| subnetwork regions (52 ROIs) | M1 | 0.490 [0.39, 0.59] | 0.470 [0.33, 0.61] | 0.24 | 0.74 | 0.527 | 1.000 |
| subnetwork regions (52 ROIs) | M4 | 0.503 [0.39, 0.62] | 0.561 [0.42, 0.70] | 0.48 | 0.52 | 0.527 | 1.000 |
| subnetwork regions (52 ROIs) | M2 | 0.453 [0.34, 0.57] | 0.461 [0.32, 0.61] | 0.62 | 0.29 | 0.728 | 1.000 |

### Task `moca6m` (6-month class from the predicted score, 52 subjects, 16 impaired)
| Features | Model | BA [95% CI] | AUC [95% CI] | Sens | Spec | Perm. p | Holm p | MAE | R² | Spearman | Perm. p (MAE) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 90 ROIs (reference) | M3 (primary) | 0.486 [0.46, 0.50] | 0.352 [0.20, 0.52] | 0.00 | 0.97 | 0.825 | 1.000 | 2.77 | -0.13 | -0.07 | 0.468 |
| 90 ROIs (reference) | M1 | 0.580 [0.44, 0.72] | 0.590 [0.43, 0.74] | 0.44 | 0.72 | 0.172 | 0.515 | 2.87 | -0.01 | 0.29 | 0.115 |
| 90 ROIs (reference) | M4 | 0.608 [0.47, 0.74] | 0.580 [0.41, 0.75] | 0.44 | 0.78 | 0.096 | 0.384 | 3.00 | -0.08 | 0.16 | 0.185 |
| 90 ROIs (reference) | M2 | 0.472 [0.43, 0.50] | 0.543 [0.38, 0.71] | 0.00 | 0.94 | 0.904 | 1.000 | 2.78 | -0.13 | 0.20 | 0.539 |
| subnetwork means | M3 (primary) | 0.486 [0.46, 0.50] | 0.363 [0.21, 0.54] | 0.00 | 0.97 | 0.816 | 1.000 | 2.79 | -0.14 | -0.08 | 0.482 |
| subnetwork means | M1 | 0.444 [0.32, 0.57] | 0.413 [0.25, 0.59] | 0.25 | 0.64 | 0.764 | 1.000 | 3.39 | -0.40 | -0.09 | 0.728 |
| subnetwork means | M4 | 0.469 [0.36, 0.59] | 0.385 [0.23, 0.56] | 0.19 | 0.75 | 0.619 | 1.000 | 3.12 | -0.16 | -0.08 | 0.782 |
| subnetwork means | M2 | 0.500 [0.50, 0.50] | 0.417 [0.26, 0.59] | 0.00 | 1.00 | 0.658 | 1.000 | 2.77 | -0.15 | -0.09 | 0.373 |
| subnetwork regions (52 ROIs) | M3 (primary) | 0.486 [0.46, 0.50] | 0.370 [0.21, 0.54] | 0.00 | 0.97 | 0.813 | 1.000 | 2.79 | -0.14 | -0.06 | 0.499 |
| subnetwork regions (52 ROIs) | M1 | 0.503 [0.38, 0.64] | 0.453 [0.27, 0.64] | 0.31 | 0.69 | 0.526 | 1.000 | 3.15 | -0.17 | -0.04 | 0.546 |
| subnetwork regions (52 ROIs) | M4 | 0.531 [0.40, 0.67] | 0.458 [0.29, 0.63] | 0.31 | 0.75 | 0.374 | 1.000 | 3.31 | -0.26 | -0.09 | 0.732 |
| subnetwork regions (52 ROIs) | M2 | 0.472 [0.43, 0.50] | 0.476 [0.31, 0.65] | 0.00 | 0.94 | 0.896 | 1.000 | 2.82 | -0.16 | 0.07 | 0.709 |

- Theta gives no signal with either subnetwork feature set: every Holm p is 1.0 and every AUC CI contains 0.50. Several AUCs are below 0.50 (for example 0.36–0.42 in `moca6m` with the subnetwork means).

## Meaning
- The subnetwork restriction helps only in one cell: alpha, `moca6m`, M4 on the 52 subnetwork ROIs. It does not help in `current` or in theta.
- **Caution with the alpha `moca6m` result.**
  - Holm covers the 4 models of one task and one feature set. This analysis adds 2 feature sets to the earlier one, so alpha now has 24 tests (3 feature sets × 2 tasks × 4 models). With Bonferroni over those 24, p 0.004 becomes about 0.10.
  - The feature sets were chosen before these results, but after the 90-ROI results were known.
  - The result is the same model and task that gave the only earlier signal (M4, `moca6m`), so it is not an independent confirmation.
  - The 1-month MoCA alone is still better (BA 0.806, AUC 0.84); the AUC CIs overlap.
- A reading *(not tested)*: dropping the 38 unassigned ROIs (subcortical, most of the temporal lobe, Postcentral, Cingulum_Mid) may remove noise for the linear model. Before that reading is used, a nested or held-out check is needed.
- The subnetwork means (8 values, Baker's readout) do not reproduce the 52-ROI result. The signal, if real, is not in the subnetwork mean radius alone.

## Related
[[results-overview]] · [[results-aim2-alpha]] · [[results-aim2-theta]] · [[functional-subnetwork-definitions]] · [[impl-aim2]] · [[baker-2024-hyperbolic-meg-scd]] · [[small-sample-evaluation]]

## Sources
[[fhnn-vci-code]] · [[baker-2024-hyperbolic-meg-scd]]
