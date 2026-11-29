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
{{alpha current}}

### Task `moca6m` (6-month class from the predicted score, 52 subjects, 16 impaired)
{{alpha moca6m}}

- **`current`:** no model beats chance (every Holm p ≥ 0.31). The best values (subnetwork means M1 0.589, subnetwork regions M4 0.610) have p ≈ 0.08.
- **`moca6m`, subnetwork regions, M4:** BA 0.729 [0.59, 0.86], AUC 0.76 [0.60, 0.89], p 0.004, **Holm p 0.016**. It is also the best regression (MAE 2.61, R² 0.09, Spearman 0.44, MAE permutation p 0.010). This is the strongest Aim 2 result so far, above M4 on all 90 ROIs (BA 0.681, Holm p 0.048).
- **`moca6m`, subnetwork means:** no classifier passes Holm (best M1 0.622, p 0.062). But the score regressions of M4, M2 and M1 beat their permutation null on MAE (p 0.014, 0.034, 0.028), with R² near 0 (−0.11 to 0.07). The 8 means carry a weak ranking signal that the cut at 25.5 does not turn into classes.

## Theta
### Task `current` (1-month class, 71 subjects, 29 impaired)
{{theta current}}

### Task `moca6m` (6-month class from the predicted score, 52 subjects, 16 impaired)
{{theta moca6m}}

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
