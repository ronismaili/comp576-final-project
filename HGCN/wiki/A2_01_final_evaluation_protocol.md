# Aim 2: fixed final-evaluation protocol

[Wiki home](index.md)

Date: 2026-12-03. We fixed this evaluation before examining the new control results.
The original M1-M4 results and the E1-E11 explorations already exist. This population is not an independent confirmation set.

## Purpose

Complete the standard-pipeline comparison and its planned label-shuffle budget.
Retain the original 71 VCI patients, one-month MoCA categories, and five outer patient folds.
Use the original baseline encoders. Do not use global Aim 1 sweep winners as clinical encoders.
Every outer evaluation patient remains outside that encoder's training and checkpoint validation.

## Fixed procedures

- M3: product-distance geodesic-kernel SVM, the original primary readout.
- M1: 90 regional radii with a 500-tree random forest.
- M4: 180 tangent coordinates with logistic regression.
- M2: 90 radii with a standardized RBF-SVM.
- Raw controls: 4,005 full PLV values with the same RF and RBF-SVM functions as M1 and M2.
- Degree controls: 90 binary node degrees with those same RF and RBF-SVM functions.
- Majority reference: predict the most common training class.

The raw and degree inputs use full first-visit graphs. The binary degree graph retains the original 200 edges.
Classifiers predict cognitive labels. Full-graph inputs are therefore legitimate in Aim 2, unlike hidden-edge prediction in Aim 1.

RF settings remain fixed at 500 trees, balanced class weights, and seed zero.
SVM and logistic settings use the shared inner three-fold training procedure. We add no model or threshold search.
Scalers fit within the classifier pipeline. M3 retains its original outer-training distance normalization.
The encoder representation remains frozen during inner classifier selection.

## Statistical evaluation

Run 1,000 target-label shuffles within site, using seeds 10000 through 10999.
Keep the original outer patient folds. Refit each classifier and repeat its label-dependent inner selection for every shuffle.
Keep encoders frozen because they used no cognitive labels.
Use the same shuffled labels for both bands and all procedures.
Verify that the first 20 original HGCN shuffle scores reproduce the saved pilot.

Report raw permutation p-values with the plus-one correction. Count ties as equally extreme.
Apply Holm correction across the 16 fixed procedure/band cells. Do not test the majority reference for significance.
Also save within-band Holm values for compatibility with the earlier four-model analyses.
The within-band final family contains eight procedures, including the required controls.

This correction covers the fixed final family. It does not correct the complete adaptive E1-E11 exploration.
Any claim of independent clinical confirmation remains unsupported by this reused population.

Report balanced accuracy, macro-F1, ROC-AUC, sensitivity, specificity, confusion counts, and site results.
Use 2,000 patient-bootstrap draws for descriptive confidence intervals.
Show the label-shuffle distribution for each procedure. A 50% balanced-accuracy reference alone does not capture preserved site associations.

## Degree diagnostic

Compute Spearman correlation between the 90 radii and 90 binary degrees for each patient's own held-out fold encoder.
Report the median and interquartile range by band. This diagnostic uses no clinical labels.
Do not interpret correlation as proof that radius adds cognitive information.

## Persistence and resource use

Save every observed fold and permutation round with integrity checks.
Use two low-priority workers, each restricted to one CPU thread.
Reject changed source, input, configuration, or dependency fingerprints when resuming.
Keep all patient-level outputs under ignored `HGCN/results/final_evaluation/aim2/`.

```bash
uv run python HGCN/scripts/A2_01_final_evaluation.py run
uv run python HGCN/scripts/A2_01_final_evaluation.py status
```

The status command reports saved permutation rounds. A restart skips valid saved rounds.
