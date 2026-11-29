---
title: Evaluating Models on Small, Imbalanced Data
type: concept
sources: [vci-meg-report-draft, vci-aazhang-talk-slides, vci-aazhang-talk-outline, net-sci-pd-eeg-fhnn]
tags: [final-project, evaluation, statistics, class-imbalance, cross-validation]
updated: 2026-11-11
---

# Evaluating Models on Small, Imbalanced Data

With n ≈ 20–50 and minority classes of 3–4, **evaluation design matters more than model choice**. A classifier can look strong just by predicting the majority class, and p-values from many uncorrected tests mean little. This page collects the rules for the [[final-project]] and checks the current results against them. It extends [[training-practice]] (sanity checks, baselines) and [[regularization]] to the tiny-data case. Most of the rules are *(background)*; the numbers come from the sources.

## Always report the majority-class baseline
Baseline accuracy is $\max(n_0,n_1)/n$.

| Outcome | n (0 / 1) | Majority baseline | Best reported accuracy | Verdict |
|---|---|---|---|---|
| mild_1m | 34 / 19 | 0.64 | 0.64 (LR) | = baseline |
| mild_6m | 30 / 8 | 0.79 | 0.82 (RF) | ≈ baseline (+1 subject) |
| mild_12m | 20 / 11 | 0.65 | ≤ 0.58 | **below** baseline |
| mild_24m | 7 / 7 | 0.50 | 0.79 (LR), AUC 0.90 | above, but n = 14 |
| traj 1→6 m | 4 / 30 | 0.88 | 0.88 (RF, LR); AUC 0.50–0.66 | = baseline |
| traj 6→12 m | 3 / 19 | 0.86 | 0.91 (LR), AUC 0.74 | +1 subject (20/22) |

Baselines are computed from the report's Table 1. The outline already plans to show the 0.88/0.86 baselines.

## Metrics that survive imbalance *(background)*
- **Balanced accuracy** $=\tfrac12(\mathrm{TPR}+\mathrm{TNR})$. It is 0.5 for a constant predictor at any class ratio.
- **Macro-F1**, which averages per-class F1 unweighted. **Support-weighted F1, which the report uses, is dominated by the majority class.**
- **ROC-AUC** is prevalence-invariant. PR-AUC for the minority class is the harshest.
- Report the confusion matrix. With 3 minority subjects, every one of them is visible.

## Cross-validation protocol *(background)*
- **Stratified k-fold with 3–4 positives:** 5 folds leaves some test folds with zero minority cases. Use **leave-one-out** or **repeated stratified k-fold** with k ≤ minority count, and pool out-of-fold predictions.
- **Nested CV** whenever any hyperparameter (SVM γ/C, threshold, embedding dimension, epochs) is tuned on the data. Fixed a-priori settings are acceptable if stated.
- **Everything fitted goes inside the fold:** standardization, feature selection, PCA, and supervised fine-tuning. The global 95th-percentile threshold is label-free, so it is *transductive* rather than leaking labels, but say so.
- **Split by subject** if augmenting with several matrices per subject (epoch resampling, bands).
- **Permutation test for the classifier** (shuffle labels, rerun the whole CV about 1000 times) gives a p-value for "better than chance" that accounts for imbalance and CV variance (Ojala & Garriga 2010).
- **Bootstrap CIs** on pooled predictions are wide at n = 22, as the report notes (0.2–0.3 for accuracy).

## A protocol that already works ([[net-sci-pd-eeg-fhnn]])
- **LOSO** (n = 33), with out-of-sample probabilities from `predict_proba` and threshold 0.5.
- Report **AUC-ROC, AUC-PR and balanced accuracy**. AUC-PR chance = prevalence (19/33 = 0.58 there; ≈ 0.88 for VCI trajectory labels if the majority class is positive).
- **Stratified subject bootstrap** (B = 2000): resample within each class, recompute metrics on the pooled LOSO predictions, take percentile CIs.
- **Missing piece:** comparing feature sets needs a **paired** test on the same predictions (DeLong for AUC, or a paired bootstrap of the difference). Overlapping marginal CIs settle nothing either way.
- **Link-prediction metrics:** bootstrap over subjects, not edges (see [[link-prediction]]).

## Hypothesis tests with tiny groups
- **Exact Mann–Whitney floor.** The smallest two-sided p is $2/\binom{n_0+n_1}{n_{\min}}$: 4.3×10⁻⁵ for 4 vs 30 and **1.3×10⁻³ for 3 vs 19**. The asymptotic test is even more conservative (≈ 1.5×10⁻³ and 7.4×10⁻³). So the report's p ≈ 8.3×10⁻⁶ at 6→12 m cannot be a subject-level test. See [[vci-meg-report-draft]].
- **Multiple comparisons:** 48 tests per panel give a Bonferroni threshold of 1.04×10⁻³, below the 3-vs-19 floor. **Benjamini–Hochberg FDR** is the usual, less strict alternative. Permutation-based max-statistic correction handles correlated metrics.
- **Effect sizes are unstable:** with n = 3, Cohen's d swings with a single subject. Report bootstrap CIs on d.

## Deep learning at n ≈ 50
- Parameters far outnumber samples, so expect memorization ([[implicit-regularization]] does not rescue tiny n).
- Use **tiny heads**, weight decay, dropout, early stopping chosen on *inner* folds ([[regularization]]), and **self-supervised pretraining on unlabeled data** ([[link-prediction]], [[transfer-learning]]).
- **Sanity checks** ([[training-practice]]): the model should overfit a handful of subjects, shuffled labels should give chance, and simple baselines (degree, strength, LR on the upper triangle) are mandatory comparisons.

## Related
[[training-practice]] · [[regularization]] · [[transfer-learning]] · [[brain-network-graph-metrics]] · [[final-project]]

## Sources
[[vci-meg-report-draft]] · [[vci-aazhang-talk-slides]] · [[vci-aazhang-talk-outline]] · [[net-sci-pd-eeg-fhnn]]
