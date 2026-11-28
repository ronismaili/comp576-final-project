# Theta band: Aim 1 and Aim 2 results, with the alpha comparison

Group-level results only. Run date: 2026-11-26.

## Aim 1: FHNN link prediction (theta)

Sweep: S1 = 150 configs on fold 1. S2 = top 8 + cfg00 on folds 1-5. Rule = highest mean validation ROC-AUC.

| Setting | Mean val AUC (5 folds) | SD | Min fold |
|---|---|---|---|
| cfg97 (winner, frozen as `fhnn_tuned_theta`) | 0.9692 | 0.0038 | 0.9647 |
| cfg72 (hidden 64, inside one SE) | 0.9679 | | |
| cfg00 (baseline) | 0.9632 | | |

cfg97: lr 0.01, dropout 0.25, weight_decay 0.01, hidden_dim 128, act None, margin 0.1, neg_ratio 5, loss bce.
Reason for the choice: highest mean, lowest SD, best worst fold, same rule as alpha.
Stage A reproduced all 10 S2 runs exactly (`results/aim1/theta/stageA_repro_check.csv`).

Test pairs, all 257 graphs (`results/aim1/theta/aim1_fhnn_summary.csv`):

| Method | Theta test AUC [95% CI] | Alpha test AUC [95% CI] |
|---|---|---|
| FHNN tuned | 0.9661 [0.9624, 0.9697] | 0.9609 [0.9569, 0.9648] |
| FHNN cfg00 | 0.9571 | 0.9568 |
| Group template | 0.9910 | 0.9922 |
| Adamic-Adar | 0.9230 | |
| Common neighbours | 0.9217 | |

Theta: tuned - cfg00 = +0.0090 [0.0061, 0.0117]. Tuned - template = -0.0250. Tuned - AA = +0.0431.

## Aim 2: MoCA classification from theta embeddings

Three estimates per model:
- Protocol = `aim2_classify.py` (small grids, inner CV, 1000 within-site permutations, Holm).
- Grid best = best setting of the full grid on pooled OOF. This is optimistic (selection bias). Do not report it as a result.
- Nested = the setting is chosen inside each outer fold. This is the honest tuned estimate.

Balanced accuracy (BA). Chance = 0.50.

### Task `current` (1-month MoCA <= 25, n = 71)

| Model | Theta protocol (p, Holm) | Theta grid best | Theta nested [95% CI] | Alpha protocol (Holm) | Alpha nested |
|---|---|---|---|---|---|
| M3 kernel SVM on D | 0.490 (0.53, 1.00) | 0.567 | 0.461 [0.36, 0.56] | 0.560 (0.79) | 0.506 |
| M1 forest on radii | 0.515 (0.33, 1.00) | 0.597 | 0.466 [0.37, 0.57] | 0.486 (1.00) | |
| M4 linear on tangent | 0.452 (0.78, 1.00) | 0.626 | 0.575 [0.46, 0.69] | 0.441 (1.00) | 0.475 |
| M2 RBF SVM on radii | 0.539 (0.24, 0.95) | 0.644 | 0.491 [0.37, 0.61] | 0.466 (1.00) | 0.447 |

### Task `moca6m` (6-month MoCA < 25.5, n = 52)

| Model | Theta protocol (p, Holm) | Theta grid best | Theta nested [95% CI] | Alpha protocol (p, Holm) | Alpha nested |
|---|---|---|---|---|---|
| M3 | 0.486 (0.83, 1.00) | 0.625 | 0.417 [0.28, 0.56] | 0.458 (0.96, 0.96) | 0.622 |
| M1 | 0.580 (0.17, 0.52) | 0.615 | 0.455 [0.34, 0.58] | 0.653 (0.035, 0.105) | |
| M4 | 0.608 (0.096, 0.38) | 0.642 | 0.569 [0.42, 0.71] | 0.681 (0.012, 0.048) | 0.573 |
| M2 | 0.472 (0.90, 1.00) | 0.719 | 0.517 [0.39, 0.65] | 0.517 (0.15, 0.29) | 0.635 |
| Reference: linear regression on 1-month MoCA | 0.806 | | | 0.806 | |
| Reference: carry forward 1-month class | 0.764 | | | 0.764 | |

## Decisions

1. Aim 1 theta: cfg97 is the frozen winner. Theta FHNN is slightly better than alpha FHNN on test pairs (+0.005 AUC). Both stay below the group template.
2. Aim 2 theta: no model is better than chance after the permutation test and Holm correction, on either task.
3. Best theta model: M4 (regularized linear model on tangent features). It is the only model above 0.55 in both the protocol and the nested estimates for `moca6m`, and it is the best nested model for `current`. The CIs include 0.50.
4. Band for Aim 2: alpha is better than theta. Alpha M4 on `moca6m` is the only Holm-significant result (BA 0.681, Holm p = 0.048). It is still below the 1-month MoCA references (0.76-0.81).
5. The grid-best values are 0.06-0.20 higher than the nested values. That gap is selection bias.

## Added on 2026-11-27: the other alpha analyses, repeated for theta

### Stage A, fold level (`results/aim1/theta/stageA_test_compare.csv`)
cfg97 - cfg00 on test ROC-AUC: +0.0087 (SE 0.0027), better in 5/5 folds. On test AP: +0.0055 (SE 0.0023), better in 4/5 folds.

### Train against validation at the best epoch (`results/aim1/theta/stageA_train_val_gap.csv`)

| Band, setting | Train AUC | Val AUC | Gap | Train loss | Val loss |
|---|---|---|---|---|---|
| Theta cfg97 | 0.9907 | 0.9692 | 0.022 | 0.23 | 0.81 |
| Theta cfg00 | 0.9887 | 0.9632 | 0.026 | 0.26 | 0.30 |
| Alpha cfg36 | 0.9915 | 0.9705 | 0.021 | 0.13 | 0.14 |
| Alpha cfg00 | 0.9886 | 0.9698 | 0.019 | 0.26 | 0.30 |

The cfg97 validation and test loss go up after about epoch 35, but the AUC and AP stay flat. So the model ranks the pairs as well as before, but its probabilities become too confident (worse calibration). cfg97 uses bce loss and cfg00 uses the margin loss, so their loss values are on different scales.

### Threshold metrics, test pairs, threshold 0.5 (`results/aim1/theta/aim1_threshold_metrics.csv`)

| Method | Theta sens / spec / acc / F1 | Alpha sens / spec / acc / F1 |
|---|---|---|
| FHNN tuned | 0.847 / 0.948 / 0.897 / 0.890 | 0.744 / 0.966 / 0.855 / 0.832 |
| FHNN cfg00 | 0.717 / 0.968 / 0.843 / 0.816 | 0.725 / 0.961 / 0.843 / 0.817 |
| Template | 0.795 / 0.996 / 0.895 / 0.879 | 0.766 / 0.996 / 0.881 / 0.862 |

At threshold 0.5, theta FHNN has the highest F1 of all methods (0.890), above the template (0.879). The template still has the higher AUC.

### Aim 2 threshold metrics (`results/aim2/theta/aim2_threshold_metrics_{moca6m,current}.csv`)
moca6m: M3 and M2 predict no impaired subject (sensitivity 0). M4: sensitivity 0.44, specificity 0.78. The 1-month MoCA references: sensitivity 0.75, specificity 0.78-0.86.

### Figures (`figures/theta/`)
sweep_cfg97_S2_curves.png, sweep_cfg00_S2_curves.png, stageA_test_curves_cfg97_vs_cfg00.png, stageA_train_val_curves.png
