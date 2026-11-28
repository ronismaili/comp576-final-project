---
title: "Results: Aim 1 Link Prediction, Theta Band"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, aim1, link-prediction, theta]
updated: 2026-11-27
---

# Results: Aim 1 Link Prediction, Theta Band

All Aim 1 results of the first alternative band (theta, 4–8 Hz, PLV, top 5%), in the same run order and sections as [[results-aim1-alpha]]: Run 0, the reference AUCs, the sweep, Stage A, the test scores over all folds and the threshold metrics. The protocol is the same as for alpha. Code and commands: [[impl-theta-band]]. All numbers are aggregate. Part of [[results-overview]].

## Run 0: the original pipeline (code: [[impl-run0-reference]])
`run0_original_reference.py --step1 rerun --band Theta` (2026-11-27). The only change to the original pipeline is the band that step1 reads: `band[1]` (theta) instead of `band[2]` (alpha), in the working copy only. A `saved` mode does not exist for theta, because the saved arrays of the original run are alpha.

| Run | Best epoch | Val ROC / AP | Test ROC / AP | Global threshold |
|---|---|---|---|---|
| Theta, `--step1 rerun` | 78 | 0.964 / 0.924 | 0.948 / 0.893 | 0.484 |
| *Alpha, `--step1 rerun` (for comparison)* | *83* | *0.972 / 0.942* | *0.973 / 0.942* | *0.490* |

- 29 graphs (20 / 5 / 4), 2287 parameters. The split should be the same as in the alpha rerun (same files on the same drive, seed 42), but this was not checked recording by recording.
- These are **not** held-out link-prediction scores: the original code scores all edges, most of which the encoder sees. Use them only as a reference.
- Figures: `figures/theta/run0_rerun_learning_curves.png`, `figures/theta/run0_test_metrics.png`. Table: `results/theta/run0_test_metrics.csv`.

## Reference AUCs, validation pairs (code: [[impl-reference-auc]])
| Reference | Val ROC-AUC | Val AP |
|---|---|---|
| Group template | **0.987** | **0.989** |
| Common neighbours | 0.916 | 0.911 |
| Adamic–Adar | 0.920 | 0.922 |

As for alpha, the group template scores higher than FHNN on the validation pairs (FHNN S2 best: 0.969).

## Sweep (code: [[impl-aim1-sweep]])
- 195 runs (150 S1 + 45 S2). 0 failed.
- **S1:** 150 settings on fold 1. Validation ROC-AUC mean 0.9530 (SD 0.0089), max 0.9674. 6 settings are within 0.002 of the best. `cfg00` is rank 60 (0.9563). The alpha winner `cfg36` is rank 24 (0.9613).
- S1 flag effects are small. The largest spreads: dropout 0 is worst (0.950), BCE is above the margin loss (0.955 against 0.951), and r = 1 is best (0.956).
- **Ranking rule as run** (code review, 2026-11-27): fixed bins of width 0.002, then AP ([[results-aim1-alpha]] § Sweep). Because of the AP sort inside a bin, `cfg37` (S1 0.9642) went into S2, and `cfg68`, `cfg69` and `cfg116` (0.9647) did not. With the plan's rule (top 8 by AUC, AP only for exact ties), `cfg69` would replace `cfg37`. The leader rule on the S2 means picks the same winner: `cfg97` has the higher AP of the two settings within 0.002 (`cfg97`, `cfg72`).
- **S2:** top 8 + `cfg00`, 5 folds each. Fold 5 is the hardest fold (mean 0.955 over the S2 settings). For alpha it was fold 4.

| Setting | Mean validation ROC-AUC | SE |
|---|---|---|
| **`cfg97` (frozen)** | **0.9692** | 0.0017 |
| `cfg72` | 0.9679 | 0.0026 |
| `cfg37` | 0.9666 | 0.0026 |
| `cfg81` | 0.9646 | 0.0022 |
| `cfg00` (baseline) | 0.9632 | 0.0042 |

- **Frozen winner** `fhnn_tuned_theta` = `cfg97`: lr 0.01, dropout 0.25, weight decay 0.01, BCE loss, neg_ratio 5, r 1, t 2, learned r and t, hidden 128, no activation, grad clip 0.1, lr reduce every 50. It has the highest mean, the lowest SD and the best worst fold. `cfg72` (hidden 64) is within one SE. The mean 0.9692 is biased upward (max over settings).
- No setting beats the group template (0.987) on the validation pairs.

## Stage A: the frozen setting on 5 folds (code: [[impl-aim1-training]], [[impl-learning-curves]])
- **Reproduction check:** all 10 runs match their S2 runs (same best epoch, same validation AUC).
- **Test ROC-AUC at the best epoch** (mean of 5 folds): `cfg97` 0.9663, `cfg00` 0.9576. **Test AP:** 0.9615 and 0.9561.
- **Paired difference** (`cfg97` − `cfg00`): ROC-AUC +0.0087 ± 0.0027 SE (better in 5 of 5 folds), AP +0.0055 ± 0.0023 SE (4 of 5). This is about 3.2 and 2.4 SE, so it is clearer than for alpha (1.7 and 1.4 SE).
- **Train against validation** (`aim1_stageA_train_val.py --band Theta`): the train–validation ROC-AUC gap is +0.022 for `cfg97` (0.9907 against 0.9692) and +0.026 for `cfg00` (0.9887 against 0.9632). Best epochs: `cfg97` 35–125, `cfg00` 44–162.
- **Loss and calibration:** the `cfg97` validation and test loss rise after about epoch 35 (validation loss 0.81 at the best epoch, train 0.23), while ROC-AUC and AP stay flat. The model keeps its ranking but its probabilities become too confident. `cfg97` uses BCE and `cfg00` the margin loss, so their losses are not comparable.
- Figures: `figures/theta/stageA_test_curves_cfg97_vs_cfg00.png`, `figures/theta/stageA_train_val_curves.png`, `figures/theta/sweep_cfg97_S2_curves.png`, `figures/theta/sweep_cfg00_S2_curves.png`.

## Test scores, all folds (code: [[impl-aim1-eval]])
**Metric.** Test ROC-AUC = the mean of the per-graph ROC-AUCs of the 257 test graphs, as for alpha. One AUC over all test pairs together gives: `fhnn_tuned` 0.9642, `fhnn_cfg00` 0.9580, template 0.9909, AA 0.9228, CN 0.9213. The tuned FHNN loses 0.002 with this definition, the other methods change by less than 0.001.

| Method | Test ROC-AUC, all [95% CI] | VCI (151) | MCI (106) | Test AP, all |
|---|---|---|---|---|
| `fhnn_tuned` (`cfg97`) | 0.9661 [0.9624, 0.9697] | 0.9609 | 0.9735 | 0.9613 |
| `fhnn_cfg00` | 0.9571 [0.9528, 0.9615] | 0.9509 | 0.9659 | 0.9556 |
| template | **0.9910** [0.9870, 0.9943] | 0.9866 | 0.9974 | 0.9906 |
| AA | 0.9230 | 0.9185 | 0.9294 | 0.9236 |
| CN | 0.9217 | 0.9172 | 0.9282 | 0.9172 |

**Paired differences in ROC-AUC, all graphs**
- `fhnn_tuned` − `fhnn_cfg00`: **+0.0090** [0.0061, 0.0117]. The CI excludes 0 for all graphs, inside VCI (+0.0100) and inside MCI (+0.0075). The tuned setting is better on 155 of 257 graphs (60%).
- `fhnn_tuned` − template: **−0.0250** [−0.0287, −0.0209]. The template is better on 240 of 257 graphs.
- `fhnn_tuned` − AA: +0.0431. `fhnn_tuned` − CN: +0.0443. The CIs exclude 0.
- By site, `fhnn_tuned` scores 0.952 on VCI JHU, 0.975 on VCI UTH, 0.977 on MCI UTH and 0.969 on MCI UTSW. JHU is the hardest site in both bands.

**Meaning.** As for alpha, the FHNN beats the two local-structure scores (CN, AA) but not the group template. The tuned setting gains more over `cfg00` than in alpha (+0.009 against +0.004), and the gain holds in both cohorts.

- The theta value (0.9661) is above the alpha value (0.9609). The two bands have different graphs and different test edges, so this is not a paired comparison.

## Threshold metrics at 0.5 (code: [[impl-aim1-eval]] § Threshold metrics)
| Method | Subset | Sensitivity | Specificity | Accuracy | Precision | F1 |
|---|---|---|---|---|---|---|
| `fhnn_tuned` | all | 0.847 [0.837, 0.857] | 0.948 [0.942, 0.954] | 0.897 [0.891, 0.903] | 0.944 | 0.890 [0.883, 0.897] |
| `fhnn_cfg00` | all | 0.717 [0.704, 0.730] | 0.968 [0.964, 0.973] | 0.843 [0.836, 0.850] | 0.959 | 0.816 [0.806, 0.825] |
| template | all | 0.795 [0.782, 0.808] | 0.996 [0.993, 0.998] | 0.895 [0.888, 0.902] | 0.994 | 0.879 [0.869, 0.889] |
| `fhnn_tuned` | VCI | 0.834 | 0.947 | 0.891 | 0.943 | 0.882 |
| `fhnn_cfg00` | VCI | 0.698 | 0.967 | 0.833 | 0.957 | 0.802 |
| template | VCI | 0.775 | 0.995 | 0.885 | 0.993 | 0.866 |
| `fhnn_tuned` | MCI | 0.865 | 0.949 | 0.907 | 0.946 | 0.901 |
| `fhnn_cfg00` | MCI | 0.743 | 0.970 | 0.857 | 0.962 | 0.835 |
| template | MCI | 0.823 | 0.996 | 0.909 | 0.996 | 0.899 |

- At 0.5, `cfg97` is less strict than the other methods: it finds more true edges (sensitivity 0.85) and accepts more false ones (specificity 0.95).
- At this threshold, `cfg97` has the highest F1 (0.890) and accuracy (0.897), above the template (0.879 and 0.895). The template still has the higher ROC-AUC. The threshold 0.5 is not tuned, so this ranking depends on the threshold. In alpha, the template is also first at 0.5.

## Meaning
- Theta gives a slightly higher test AUC than alpha, and the tuned setting gains more over `cfg00` (+0.009 against +0.004). The group template stays the best method in both bands.

## Related
[[results-overview]] · [[results-aim1-alpha]] · [[results-aim2-theta]] · [[impl-theta-band]] · [[impl-aim1-sweep]] · [[impl-aim1-eval]]

## Sources
[[fhnn-vci-code]]
