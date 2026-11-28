---
title: "Results: Aim 1 Link Prediction, Alpha Band"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, aim1, link-prediction, alpha]
updated: 2026-11-27
---

# Results: Aim 1 Link Prediction, Alpha Band

All Aim 1 results of the primary band (alpha, PLV, top 5%), in run order: Run 0, the reference AUCs, the sweep, Stage A, the test scores over all folds and the threshold metrics. The code and methods are on the implementation pages that each section names. All numbers are aggregate. Part of [[results-overview]].

## Run 0: the original pipeline (code: [[impl-run0-reference]])
Both modes: 29 graphs (20 / 5 / 4), global threshold 0.490, 2287 parameters, about 25 s per run.

| Run | Best epoch | Val ROC / AP | Test ROC / AP |
|---|---|---|---|
| Saved run (`logs/lp/2025_6_16/12`) | 79 | 0.957 / 0.916 | 0.951 / 0.895 |
| `--step1 saved` | 82 | 0.955 / 0.914 | 0.940 / 0.875 |
| `--step1 rerun` | 83 | 0.972 / 0.942 | 0.973 / 0.942 |

- **The saved mode reproduces the split exactly** (test recordings [0, 16, 9, 27], 1486 test edges). The metrics are within 0.011 ROC. The difference may come from package versions or from the validation negatives, which the original code samples again at each evaluation.
- **The original split depends on file order.** `os.listdir` gives a different order on Google Drive (28 of 29 files move). The seed-42 split assigns graphs by position, so a new step1 selects other test recordings.
- **The loss stays near 1.65.** The original `MarginLoss` puts both columns in the hinge, so loss = ½·[m + max(0, m − p(edge) + p(non-edge))]. With m = 2 the loss is never below 1, and 1.65 means a mean difference of about 0.7.

## Reference AUCs, validation pairs (code: [[impl-reference-auc]])
| Reference | Val ROC-AUC | Val AP | Before labels (old folds) |
|---|---|---|---|
| Group template | **0.989** | **0.990** | 0.992 |
| Common neighbours | 0.916 | 0.911 | 0.913 |
| Adamic–Adar | 0.917 | 0.920 | 0.914 |
| FHNN `cfg00`, fold-1 dry run | 0.972 | 0.97 | — |

**The group template scores higher than FHNN.** The top-5% graphs share most of their edges across subjects, so the edge frequency in the training subjects predicts a new subject's edges very well. FHNN does not yet beat the group-average connectome; the report must say so. The FHNN+ variants AR7 (template prior) and AR6 (neighbour decoder) target this gap ([[final-project-implementation-plan]] § G).

## Sweep (code: [[impl-aim1-sweep]])
- 195 runs (150 S1 + 45 S2) in about 3 hours. 0 failed.
- **S1:** mean validation ROC-AUC 0.963 (SD 0.007, min 0.931, max 0.976). `cfg00` ranked 24 of 150 (0.9695). No flag has a large effect. The largest spread is about 0.005 (dropout, `t`, loss, weight decay).
- **Ranking rule as run** (code review, 2026-11-27). `run_sweep.py` puts each ROC-AUC in a fixed bin of width 0.002 (`floor(auc/0.002)`) and sorts by AP inside a bin, in S1 and in S2. The plan said "top 8 by validation AUC" for S1 and "within 0.002 of the leader, then AP" for the winner. With the plan's rule, `cfg97` (S1 0.9729) would be in the S1 top 8 and `cfg01` (0.9726, smaller AP) would not. The leader rule on the S2 means picks the same winner: `cfg36` has the highest AP among `cfg116`, `cfg36`, `cfg00` and `cfg136`. Whether `cfg97` would have won S2 is not known without new runs.
- **S2:** means 0.9657–0.9711. Top 5: `cfg116` 0.9711, `cfg36` 0.9705, `cfg00` 0.9698, `cfg136` 0.9692, `cfg18` 0.9690. The top 5 are within 0.0021. The difference of each to `cfg00` is smaller than its SE. Fold 4 is the hardest fold for all settings.
- **Proposed winner:** `cfg36` (the tie rule picks the higher AP). **Frozen** by `freeze` on 2026-11-25. The `fhnn_tuned:` block in `study_config.yaml` holds `lr 0.005`, `dropout 0.1`, `weight_decay 0.001`, `margin 0.25`, `r 1.0`, `t 0.5`, `grad_clip 1.0`, `loss margin`, `neg_ratio 5`, `learn_rt 1`, `hidden_dim 128`, `act relu`, `epochs 500`, `patience 50`, `min_epochs 100`.
- No setting beats the group template (0.989) on the validation pairs.
- **Early stopping** uses 0.5 × (validation ROC-AUC + AP). The plan text says validation AUC alone. This mismatch needs a decision. A change alters the S2 numbers.
- **The sweep never scored a test edge.** The validation subjects of one fold are test subjects in another fold (state this in the report).

## Stage A: the frozen setting on 5 folds (code: [[impl-aim1-training]], [[impl-learning-curves]])
- **Reproduction check:** all 10 runs match their S2 runs (same best epoch, same validation AUC, tolerance 1e-4). The Stage A models are the frozen encoders.
- **Test ROC-AUC at the best epoch** (mean of 5 folds): `cfg36` 0.9611, `cfg00` 0.9569. **Test AP:** 0.9590 and 0.9556.
- **Paired difference** (`cfg36` − `cfg00`): ROC-AUC +0.0041 ± 0.0024 SE (better in 4 of 5 folds), AP +0.0034 ± 0.0025 SE (3 of 5). This is about 1.7 and 1.4 SE. It is small and not conclusive.
- Test scores are lower than validation scores (0.961 against 0.9705 for `cfg36`). Part of the gap is the selection bias. The test set also has more pairs for each graph (10% of the edges instead of 5%).
- The curves: `cfg36` reaches its plateau by epoch 25–50. `cfg00` is slower and noisier. Compare only AP and ROC-AUC between the settings. Loss and accuracy depend on the loss type, margin and `r`, `t`.
- **Train against validation** (`scripts/aim1_stageA_train_val.py`, `figures/stageA_train_val_curves.png`): the train–validation ROC-AUC gap is +0.021 for `cfg36` (0.9915 against 0.9705) and +0.019 for `cfg00` (0.9886 against 0.9698). The tuned setting does not overfit more, although it has 5 times more parameters. The gap in accuracy at 0.5 is about 0.10 for both. Best epochs vary between folds (`cfg36` 26–115, `cfg00` 41–107).

## Test scores, all folds (code: [[impl-aim1-eval]])
**Metric.** Test ROC-AUC = the mean of the per-graph ROC-AUCs of the 257 test graphs (each recording is a test graph in exactly one fold). This is the sweep objective. It is not one AUC over all pairs together. Each graph counts once, so a subject with more recordings counts more; the subject bootstrap in `aim1_fhnn_summary.csv` gives almost the same CIs. One AUC over all test pairs together gives almost the same values: `fhnn_tuned` 0.9610, `fhnn_cfg00` 0.9570, template 0.9918, AA 0.9185, CN 0.9171.

| Method | Test ROC-AUC, all [95% CI] | VCI (151) | MCI (106) | Test AP, all |
|---|---|---|---|---|
| `fhnn_tuned` | 0.9609 [0.9569, 0.9648] | 0.9563 | 0.9674 | 0.9590 |
| `fhnn_cfg00` | 0.9568 [0.9527, 0.9611] | 0.9522 | 0.9632 | 0.9555 |
| template | **0.9922** [0.9892, 0.9946] | 0.9894 | 0.9961 | 0.9923 |
| AA | 0.9183 | 0.9140 | 0.9245 | 0.9181 |
| CN | 0.9171 | 0.9129 | 0.9231 | 0.9119 |

**Paired differences in ROC-AUC, all graphs**
- `fhnn_tuned` − `fhnn_cfg00`: **+0.0041** [0.0008, 0.0073]. The CI excludes 0 for all graphs. Inside VCI alone and inside MCI alone, the CI includes 0. The tuned setting is better on 139 of 257 graphs (54%). The gain is real but small.
- `fhnn_tuned` − template: **−0.0313** [−0.0355, −0.0272]. The template is better on 238 of 257 graphs.
- `fhnn_tuned` − AA: +0.0426. `fhnn_tuned` − CN: +0.0438. The CIs exclude 0.
- By site, `fhnn_tuned` scores 0.948 on VCI JHU, 0.969 on VCI UTH, 0.975 on MCI UTH and 0.958 on MCI UTSW. JHU is the hardest site in both bands ([[results-aim1-theta]]).

**Meaning.** The FHNN beats the two local-structure scores (CN, AA). It does **not** beat the group template. The validation result (0.989) is now confirmed on test with a CI. The report must state this. The plan already puts AR7 and AR6 (FHNN+) first, because the template is strong.

- The mean over all 257 graphs (0.9609) differs a little from the mean of the 5 fold means (0.9611), because the folds have 46–58 graphs.

## Threshold metrics at 0.5 (code: [[impl-aim1-eval]] § Threshold metrics)
| Method | Subset | Sensitivity | Specificity | Accuracy | Precision | F1 |
|---|---|---|---|---|---|---|
| `fhnn_tuned` | all | 0.744 [0.729, 0.757] | 0.966 [0.961, 0.971] | 0.855 [0.847, 0.862] | 0.958 | 0.832 [0.822, 0.842] |
| `fhnn_cfg00` | all | 0.725 [0.711, 0.738] | 0.961 [0.956, 0.966] | 0.843 [0.836, 0.850] | 0.951 | 0.817 [0.808, 0.827] |
| template | all | 0.766 [0.754, 0.779] | 0.996 [0.995, 0.998] | 0.881 [0.875, 0.888] | 0.995 | 0.862 [0.853, 0.871] |
| `fhnn_tuned` | VCI | 0.728 | 0.965 | 0.847 | 0.956 | 0.822 |
| `fhnn_cfg00` | VCI | 0.717 | 0.960 | 0.838 | 0.949 | 0.811 |
| template | VCI | 0.753 | 0.995 | 0.874 | 0.994 | 0.852 |
| `fhnn_tuned` | MCI | 0.766 | 0.968 | 0.867 | 0.961 | 0.848 |
| `fhnn_cfg00` | MCI | 0.736 | 0.963 | 0.850 | 0.954 | 0.827 |
| template | MCI | 0.784 | 0.998 | 0.891 | 0.997 | 0.876 |

- **At 0.5, all methods are strict.** They call few non-edges edges (specificity 0.96–1.00), but they miss about a quarter of the true edges (sensitivity 0.72–0.77). The 0.5 point is not tuned. A lower threshold would raise sensitivity and lower specificity.
- The ranking is the same as with ROC-AUC: template > `fhnn_tuned` > `fhnn_cfg00`.
- The template has almost no false positives (precision 0.995). An edge that most training subjects have is nearly always an edge in a new subject.

## Related
[[results-overview]] · [[results-aim1-theta]] · [[results-aim2-alpha]] · [[impl-aim1-eval]] · [[impl-aim1-sweep]] · [[final-project-implementation-plan]] · [[final-project-simplified-report]]

## Sources
[[fhnn-vci-code]]
