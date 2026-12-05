# Aim 1: final HGCN link-prediction evaluation

[Wiki home](index.md)

Status: completed selected-checkpoint test evaluation.
Date: 2026-12-03 16:31 CST.

## Main findings

Tuning improved VCI test ROC-AUC from **0.9456 to 0.9617 for Alpha** and **0.9508 to 0.9575 for Theta**.
The paired patient-bootstrap ROC-AUC improvement intervals exclude zero for both bands in this follow-up comparison.
Alpha AP also improved. The small Theta AP improvement remains uncertain.

The group template still performed better: VCI ROC-AUC was 0.9894 for Alpha and 0.9866 for Theta.
This limits claims that a high link score reflects useful patient-specific information.
These results concern graph connections, not cognitive-classification accuracy.

## What we evaluated

We evaluated the saved common-baseline and validation-selected HGCN checkpoints. We did not retrain or select models using these test results.
The official sweep selected cfg051 for Alpha and cfg032 for Theta. Both selections used all five validation folds.

The sweep tested 150 screening settings per band, then nine settings across five folds.
The search and its training artifacts remain unchanged. This report stores test results in a separate output folder.

The graphs, patient folds, hidden edges, and negative pairs match the shared pipeline.
Each test patient stayed outside that fold encoder's fitting and checkpoint selection.
The template used full binary graphs from training patients only. It averaged visits within each patient first.
Common neighbors and Adamic-Adar used each test graph's visible training edges.

We inspected these test partitions during earlier development. Treat these scores as a follow-up comparison, not a new independent test set.
Global selection across folds also prevents direct reuse of these selected encoders for a fully independent Aim 2 evaluation.

## Test results

![Test results by cohort and band](A1_04_final_evaluation_results.png)

Scores average per-recording ROC-AUC and average precision. They do not pool all region pairs into one score.
The primary cohort is VCI. Combined and MCI rows support comparison with the shared team reports.

| Band | Population | Method | Graphs | ROC-AUC | AP | Parameters |
|---|---|---|---:|---:|---:|---:|
| Alpha | all | template | 257 | 0.9922 | 0.9923 |  |
| Alpha | all | CN | 257 | 0.9171 | 0.9119 |  |
| Alpha | all | AA | 257 | 0.9183 | 0.9181 |  |
| Alpha | all | hgcn_baseline | 257 | 0.9493 | 0.9497 | 2283 |
| Alpha | all | hgcn_tuned | 257 | 0.9645 | 0.9627 | 6085 |
| Alpha | VCI | template | 151 | 0.9894 | 0.9895 |  |
| Alpha | VCI | CN | 151 | 0.9129 | 0.9084 |  |
| Alpha | VCI | AA | 151 | 0.9140 | 0.9141 |  |
| Alpha | VCI | hgcn_baseline | 151 | 0.9456 | 0.9473 | 2283 |
| Alpha | VCI | hgcn_tuned | 151 | 0.9617 | 0.9600 | 6085 |
| Alpha | MCI | template | 106 | 0.9961 | 0.9961 |  |
| Alpha | MCI | CN | 106 | 0.9231 | 0.9169 |  |
| Alpha | MCI | AA | 106 | 0.9245 | 0.9239 |  |
| Alpha | MCI | hgcn_baseline | 106 | 0.9547 | 0.9529 | 2283 |
| Alpha | MCI | hgcn_tuned | 106 | 0.9685 | 0.9664 | 6085 |
| Theta | all | template | 257 | 0.9910 | 0.9906 |  |
| Theta | all | CN | 257 | 0.9217 | 0.9172 |  |
| Theta | all | AA | 257 | 0.9230 | 0.9236 |  |
| Theta | all | hgcn_baseline | 257 | 0.9568 | 0.9572 | 2283 |
| Theta | all | hgcn_tuned | 257 | 0.9595 | 0.9543 | 6085 |
| Theta | VCI | template | 151 | 0.9866 | 0.9860 |  |
| Theta | VCI | CN | 151 | 0.9172 | 0.9126 |  |
| Theta | VCI | AA | 151 | 0.9185 | 0.9194 |  |
| Theta | VCI | hgcn_baseline | 151 | 0.9508 | 0.9521 | 2283 |
| Theta | VCI | hgcn_tuned | 151 | 0.9575 | 0.9546 | 6085 |
| Theta | MCI | template | 106 | 0.9974 | 0.9973 |  |
| Theta | MCI | CN | 106 | 0.9282 | 0.9237 |  |
| Theta | MCI | AA | 106 | 0.9294 | 0.9296 |  |
| Theta | MCI | hgcn_baseline | 106 | 0.9654 | 0.9645 | 2283 |
| Theta | MCI | hgcn_tuned | 106 | 0.9625 | 0.9540 | 6085 |
| Alpha | all | fhnn_tuned | 257 | 0.9609 | 0.9590 | 12169 |
| Alpha | all | fhnn_cfg00 | 257 | 0.9568 | 0.9555 | 2287 |
| Alpha | VCI | fhnn_tuned | 151 | 0.9563 | 0.9542 | 12169 |
| Alpha | VCI | fhnn_cfg00 | 151 | 0.9522 | 0.9506 | 2287 |
| Alpha | MCI | fhnn_tuned | 106 | 0.9674 | 0.9659 | 12169 |
| Alpha | MCI | fhnn_cfg00 | 106 | 0.9632 | 0.9624 | 2287 |
| Theta | all | fhnn_tuned | 257 | 0.9661 | 0.9613 | 12169 |
| Theta | all | fhnn_cfg00 | 257 | 0.9571 | 0.9556 | 2287 |
| Theta | VCI | fhnn_tuned | 151 | 0.9609 | 0.9561 | 12169 |
| Theta | VCI | fhnn_cfg00 | 151 | 0.9509 | 0.9498 | 2287 |
| Theta | MCI | fhnn_tuned | 106 | 0.9735 | 0.9687 | 12169 |
| Theta | MCI | fhnn_cfg00 | 106 | 0.9659 | 0.9637 | 2287 |

## Paired improvements over the common HGCN baseline

Intervals resample patients and retain all of each patient's recordings. Positive changes favor the tuned model.
The saved CSV files also contain graph-bootstrap intervals and comparisons with every simple reference.

| Band | Population | ROC-AUC change | 95% patient interval | AP change | 95% patient interval |
|---|---|---:|---|---:|---|
| Alpha | all | +0.0151 | [+0.0113, +0.0190] | +0.0130 | [+0.0086, +0.0175] |
| Alpha | VCI | +0.0161 | [+0.0109, +0.0215] | +0.0127 | [+0.0065, +0.0189] |
| Alpha | MCI | +0.0138 | [+0.0084, +0.0193] | +0.0135 | [+0.0071, +0.0199] |
| Theta | all | +0.0027 | [-0.0010, +0.0065] | -0.0029 | [-0.0075, +0.0018] |
| Theta | VCI | +0.0066 | [+0.0012, +0.0121] | +0.0024 | [-0.0033, +0.0085] |
| Theta | MCI | -0.0028 | [-0.0084, +0.0024] | -0.0105 | [-0.0187, -0.0029] |

## VCI site results

| Band | Site | Method | ROC-AUC | AP |
|---|---|---|---:|---:|
| Alpha | VCI_JHU | template | 0.9849 | 0.9852 |
| Alpha | VCI_JHU | CN | 0.9065 | 0.9011 |
| Alpha | VCI_JHU | AA | 0.9073 | 0.9068 |
| Alpha | VCI_JHU | hgcn_baseline | 0.9353 | 0.9368 |
| Alpha | VCI_JHU | hgcn_tuned | 0.9527 | 0.9528 |
| Alpha | VCI_UTH | template | 0.9967 | 0.9965 |
| Alpha | VCI_UTH | CN | 0.9233 | 0.9201 |
| Alpha | VCI_UTH | AA | 0.9247 | 0.9258 |
| Alpha | VCI_UTH | hgcn_baseline | 0.9620 | 0.9642 |
| Alpha | VCI_UTH | hgcn_tuned | 0.9759 | 0.9716 |
| Theta | VCI_JHU | template | 0.9807 | 0.9800 |
| Theta | VCI_JHU | CN | 0.9122 | 0.9077 |
| Theta | VCI_JHU | AA | 0.9139 | 0.9154 |
| Theta | VCI_JHU | hgcn_baseline | 0.9405 | 0.9435 |
| Theta | VCI_JHU | hgcn_tuned | 0.9491 | 0.9467 |
| Theta | VCI_UTH | template | 0.9960 | 0.9956 |
| Theta | VCI_UTH | CN | 0.9251 | 0.9204 |
| Theta | VCI_UTH | AA | 0.9260 | 0.9257 |
| Theta | VCI_UTH | hgcn_baseline | 0.9675 | 0.9660 |
| Theta | VCI_UTH | hgcn_tuned | 0.9708 | 0.9671 |

## Controlled MCI augmentation

The earlier controlled comparison trained with VCI only and with the same VCI patients plus MCI.
Both arms kept identical VCI-only validation patients, test patients, and evaluation pairs.
Its paired intervals included zero for both bands. We found no clear augmentation benefit under those baseline settings.

That experiment used common settings, rather than the later sweep winners.
Its validation cohort also differed from the aligned combined-cohort sweep. Compare augmentation arms within that controlled experiment.
See the [progress report](00_progress_report.md#controlled-mci-augmentation) for the aggregate table and uncertainty.

## Interpretation and limits

Compare HGCN with the group template before attributing high edge scores to patient-specific information.
A strong edge predictor need not preserve the information needed to classify cognition.
These results use one training seed and previously viewed test cases. The tuned model also has more parameters than the common baseline.

The archived FHNN rows come from Yash's saved reports. We did not retrain FHNN.
We included those rows only after verifying that our regenerated reference scores matched his reports.

## Archived Euclidean context

The archived seed-0 GCN rows matched all 18 shared-reference scores and their population counts exactly.
They use combined-cohort training, with separate VCI, MCI, and combined test summaries.
The [final overview](00_final_results_summary.md) shows their VCI scores beside HGCN and Yash's FHNN results.

These are descriptive archive comparisons. We did not independently replay every partner neural model.
GCN uses three intrinsic dimensions, while the hyperboloid models store three coordinates for two intrinsic dimensions.
Widths and tuning budgets differ. These results do not isolate geometry as the cause of any score difference.

The [full archived comparison](../results/final_evaluation/aim1/team_comparison.csv) and alignment record preserve the source evidence.

## Checks and saved evidence

- The evaluator verified the completed sweep, source fingerprints, selection ranking, job configuration, and checkpoint checksums.
- Recomputed validation metrics matched each selected checkpoint record before test scoring.
- Patient partitions were disjoint. Hidden test edges remained absent from encoder input.
- Every method scored the same positive and negative pairs for a recording.
- Training checkpoints, metrics, histories, and selection records stayed unchanged.
- An independent audit reloaded all 20 evaluated models and reproduced their test predictions and embedding geometry.
- The baseline and simple-reference results matched the original HGCN and archived FHNN reports.
- A restart skipped all ten cached fold groups and reproduced the aggregate metrics without retraining.

Local output folder: `HGCN/results/final_evaluation/aim1/`.
[Aggregate test metrics](../results/final_evaluation/aim1/summary.csv), [paired differences](../results/final_evaluation/aim1/paired_differences.csv), and [team comparison](../results/final_evaluation/aim1/comparison.csv) support this report.

## Inspect the final evaluation

```bash
uv run python HGCN/scripts/A1_04_final_evaluation.py status
```

The search status describes its validation-only jobs. This final-evaluation report records the completed test scoring.
