# E17: Does direct classification improve six-month impairment prediction?

[Wiki home](index.md) | [Follow-up summary](A2_E15_18_results_summary.md) | [Protocol](A2_E15_18_execution_protocol.md)

Status: completed experiments, prediction audits, and restart checks. Date: 2026-12-05.

## Finding

Direct classification changed functional-region BA by -1.62 percentage points versus ridge score conversion.
The paired 95% interval was [-13.78, +10.42] percentage points.
Logistic regression targets the impairment category. Ridge targets the continuous MoCA score and uses a fixed cutoff afterward.

## Primary new-seed results

| Features | Procedure | BA | 95% patient interval | AUC | MAE | JHU BA | UTH BA |
|---|---|---:|---|---:|---:|---:|---:|
| Functional 52 regions | ridge | 60.2% | 49.4%–71.3% | 0.626 | 2.970 | 61.9% | 45.8% |
| All 90 regions | logistic | 55.4% | 44.3%–67.7% | 0.534 | — | 58.1% | 40.6% |
| Functional 52 regions | logistic | 58.6% | 47.5%–70.4% | 0.601 | — | 63.1% | 39.6% |

## Paired comparisons

| Comparison | BA change, pp | 95% interval, pp | MAE change | 95% MAE interval | JHU change, pp | UTH change, pp |
|---|---:|---|---:|---|---:|---:|
| 52 minus 90 regions, logistic | +3.12 | [-4.63, +10.53] | — | — | +5.00 | -1.04 |
| Logistic minus ridge, 52 regions | -1.62 | [-13.78, +10.42] | — | — | +1.11 | -6.25 |

## Shared design and limits

All results use the same 52 VCI patients with one-month inputs and six-month scores. Sixteen patients have six-month impairment.
JHU contributes 32 patients, including 12 impaired patients. UTH contributes 20 patients, including four impaired patients.
Site-specific class results can change substantially with one patient.
Five patient folds separate outer evaluation patients from encoder training, checkpoint selection, and classifier fitting.

These patient folds contain both known sites. They do not test transfer to an unseen hospital.

Each Alpha encoder uses the original 90-node graphs and two intrinsic embedding dimensions.
The encoder stores three hyperboloid coordinates per region. Tangent projection supplies two classifier features per region.
All-region classifiers use 180 features. Functional-region classifiers use 104 features.

The functional mask changes classifier inputs after embedding. It does not remove regions from encoder graphs.

Seed zero supplies historical context. The primary results average performance across new seeds one, two, and three.
Reported graph scores average three separately evaluated seed results.
The same patients appear across seeds. Seeds do not add independent patients, and we do not select the best seed.

Ridge repeats original M4 score regression. It selects alpha by three-fold inner mean absolute error.
Regression predicts impairment below 25.5. The true six-month class uses MoCA below 26.
Direct logistic regression selects C by pooled inner balanced accuracy, then AUC, then fixed candidate order.

The scaler uses each inner training split. Outer evaluation labels never select parameters.

Encoders remain fixed during inner classifier selection. Inner validation patients can inform unsupervised encoder training within the outer training partition.
The ridge target normalization repeats the original outer-training affine scale. These rules preserve the historical comparison.

Intervals use 2,000 class-stratified patient resamples. Each resample retains all seeds and paired procedures.
The intervals condition on saved fits. They exclude earlier experiment selection and uncertainty from fitting a new training population.
The same patients informed earlier experiments. All findings remain exploratory.

## Evidence

The workflow saved each encoder and outer classifier with an integrity record.
The final audit re-encoded 20 checkpoints and refit all 645 outer classifier jobs.
Historical ridge predictions matched E13 and E14. Original protected artifacts remained unchanged.

Local aggregate files: `HGCN/results/subnetwork_followup/E17/per_seed_metrics.csv` and `paired_changes.csv`.
Private patient predictions, embeddings, and fitted models remain ignored by Git.

![E17 aggregate results](A2_E17_six_month_classifier_results.png)
