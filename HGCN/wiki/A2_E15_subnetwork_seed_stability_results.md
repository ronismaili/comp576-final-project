# E15: Does the functional-region lead survive new training seeds?

[Wiki home](index.md) | [Follow-up summary](A2_E15_18_results_summary.md) | [Protocol](A2_E15_18_execution_protocol.md)

Status: completed experiments, prediction audits, and restart checks. Date: 2026-12-05.

## Finding

The functional readout changed balanced accuracy by +5.32 percentage points across the three new seeds.
The paired 95% interval was [-2.08, +12.62] percentage points.
All three new seeds produced positive BA changes. The interval still includes zero.
The mean change was positive at JHU and negative at UTH. The declared stability gate did not pass.

The historical seed-zero result does not determine the primary conclusion.

## Primary new-seed results

| Features | Procedure | BA | 95% patient interval | AUC | MAE | JHU BA | UTH BA |
|---|---|---:|---|---:|---:|---:|---:|
| All 90 regions | ridge | 54.9% | 44.2%–66.2% | 0.599 | 2.901 | 51.4% | 53.1% |
| Functional 52 regions | ridge | 60.2% | 49.4%–71.3% | 0.626 | 2.970 | 61.9% | 45.8% |

## Individual encoder seeds

| Seed | Role | All-region BA | Functional BA | Change, pp | All-region MAE | Functional MAE |
|---|---|---:|---:|---:|---:|---:|
| 0 | historical | 62.2% | 68.4% | +6.25 | 3.056 | 2.905 |
| 1 | new | 52.8% | 54.5% | +1.74 | 2.961 | 3.042 |
| 2 | new | 54.5% | 66.7% | +12.15 | 2.908 | 2.896 |
| 3 | new | 57.3% | 59.4% | +2.08 | 2.832 | 2.973 |

## Paired comparisons

| Comparison | BA change, pp | 95% interval, pp | MAE change | 95% MAE interval | JHU change, pp | UTH change, pp |
|---|---:|---|---:|---|---:|---:|
| 52 minus 90 regions, new-seed mean | +5.32 | [-2.08, +12.62] | +0.070 | [-0.130, +0.274] | +10.56 | -7.29 |
| 52 minus 90 regions, all four seeds | +5.56 | [-1.39, +12.85] | +0.015 | [-0.174, +0.220] | +10.62 | -6.25 |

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

Local aggregate files: `HGCN/results/subnetwork_followup/E15/per_seed_metrics.csv` and `paired_changes.csv`.
Private patient predictions, embeddings, and fitted models remain ignored by Git.

![E15 aggregate results](A2_E15_subnetwork_seed_stability_results.png)
