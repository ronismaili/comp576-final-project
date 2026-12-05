# E18: Do functional embeddings add value beyond one-month MoCA?

[Wiki home](index.md) | [Follow-up summary](A2_E15_18_results_summary.md) | [Protocol](A2_E15_18_execution_protocol.md)

Status: completed experiments, prediction audits, and restart checks. Date: 2026-12-05.

## Finding

Adding these graph features did not improve either fixed procedure over one-month MoCA alone.
The conclusion applies to these features and procedures.

## Primary comparisons

Each combined model uses the same fitting rule as its MoCA-only counterpart.
A positive BA change favors combined features. A negative MAE change favors combined features.

| Comparison | BA change, pp | 95% interval, pp | MAE change | 95% MAE interval | JHU change, pp | UTH change, pp |
|---|---:|---|---:|---|---:|---:|
| Graph + MoCA minus MoCA, ridge | -13.31 | [-26.97, +1.39] | +0.714 | [+0.214, +1.260] | -6.67 | -34.38 |
| Graph + MoCA minus MoCA, logistic | -18.63 | [-32.87, -4.75] | — | — | -14.72 | -37.50 |
| Graph + MoCA ridge minus linear MoCA | -13.31 | [-26.97, +1.39] | +0.732 | [+0.201, +1.312] | -6.67 | -34.38 |

## Primary new-seed results

| Features | Procedure | BA | 95% patient interval | AUC | MAE | JHU BA | UTH BA |
|---|---|---:|---|---:|---:|---:|---:|
| Linear MoCA reference | reference | 80.6% | 68.1%–91.3% | 0.843 | 2.117 | 77.5% | 84.4% |
| One-month MoCA only | ridge | 80.6% | 68.1%–91.3% | 0.855 | 2.135 | 77.5% | 84.4% |
| Functional 52 regions | ridge | 60.2% | 49.4%–71.3% | 0.626 | 2.970 | 61.9% | 45.8% |
| 52 regions + one-month MoCA | ridge | 67.2% | 55.2%–79.3% | 0.692 | 2.849 | 70.8% | 50.0% |
| One-month MoCA only | logistic | 80.6% | 68.4%–91.3% | 0.838 | — | 80.0% | 81.2% |
| Functional 52 regions | logistic | 58.6% | 47.5%–70.4% | 0.601 | — | 63.1% | 39.6% |
| 52 regions + one-month MoCA | logistic | 61.9% | 50.8%–73.1% | 0.621 | — | 65.3% | 43.8% |

The linear MoCA reference uses only the one-month score. It remains a separate simple reference.
Clinical models require no encoder. Their scores do not change across encoder seeds.
The combined ridge model has 105 inputs: 104 tangent features plus one-month MoCA.
The combined logistic model has the same 105 inputs.

## Other clinical references

| Features | Procedure | BA | 95% patient interval | AUC | MAE | JHU BA | UTH BA |
|---|---|---:|---|---:|---:|---:|---:|
| Carry forward one-month MoCA | reference | 76.4% | 63.9%–88.2% | 0.855 | 2.250 | 72.5% | 81.2% |
| Training mean | reference | 50.0% | 50.0%–50.0% | 0.422 | 2.946 | 50.0% | 50.0% |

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

Local aggregate files: `HGCN/results/subnetwork_followup/E18/per_seed_metrics.csv` and `paired_changes.csv`.
Private patient predictions, embeddings, and fitted models remain ignored by Git.

![E18 aggregate results](A2_E18_subnetwork_moca_added_value_results.png)
