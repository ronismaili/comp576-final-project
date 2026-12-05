# E16: Do functional regions outperform equal-size random region sets?

[Wiki home](index.md) | [Follow-up summary](A2_E15_18_results_summary.md) | [Protocol](A2_E15_18_execution_protocol.md)

Status: completed experiments, prediction audits, and restart checks. Date: 2026-12-05.

## Finding

The functional mask reached 60.2% mean balanced accuracy across new seeds.
The median result from 25 random masks was 54.6%.
2 of 25 random masks matched or exceeded the functional-mask result.

Each random mask contains 26 bilateral pairs. This preserves the functional mask's region count and paired-side structure.
The fixed masks do not use outcomes. All masks reuse the same encoders, patient folds, and ridge procedure.
Functional membership remains a plausible lead in this diagnostic.

This is a region-count diagnostic, not a formal significance test. We did not select the best random mask.

| Mask | Mean BA across new seeds | Mean MAE |
|---|---:|---:|
| functional | 60.2% | 2.970 |
| random00 | 51.5% | 2.955 |
| random01 | 54.3% | 2.885 |
| random02 | 53.1% | 2.990 |
| random03 | 56.5% | 2.842 |
| random04 | 51.3% | 2.854 |
| random05 | 56.5% | 2.993 |
| random06 | 46.4% | 2.948 |
| random07 | 55.7% | 2.869 |
| random08 | 53.6% | 2.963 |
| random09 | 60.3% | 2.835 |
| random10 | 57.2% | 2.850 |
| random11 | 57.2% | 2.817 |
| random12 | 57.3% | 2.967 |
| random13 | 60.2% | 2.797 |
| random14 | 59.6% | 2.853 |
| random15 | 53.5% | 2.964 |
| random16 | 55.9% | 2.829 |
| random17 | 50.5% | 2.997 |
| random18 | 54.6% | 2.759 |
| random19 | 59.0% | 2.763 |
| random20 | 53.0% | 3.016 |
| random21 | 51.5% | 2.950 |
| random22 | 55.7% | 2.799 |
| random23 | 49.2% | 3.107 |
| random24 | 53.4% | 3.029 |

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

Local aggregate files: `HGCN/results/subnetwork_followup/E16/per_seed_metrics.csv` and `region_count_comparison.csv`.
Private patient predictions, embeddings, and fitted models remain ignored by Git.

![E16 aggregate results](A2_E16_region_count_controls_results.png)
