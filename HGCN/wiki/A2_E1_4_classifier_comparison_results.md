# Aim 2 experiments 1-4: results

[Wiki home](index.md) | [Experiment proposal](A2_E1_10_experiment_plan.md) | [Progress report](00_progress_report.md)

Date: 2026-12-02. Status: completed exploratory comparisons, without permutation inference.

## What ran

We ran 24 planned procedures across five outer patient folds. This produced 120 saved outer fits and one additional training-selected result.
Each procedure can include several inner fits. The 120 count excludes those inner fits.
All procedures used the same 71 VCI patients: 42 normal and 29 impaired by the one-month MoCA category.
We reused the original fold-specific HGCN embeddings. We did not train new encoders or use the Aim 1 sweep winners.
Classifiers used three inner folds to select settings. Threshold selection also used inner predictions only.
Each outer evaluation patient stayed outside its encoder training and validation sets.
The run used one CPU thread at lower process priority. It finished in about 2.1 minutes on this machine.

## Main findings

Alpha radii with gradient boosting reached 69.1% balanced accuracy and 0.738 ROC-AUC.
The original Alpha random forest reached 54.7% balanced accuracy and 0.637 ROC-AUC.
This is an observed difference between classifiers using the same HGCN features.
Weighted Alpha graph features with gradient boosting reached 70.2% balanced accuracy and 0.704 ROC-AUC.
This connectivity-only result reproduces the leading exploratory result from Yash's wiki. It does not establish an HGCN improvement.
Combining graph features with radii reached 63.8% balanced accuracy with gradient boosting. The combination did not improve on either input alone.
Alpha/Theta fusion did not improve on Alpha alone with the matched linear classifiers.

## Selection stability

The training-selected procedure chose among the 24 planned procedures using inner validation scores within each outer training partition.
It reached 53.4% balanced accuracy, with a 95% interval of 41.7%-65.0%, and 0.556 ROC-AUC.
Its selected procedure changed across outer folds. This result does not establish reliable improvement above chance.
The individual 69.1% and 70.2% results remain exploratory comparisons. Selecting the largest outer score can overstate performance.
No permutation tests or correction for these comparisons ran. The confidence intervals do not account for selecting the best procedure.
They describe resampling the saved patient predictions. They do not include all uncertainty from fitting the models.
The population already informed earlier development. Independent replication remains necessary.

## Results for all planned procedures

BA means balanced accuracy. ROC-AUC uses continuous scores. Impairment is the positive class.

| Experiment | Features | Classifier | BA | ROC-AUC |
|---|---|---|---:|---:|
| reference | Alpha radii | Original forest | 54.7% | 0.637 |
| E1 | Alpha radii | Logistic regression | 55.7% | 0.556 |
| E1 | Alpha radii | Shrinkage LDA | 55.7% | 0.556 |
| E1 | Alpha radii | Small forest | 56.4% | 0.638 |
| E2 | Alpha radii | Original forest + threshold selection | 56.6% | 0.637 |
| E4 | Alpha graph summaries | Logistic regression | 57.9% | 0.589 |
| E4 | Alpha graph summaries | Gradient boosting | 70.2% | 0.704 |
| E4 | Alpha radii | Gradient boosting | 69.1% | 0.738 |
| E4 | Alpha graph + radii | Logistic regression | 51.0% | 0.540 |
| E4 | Alpha graph + radii | Gradient boosting | 63.8% | 0.707 |
| E4 | Alpha PLV edges | PCA + logistic regression | 56.2% | 0.594 |
| reference | Theta radii | Original forest | 52.4% | 0.443 |
| E1 | Theta radii | Logistic regression | 52.8% | 0.512 |
| E1 | Theta radii | Shrinkage LDA | 56.9% | 0.493 |
| E1 | Theta radii | Small forest | 49.4% | 0.433 |
| E2 | Theta radii | Original forest + threshold selection | 43.1% | 0.443 |
| E4 | Theta graph summaries | Logistic regression | 52.1% | 0.491 |
| E4 | Theta graph summaries | Gradient boosting | 47.0% | 0.426 |
| E4 | Theta radii | Gradient boosting | 51.2% | 0.429 |
| E4 | Theta graph + radii | Logistic regression | 45.2% | 0.474 |
| E4 | Theta graph + radii | Gradient boosting | 41.3% | 0.370 |
| E4 | Theta PLV edges | PCA + logistic regression | 50.5% | 0.540 |
| E3 | Alpha + Theta radii | Logistic regression | 52.8% | 0.535 |
| E3 | Alpha + Theta radii | Shrinkage LDA | 49.4% | 0.506 |
| Training selection | Select inside training | Select inside training | 53.4% | 0.556 |

## Sensitivity and site checks

Alpha forest threshold selection increased sensitivity from 37.9% to 65.5%. Specificity fell from 71.4% to 47.6%.
Its balanced accuracy increased from 54.7% to 56.6%. Its ROC-AUC stayed at 0.637 because the ranking did not change.
Threshold selection reduced Theta balanced accuracy from 52.4% to 43.1%. It did not help consistently.
Alpha radii with gradient boosting reached 63.2% balanced accuracy at JHU and 79.1% at UTH.
These small site subsets do not establish a significant site difference. Mixed-site folds do not test transfer to an unseen site.

## Validation and saved evidence

- Both original forests reproduced all saved baseline predictions, scores, and confidence intervals.
- Weighted graph features matched Yash's feature implementation.
- Four safety tests checked known graph values, training-only transforms, label separation, and checkpoint integrity.
- An independent check verified 120 completion records, disjoint patient roles, inner selections, and all 25 metric rows.
- The Aim 1 source and data fingerprints remained unchanged. Its sweep continued separately.

Local results remain under `HGCN/results/aim2_experiments/exp1_4/`.
[The aggregate report](../results/aim2_experiments/exp1_4/report.md) and [summary table](../results/aim2_experiments/exp1_4/summary.csv) give the complete output.
Patient-level features, predictions, labels, and fitted models remain ignored by Git.
See [the running guide](00_running_experiments.md#aim-2-experiments-1-4) for commands and recovery.
See [the proposal](A2_E1_10_experiment_plan.md) for research sources and remaining experiments.

## Interpretation for the team

Gradient boosting on Alpha radii is a candidate for further validation. We do not yet call it a confirmed better classifier.
Another broad classifier search would increase selection risk. Validate the planned selection procedure before making a final performance claim.
