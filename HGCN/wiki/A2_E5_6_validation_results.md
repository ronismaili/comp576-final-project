# Aim 2 follow-up report

[Wiki home](index.md) | [Experiments 1-4](A2_E1_4_classifier_comparison_results.md) | [Experiment proposal](A2_E1_10_experiment_plan.md)

Date: 2026-12-02. Status: completed follow-up with exploratory limits.

## Main findings

Pairwise-distance features did not establish an improvement. The brain features strongly distinguish the two recording sites.
We completed permutation validation for both selected Alpha gradient-boosting procedures.
The results below separate cognitive prediction, site prediction, and statistical evidence.

![Cognitive scores, site scores, and site-controlled permutation distributions](A2_E5_6_validation_results.png)

## What we ran

We kept the same 71 VCI patients: 42 normal and 29 impaired by the one-month MoCA category.
We classify a patient as impaired when MoCA is below 26. These categories do not establish independent clinical diagnoses.
All clinical models used the existing five outer patient folds and original frozen HGCN encoders.

Those encoders learned from VCI and MCI graphs. Classifiers used only VCI patients with eligible MoCA labels.
Each evaluation patient stayed outside its encoder training and validation sets.
We preserved the earlier results and the active Aim 1 source, inputs, and configuration.

The full follow-up took about 21.9 minutes on this machine.
The process used one CPU thread at lower priority. It saved every completed classifier fit and permutation round.

## E5: distances between regions

Radii describe each region's distance from the hyperbolic origin. Pairwise distances describe relationships between regions within a patient.
We computed 4,005 unique distances from each patient's 90 region embeddings.
For each outer fold, its encoder supplied features for both classifier training and evaluation patients.

Inside three inner folds, we fitted scaling and PCA, then selected logistic settings.
PCA used 5 or 10 components. Logistic regression used C values of 0.01, 0.1, or 1.
We preserved the same training-only selection rule as the earlier comparisons.

| Features | Classifier | Balanced accuracy | 95% interval | ROC-AUC |
|---|---|---:|---|---:|
| Alpha radii, earlier comparison | Logistic regression | 55.7% | 44.2%-67.4% | 0.556 |
| Theta radii, earlier comparison | Logistic regression | 52.8% | 41.6%-64.5% | 0.512 |
| Alpha pair distances | PCA + logistic regression | 52.7% | 40.9%-64.4% | 0.566 |
| Theta pair distances | PCA + logistic regression | 55.6% | 44.1%-66.8% | 0.597 |

Both E5 intervals include 50%. Theta improved its point score relative to the matched radii classifier, but this comparison remains uncertain.
The experiment does not show that all pairwise representations fail. It tests this PCA and logistic procedure on the saved two-dimensional embeddings.

## E6: recording-site diagnostics

We trained separate classifiers to predict UTH versus JHU from brain features.
These models use site as their target. They do not predict cognitive impairment.

Their scalers and logistic settings use inner training splits. The outer patient assignments remain unchanged.

| Brain features | Site balanced accuracy | 95% interval | Site ROC-AUC |
|---|---:|---|---:|
| Alpha radii | 92.8% | 86.6%-98.5% | 0.955 |
| Alpha weighted graph | 86.4% | 78.3%-93.4% | 0.922 |
| Theta radii | 86.2% | 77.7%-94.1% | 0.935 |
| Theta weighted graph | 88.9% | 81.2%-95.7% | 0.967 |

Recording site alone predicted the MoCA category with 60.1% balanced accuracy and 0.597 ROC-AUC.
Its 95% balanced-accuracy interval was 48.2%-71.7%. It includes 50%.

JHU contributes 38 patients, with 19 in each cognitive category. UTH contributes 33 patients, including 10 impaired and 23 normal.
The brain features contain substantial site information. This does not prove that the cognitive classifier relies on site.

Site information can reflect acquisition, preprocessing, population differences, or a combination. These diagnostics do not isolate the cause.
We did not run site correction or ComBat in this stage. We also did not test transfer to an unseen site.

## Validation of the two selected Alpha classifiers

The earlier Alpha HGCN radii classifier reached 69.1% balanced accuracy with gradient boosting.
The weighted Alpha graph classifier reached 70.2%. The graph classifier does not use HGCN.

Both use fixed settings and a fixed probability threshold. They have no inner hyperparameter selection.
Both models used 200 boosting iterations, depth 2, learning rate 0.05, and L2 penalty 1.

Minimum leaf size was five. Both models used balanced class weights, seed 0, and no early stopping.
They predict impairment when its probability exceeds 0.5.

These tests assess the earlier predictions. They do not improve or change those predictions.
We checked that direct refitting reproduces every earlier prediction and score. We then omitted redundant inner fits during permutations.

Every shuffle refitted both classifiers using the shuffled training labels. Encoders and brain features stayed fixed.
These tests condition on the saved representations and partitions.

The primary scheme shuffles labels within each site and outer fold.
It preserves the cognitive class counts in the existing stratified outer partitions.
A sensitivity scheme shuffles labels within site only. It matches the earlier shared permutation protocol.

Each scheme used 1,000 shuffles. We report the primary result without choosing the more favorable scheme.
The test asks whether cognitive prediction exceeds the shuffled association while preserving the declared groups.
Because the shuffles preserve site differences in category frequency, their expected score need not equal 50%.

| Classifier | Shuffle scheme | Observed BA | Null mean BA | Extreme shuffles | Raw p | Bonferroni p (34) |
|---|---|---:|---:|---:|---:|---:|
| HGCN Alpha radii + boosting | Site + outer fold, primary | 69.1% | 51.7% | 11/1000 | 0.0120 | 0.4076 |
| Weighted Alpha graph + boosting | Site + outer fold, primary | 70.2% | 51.1% | 4/1000 | 0.0050 | 0.1698 |
| HGCN Alpha radii + boosting | Site only, sensitivity | 69.1% | 50.5% | 4/1000 | 0.0050 | 0.1698 |
| Weighted Alpha graph + boosting | Site only, sensitivity | 70.2% | 50.3% | 7/1000 | 0.0080 | 0.2717 |

An extreme shuffle reaches at least the observed balanced accuracy.
We compute p as (extreme shuffles + 1) / (1,000 + 1). Ties count as extreme.
ROC-AUC remains descriptive in this follow-up.

We adjust balanced-accuracy p-values with Bonferroni across 34 distinct reported MoCA procedures.
The count includes eight original baseline procedures and 24 E1-E4 rows, with two duplicate forest references removed.
It also includes the training-selected procedure, two E5 procedures, and the site-only cognitive procedure.

The adjustment covers this reported family. It does not cover every adaptive decision in the broader project.
We did not rerun the complete 24-procedure selector for each shuffle. Its earlier 53.4% score remains unchanged.

These tests concern association beyond the preserved groups. They do not test whether boosting significantly outperforms the original forest.

Neither Alpha procedure passes the specified primary correction at 0.05.
The earlier high point scores therefore remain leads. They do not establish reliable cognitive prediction after this correction.

## Stability and limits

The Alpha HGCN boosting score varies from 58.3% to 80.6% balanced accuracy across the five outer folds.
The weighted graph score varies from 52.1% to 86.1%. Small test groups contribute to this variation.
Intervals use 2,000 class-stratified resamples of the saved patient predictions.

They do not include all uncertainty from training and model selection.
We did not run permutation tests for the new E5 classifiers or the site diagnostics. Their scores remain exploratory.

The original M1-M4 suite still has its earlier 20-permutation pilot. This follow-up does not replace that suite.
We did not add patients, train new encoders, change embedding dimensions, or run E7-E10.
Repeated folds, more seeds, or more shuffles do not create new independent patients.

## Recommended next step

A small, training-only site-correction comparison is more informative than another broad classifier search.
Compare uncorrected Alpha radii with within-site standardization fitted only on training patients.
Keep the classifier and patient folds fixed. Never use evaluation MoCA labels to estimate correction parameters.

Correction might remove useful biological variation as well as unwanted site differences. Do not assume it will improve performance.
Keep independent replication as the stronger test of a selected cognitive classifier.

## Checks and saved evidence

- Five safety tests checked geodesic distances, isometry invariance, shuffle blocks, p-values, fixed-model replay, and damaged records.
- The short integration run passed restart checks. Completed fits and shuffle files kept their original timestamps.
- We checked all 35 new observed-fit records and independently replayed their aggregate scores.
- The full run saved 2,000 permutation rounds, with two model tests per round.
- The Aim 1 frozen source and input hashes remained unchanged.

Local evidence stays in `HGCN/results/aim2_followup/validation_e5_site/`.
[Observed scores](../results/aim2_followup/validation_e5_site/observed_summary.csv), [permutation results](../results/aim2_followup/validation_e5_site/permutation_summary.csv), and the fixed manifest support this report.
Patient-level features, labels, predictions, and fitted models remain ignored by Git.
Use `uv run python HGCN/scripts/A2_E5_6_validation.py status` to inspect the run state.

## Method references

[Scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.permutation_test_score.html) describes grouped label permutations with model refitting.
[NIST](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm) explains the Bonferroni inequality for a specified comparison family.
The [experiment proposal](A2_E1_10_experiment_plan.md) links the research behind the geometric features and site diagnostics.
