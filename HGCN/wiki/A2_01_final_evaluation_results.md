# Aim 2: final standard-pipeline findings

[Wiki home](index.md) | [Evaluation protocol](A2_01_final_evaluation_protocol.md)

Status: completed observed comparisons and 1,000 within-site permutation rounds.
Date: 2026-12-03 17:36 CST.

## Main findings

The original HGCN readouts reached 46.5%–54.7% balanced accuracy across both bands.
The highest HGCN point score was 54.7%, from Alpha M1.
No fixed HGCN readout exceeded the within-site label-shuffle null after Holm correction.

The highest control point score was 65.0%, from Theta raw_SVM.
None of the raw-connectivity or degree controls passed the 16-cell Holm correction.
These controls use ordinary connectivity or node counts, without HGCN embeddings.

The 1,000 shuffles refine the statistical evaluation. They do not retrain the encoders or improve their classification scores.
Earlier exploratory maxima remain separate findings. E11 did not reproduce the Theta density lead across new training seeds.

## What we finalized

We retained the original 71 VCI patients and the binary one-month MoCA target: normal at 26 or higher, impaired below 26.
The source categories contain 42 normal, 25 mild, and four patients in the project's severe group.
The shared binary target combines the two impaired categories. The project description allows this fallback for a small lowest group.
The evaluation used the same five patient folds. Every patient supplied one outer-fold prediction per procedure.

The original baseline encoders stayed frozen. They excluded each outer evaluation patient from pretraining and encoder validation.

The global Aim 1 sweep winner did not enter this classification evaluation.
Clinical classification used each patient's full visit-1 graph. The task predicted cognitive labels, so it did not hide graph edges at inference.

## Fixed procedures

| ID | Input | Classifier | Purpose |
|---|---|---|---|
| M3 | Sum of corresponding-region hyperbolic distances | Geodesic-kernel SVM | Original primary readout |
| M1 | 90 regional radii | Random forest | Original radius-feature readout |
| M4 | 180 tangent coordinates | Logistic regression | Alternative coordinate readout |
| M2 | 90 regional radii | RBF-SVM | Original nonlinear radius readout |
| raw_RF / raw_SVM | 4,005 full PLV values | Matched RF / RBF-SVM | Test connectivity without HGCN |
| degree_RF / degree_SVM | 90 node degrees from the full binary graph | Matched RF / RBF-SVM | Test simple hub counts |
| majority | Training-majority class | Constant prediction | Minimum reference |

Random forests used 500 trees and balanced class weights. SVM and logistic settings used the original inner three-fold selection.
The controls reused the same RF and RBF-SVM functions as M1 and M2. No new classifier grid or threshold search ran.
Scalers fitted within the classifier training pipeline. M3 used the shared outer-training distance normalization.

Frozen encoder representations make this a conditional classifier analysis. It is not fully nested encoder selection inside every inner split.

## Results

![Observed balanced accuracy and permutation nulls](A2_01_final_evaluation_results.png)

Gray boxes show the middle 50% of shuffled-label scores. Blue points and bars show observed scores and 95% patient-bootstrap intervals.
Black whiskers use 1.5 times the interquartile range. The permutation test uses all 1,000 rounds, including outliers omitted from the plot.

Intervals resample patients within target class. Fold standard deviations are descriptive, not confidence intervals.
These intervals condition on the saved fits. They exclude encoder-training randomness and earlier experiment selection.
Holm correction below covers the 16 fixed procedure/band cells. The majority reference has no permutation test.

| Band | Procedure | Balanced accuracy | 95% patient interval | Macro-F1 | ROC-AUC | Permutation p | Holm p, 16 cells |
|---|---|---:|---|---:|---:|---:|---:|
| Alpha | M1 | 54.7% | 43.7%–65.8% | 0.545 | 0.637 | 0.2917 | 1.0000 |
| Alpha | M2 | 50.3% | 38.7%–62.0% | 0.501 | 0.527 | 0.4086 | 1.0000 |
| Alpha | M3 | 52.3% | 40.6%–64.0% | 0.522 | 0.484 | 0.3676 | 1.0000 |
| Alpha | M4 | 48.7% | 36.9%–60.8% | 0.487 | 0.469 | 0.6294 | 1.0000 |
| Alpha | degree_RF | 54.6% | 43.0%–66.1% | 0.546 | 0.607 | 0.2957 | 1.0000 |
| Alpha | degree_SVM | 45.3% | 33.7%–56.3% | 0.418 | 0.500 | 0.7273 | 1.0000 |
| Alpha | majority | 50.0% | 50.0%–50.0% | 0.372 | 0.500 | — | — |
| Alpha | raw_RF | 55.2% | 44.2%–66.9% | 0.552 | 0.668 | 0.2937 | 1.0000 |
| Alpha | raw_SVM | 51.1% | 40.0%–62.1% | 0.510 | 0.624 | 0.3846 | 1.0000 |
| Theta | M1 | 52.4% | 41.4%–63.4% | 0.517 | 0.443 | 0.3886 | 1.0000 |
| Theta | M2 | 46.5% | 35.4%–57.6% | 0.434 | 0.510 | 0.6464 | 1.0000 |
| Theta | M3 | 52.9% | 41.7%–63.3% | 0.488 | 0.500 | 0.3007 | 1.0000 |
| Theta | M4 | 51.1% | 39.7%–62.8% | 0.510 | 0.502 | 0.4835 | 1.0000 |
| Theta | degree_RF | 39.0% | 29.6%–48.4% | 0.371 | 0.365 | 0.9391 | 1.0000 |
| Theta | degree_SVM | 48.8% | 37.2%–60.3% | 0.444 | 0.502 | 0.5145 | 1.0000 |
| Theta | majority | 50.0% | 50.0%–50.0% | 0.372 | 0.500 | — | — |
| Theta | raw_RF | 62.8% | 51.8%–73.9% | 0.629 | 0.563 | 0.0529 | 0.7942 |
| Theta | raw_SVM | 65.0% | 53.9%–75.5% | 0.650 | 0.589 | 0.0110 | 0.1758 |

## Confusion matrices and site results

Impaired is the positive class. TN and FP describe normal patients. FN and TP describe impaired patients.

| Band | Procedure | TN | FP | FN | TP | Sensitivity | Specificity | JHU BA | UTH BA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Alpha | M1 | 30 | 12 | 18 | 11 | 37.9% | 71.4% | 52.6% | 57.0% |
| Alpha | M2 | 22 | 20 | 15 | 14 | 48.3% | 52.4% | 47.4% | 50.4% |
| Alpha | M3 | 28 | 14 | 18 | 11 | 37.9% | 66.7% | 60.5% | 43.3% |
| Alpha | M4 | 25 | 17 | 18 | 11 | 37.9% | 59.5% | 50.0% | 45.4% |
| Alpha | degree_RF | 27 | 15 | 16 | 13 | 44.8% | 64.3% | 52.6% | 54.8% |
| Alpha | degree_SVM | 12 | 30 | 11 | 18 | 62.1% | 28.6% | 47.4% | 43.0% |
| Alpha | majority | 42 | 0 | 29 | 0 | 0.0% | 100.0% | 50.0% | 50.0% |
| Alpha | raw_RF | 29 | 13 | 17 | 12 | 41.4% | 69.0% | 50.0% | 50.7% |
| Alpha | raw_SVM | 27 | 15 | 18 | 11 | 37.9% | 64.3% | 47.4% | 46.3% |
| Theta | M1 | 31 | 11 | 20 | 9 | 31.0% | 73.8% | 52.6% | 43.5% |
| Theta | M2 | 13 | 29 | 11 | 18 | 62.1% | 31.0% | 44.7% | 47.4% |
| Theta | M3 | 14 | 28 | 8 | 21 | 72.4% | 33.3% | 50.0% | 54.6% |
| Theta | M4 | 27 | 15 | 18 | 11 | 37.9% | 64.3% | 52.6% | 39.1% |
| Theta | degree_RF | 27 | 15 | 25 | 4 | 13.8% | 64.3% | 34.2% | 42.0% |
| Theta | degree_SVM | 12 | 30 | 9 | 20 | 69.0% | 28.6% | 47.4% | 47.4% |
| Theta | majority | 42 | 0 | 29 | 0 | 0.0% | 100.0% | 50.0% | 50.0% |
| Theta | raw_RF | 31 | 11 | 14 | 15 | 51.7% | 73.8% | 65.8% | 45.7% |
| Theta | raw_SVM | 30 | 12 | 12 | 17 | 58.6% | 71.4% | 73.7% | 41.3% |

## Radius versus degree

For each patient, we correlated the 90 radii with the 90 binary node degrees using that patient's held-out fold encoder.
This diagnostic uses no cognitive labels. Correlation alone does not establish that radius adds clinical information.

| Band | Median Spearman correlation | Interquartile range |
|---|---:|---|
| Alpha | -0.724 | [-0.777, -0.685] |
| Theta | -0.760 | [-0.793, -0.693] |

## Statistical scope and limits

Each permutation shuffled the target labels within site. It preserved site-specific class counts and reran all label-dependent classifier selection.
The encoders used no cognitive labels, so we kept them frozen during these shuffles.
Every final procedure used 1,000 shuffles. The first 20 HGCN shuffle results reproduced the earlier pilot exactly.

The Holm family contains these 16 standard-pipeline cells. It does not correct the entire adaptive E1-E11 exploration.
The population already informed earlier development. These final findings therefore remain exploratory and need independent replication.

A non-significant result does not prove that brain connectivity contains no cognitive information.
Results concern patients from the two known sites. Generalization to another hospital remains untested.

The original patient folds used available MoCA categories for stratification.
Shared within-site shuffles do not preserve class counts within each fold.
This analysis follows the shared reference procedure, rather than an exact conditional test of those fold strata.
Earlier selected-classifier analyses also reported within-site-and-fold shuffles. They address a narrower, separate procedure family.

## Computation

Each round refitted 80 outer-fold classifiers. The 1,000 rounds therefore required 80,000 outer fits, plus the declared inner searches.
Two low-priority workers each used one CPU thread. The first and last saved rounds were 70.8 minutes apart.
This time span includes any interruptions. Saved rounds allowed the process to resume without discarding completed work.

## Earlier experiments

The E1-E11 experiments remain separate exploratory analyses. Their largest outer-fold scores do not replace the fixed standard-pipeline results.
The Theta density lead failed its new-seed stability check. Larger dimensions, tested fine-tuning, and contrastive pretraining did not establish improvement.
[E7-E10 summary](A2_E7_10_encoder_comparison_results.md) and [E11 stability report](A2_E11_theta_density_stability_results.md) preserve those results.

## Checks and evidence

- Frozen feature provenance and patient roles passed verification.
- All original M1-M4 observed predictions and scores matched the earlier pilot.
- Each shuffled round saved its statistics and integrity signature before the next progress update.
- Every clinical scaler and classifier excluded its outer evaluation patients.
- The final tables include majority, raw-connectivity, and binary-degree controls.
- An independent audit refitted all 90 observed fold groups and reproduced their predictions and scores.
- The audit verified all 1,000 round signatures, shuffled label hashes, site counts, metrics, and Holm calculations.
- An independent replay of round 500 reproduced every procedure score.
- A restart reused all observed fits and permutation rounds without changing those saved artifacts.
- All 45 HGCN tests passed.

Local output folder: `HGCN/results/final_evaluation/aim2/`.
[Final metrics](../results/final_evaluation/aim2/summary.csv), [confusion counts](../results/final_evaluation/aim2/confusion.csv), and [permutation nulls](../results/final_evaluation/aim2/permutation_null.csv) support this report.
Patient-level features, labels, and predictions remain under ignored results.
