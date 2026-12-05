# Final HGCN findings

Latest E15–E18 findings: [functional-subnetwork stability and clinical value](A2_E15_18_results_summary.md).

Later E12-E14 findings: [classifier sweeps, six-month prediction, and subnetworks](A2_E12_14_results_summary.md).
This page preserves the earlier fixed-baseline findings.

[Wiki home](index.md) | [What we tested and why](00_results_explained.md)

Snapshot: **2026-12-03 17:36 CST**. The HGCN Aim 1 evaluation and fixed Aim 2 analysis are complete.

## Aim 1: predicting hidden connections

The sweep completed 390 training jobs. Validation selected cfg051 for Alpha and cfg032 for Theta.
We evaluated the saved selected and common-baseline checkpoints on the fixed test pairs. We did not retrain them.
Paired patient-bootstrap ROC-AUC improvement intervals excluded zero for both bands in this follow-up comparison.

| Method | Alpha VCI ROC-AUC | Alpha AP | Theta VCI ROC-AUC | Theta AP |
|---|---:|---:|---:|---:|
| HGCN common baseline | 0.9456 | 0.9473 | 0.9508 | 0.9521 |
| HGCN tuned | 0.9617 | 0.9600 | 0.9575 | 0.9546 |
| FHNN tuned, archived | 0.9563 | 0.9542 | 0.9609 | 0.9561 |
| GCN h24, archived seed 0 | 0.9655 | 0.9650 | 0.9648 | 0.9647 |
| GCN h128, archived seed 0 | 0.9642 | 0.9635 | 0.9637 | 0.9639 |
| Group template | 0.9894 | 0.9895 | 0.9866 | 0.9860 |

The VCI evaluation contains 151 recordings from 79 patients. Each recording contributes the same fixed positive and negative pairs across methods.
The group template remains stronger. High edge scores therefore do not establish useful patient-specific cognitive information.

The GCN archive matched all 18 shared-reference cells and their population counts exactly. FHNN rows use Yash's authoritative archived reports.
Partner rows remain descriptive archive comparisons. We did not independently replay all partner neural models.
HGCN and FHNN store three hyperboloid coordinates with two free dimensions. GCN uses three free Euclidean dimensions.

GCN used common settings at two widths. The model widths, parameter counts, and search budgets differ.

The controlled VCI-only versus VCI-plus-MCI experiment showed no clear augmentation benefit under the common baseline settings.
Its paired intervals included zero. It did not test augmentation under the later sweep winners.

These partitions informed earlier development. The final scores describe a follow-up comparison, rather than a new untouched evaluation population.
[Aim 1 report](A1_04_final_evaluation_results.md) contains paired intervals, site results, checks, and complete cohort tables.

The later [Delta-band follow-up](A1_05_delta_band_results.md) reached 0.9540 VCI ROC-AUC with the common baseline settings.
Delta did not receive a sweep or cognitive-classification evaluation.

## Aim 2: classifying cognitive categories

We retained 71 VCI patients, the one-month MoCA cutoff, and the original five patient folds.
Each outer evaluation patient stayed outside encoder training, encoder validation, and classifier fitting.
The fixed baseline encoders remained separate from global sweep winners.

| Band | HGCN readout | Balanced accuracy | 95% patient interval | ROC-AUC | Holm p, 16 cells |
|---|---|---:|---|---:|---:|
| Alpha | M1 | 54.7% | 43.7%–65.8% | 0.637 | 1.0000 |
| Alpha | M2 | 50.3% | 38.7%–62.0% | 0.527 | 1.0000 |
| Alpha | M3 | 52.3% | 40.6%–64.0% | 0.484 | 1.0000 |
| Alpha | M4 | 48.7% | 36.9%–60.8% | 0.469 | 1.0000 |
| Theta | M1 | 52.4% | 41.4%–63.4% | 0.443 | 1.0000 |
| Theta | M2 | 46.5% | 35.4%–57.6% | 0.510 | 1.0000 |
| Theta | M3 | 52.9% | 41.7%–63.3% | 0.500 | 1.0000 |
| Theta | M4 | 51.1% | 39.7%–62.8% | 0.502 | 1.0000 |

No fixed HGCN readout exceeded the within-site label-shuffle null after Holm correction.
None of the raw-connectivity or degree controls passed the 16-cell Holm correction.

The highest raw/degree control point score was 65.0%, from Theta raw_SVM.
We report every fixed procedure, rather than treating this maximum as a newly validated clinical model.

Every procedure completed 1,000 within-site target-label shuffles. Every shuffle repeated label-dependent classifier selection.
Holm correction covers 16 fixed procedure/band cells. It does not cover the complete adaptive E1-E11 exploration.

The population already informed development. These findings need independent replication before clinical claims.
Results concern patients from the two known sites. Generalization to another hospital remains untested.

Radii strongly tracked node degree: median Spearman correlations were -0.724 for Alpha and -0.760 for Theta.
This describes network structure, not additional clinical information.
The E11 follow-up also failed to reproduce the original Theta density improvement across new encoder seeds.

[Aim 2 report](A2_01_final_evaluation_results.md) contains all controls, confusion matrices, site results, null distributions, and limits.
[What we tested and why](00_results_explained.md) explains M1-M4, the data splits, and E1-E11 in plain language.

## Team classification context

These archived one-month tables use 71 patients, including 42 normal and 29 impaired patients.
The GCN clinical archive uses hidden width 128. The HGCN baseline uses width 24, so this is not a geometry-only experiment.
FHNN clinical features use globally Aim-1-selected encoders. HGCN retains the original fixed baseline encoders.

The encoder-selection scopes therefore differ. The archived clinical table does not establish an independent comparison of otherwise identical procedures.
We show balanced accuracy descriptively. Partner reports use different multiple-testing families, so we do not combine their adjusted p-values.

| Encoder | Alpha M3 | Alpha M1 | Alpha M4 | Alpha M2 | Theta M3 | Theta M1 | Theta M4 | Theta M2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HGCN baseline h24 | 52.3% | 54.7% | 48.7% | 50.3% | 52.9% | 52.4% | 51.1% | 46.5% |
| FHNN archived tuned | 56.0% | 48.6% | 44.1% | 46.6% | 49.0% | 51.5% | 45.2% | 53.9% |
| GCN h128 seed0 | 43.2% | 59.4% | 44.5% | 53.2% | 44.1% | 48.0% | 46.5% | 50.1% |

## Completion checks

- Aim 1: an independent audit reproduced all 20 evaluated checkpoint predictions and confirmed unchanged training artifacts.
- Aim 2: an independent audit refitted all 90 observed fold groups and checked all 1,000 permutation records.
- Independent round replay and restart checks passed. Saved fits and rounds remained unchanged.
- All 45 HGCN tests passed. Patient-level outputs remain ignored by Git.

## What remains for the team

Agree on the final narrative and insert these aggregate results into the shared report or presentation.
Keep model dimensions, training budgets, and reused-patient limits visible in cross-method comparisons.
Further clinical improvement would need a new fixed hypothesis and stronger replication. Another broad search is not required to report these findings.
