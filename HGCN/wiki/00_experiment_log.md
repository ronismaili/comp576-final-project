# Experiment record

[Wiki home](index.md) | [Progress report](00_progress_report.md)

Snapshot: **2026-12-03 17:36 CST**.

## Development sequence

| Step | What we did | Status |
|---|---|---|
| Graph exploration | Loaded PLV matrices, checked region order, cleared the diagonal, and inspected thresholded graphs | Implemented in notebook 1 |
| Initial HGCN prototype | Established a working link-prediction path during early Theta exploration | Development milestone, not a final test comparison |
| Shared-pipeline alignment | Reused prepared graphs, patient folds, edge pairs, loss, normalization, and metrics | Complete for the reported baseline |
| Aim 1 baseline | Trained five encoders per band with fixed settings | Complete |
| MCI augmentation | Compared VCI-only training with VCI plus MCI training | Complete |
| Aim 2 classification | Tried M3, M1, M4, and M2 on frozen baseline embeddings | Original pilot complete, superseded by final inference |
| Meeting visuals | Exported 12 charts, a PDF, and aggregate tables | Complete for the pre-sweep snapshot |
| Sweep and reporting | Completed 390 training jobs with saved progress and reports | Complete |
| Aim 1 final evaluation | Scored common and selected checkpoints, audited predictions, and checked restart | Complete |
| Aim 2 final evaluation | Added matched controls and completed 1,000 within-site shuffles for 16 cells | Complete |

Earlier discussion used eight-dimensional embeddings as examples.
E8 later completed a controlled comparison of 2, 4, and 8 intrinsic dimensions.
The recorded aligned baseline and current sweep use two intrinsic dimensions.

## Baseline settings

| Setting | Value |
|---|---|
| Geometry | Hyperboloid, curvature -1 |
| Intrinsic dimensions | 2 |
| Hidden width and layers | 24, 2 layers |
| Learning rate | 0.05 |
| Dropout | 0.25 |
| Weight decay | 0.001 |
| Loss and margin | Margin loss, 0.5 |
| Decoder | Fixed Fermi-Dirac, r=2, t=1 |
| Training negatives | One per positive |
| Budget | Up to 500 epochs, minimum 100, patience 50 |
| Training seed | 0 |
| Numeric precision | float64 |

These settings follow Yash's cfg00-style baseline. They are not his tuned FHNN winners.
Saved baseline training time totals about 9.4 minutes across ten models.
The augmentation comparison totals about 14.8 minutes across twenty models.
These measurements do not predict the runtime of larger sweep candidates.

## What alignment means

We share graph preparation, region order, patient partitions, visible-edge construction, held-out evaluation pairs, normalization, and metric helpers.
Every method should score the same positive and negative pairs for a given comparison.
Architecture-specific parameters can differ. Their search budgets and parameter counts must remain visible.

The initial learning path emphasized Theta.
Alignment adopted Alpha as the primary band while keeping Theta as a separate experiment.
The original description and current shared configuration therefore describe different stages of the project.

The baseline reports all, VCI, MCI, and cohort/site subsets.
A subset row is a breakdown of the same predictions. It does not imply a separate training run for that site or cohort.

## Current sweep

The search uses the fixed list in the sweep manifest.
It includes the baseline and 149 random configurations per band.

| Stage | Work per band | Budget |
|---|---|---|
| Screening | 150 configurations on fold 1 | Up to 200 epochs, minimum 50, patience 30 |
| Full training | Best eight random candidates plus baseline across five folds | Up to 500 epochs, minimum 100, patience 50 |

The maximum planned total is 390 model fits across two bands.
The search changes learning rate, hidden width, activation, dropout, weight decay, loss, margin, decoder settings, clipping, scheduling, and training-negative count.
It keeps intrinsic dimensions, curvature, data preparation, patient folds, and evaluation pairs fixed.
See [the full search space](../config/A1_03_hyperparameter_sweep.yaml).

Checkpoint selection uses the mean of validation ROC-AUC and AP.
Candidate ranking uses fixed ROC-AUC bins of width 0.002.
Inside a bin, higher AP wins, followed by smaller hidden width and lower learning rate.
This matches Yash's actual ranking rule. A leader can therefore change to a candidate with slightly lower ROC-AUC and higher AP.

A full-stage candidate needs every configured fold to finish successfully before ranking.
Failed candidates appear in the logs. Three consecutive failed jobs stop the runner.
The search does not score test pairs.

This is an exploratory follow-up on previously viewed partitions, not a newly untouched final test.
Joint selection across outer folds is not nested cross-validation.
The fixed-baseline Aim 2 encoders remain separate from sweep-selected encoders.

## Saved evidence

All paths below are relative to `HGCN/`. Result folders remain ignored by Git.

| Experiment | Evidence |
|---|---|
| Aim 1 baseline | `results/run_2c0ecef539/` |
| Controlled augmentation | `results/augmentation/run_d05c378bdb/` |
| Aim 2 pilot | `results/aim2/run_c8f0742f0d/` |
| Full sweep | `results/sweep/main/` |
| Separate sweep integration test | `results/sweep/main_smoke/` |
| Meeting figures and PDF | `results/meeting_visuals_2026-12-01/` |

Baseline evidence includes metrics, checkpoints, per-pair predictions, cohort/site summaries, and source fingerprints.
Augmentation evidence also includes patient-role assignments and evaluation-pair fingerprints.
Aim 2 evidence includes encoder hashes, geometric features, fold predictions, confusion matrices, and permutation results.
These detailed files stay local because they can contain patient-level information.

## Checks completed

The earlier reviews replayed saved scores and checked graph masks, patient separation, encoder geometry, and source fingerprints.
The baseline's regenerated reference scores match Yash's archived results for Alpha and Theta.
The controlled comparison checks identical VCI assignments and evaluation pairs across its arms.

The standalone sweep passed 12 short integration jobs across both bands.
The checks covered reuse of completed files, restart of an unfinished fold, duplicate-launch prevention, and source/configuration mismatch rejection.
The report observer reproduced saved metrics and official selections on that test run.
It also excluded incomplete full-stage candidates and avoided duplicate completion events.
Integration-test scores are not research results.

## Completed follow-ups and untested options

E1-E11 completed the classifier, geometry, site, graph-construction, dimension, training-objective, and density-stability studies.
The final standard-pipeline evaluation added raw-PLV and binary-degree controls and completed the 1,000-permutation budget.
[Final findings](00_final_results_summary.md) separate those results from exploratory maxima.

GraphSAGE, 16 intrinsic dimensions, Colab migration, and GPU support remain untested in this HGCN implementation.
The repository now contains a separate Euclidean GCN implementation and archived results.
The [final comparison](00_final_results_summary.md) reports those archives with their dimensions and budget limits.

The [progress report](00_progress_report.md) contains the current aggregate tables.
The [running guide](00_running_experiments.md) gives commands and live status.

## Proposed Aim 2 improvements

The [Aim 2 proposal](A2_E1_10_experiment_plan.md) ranks ten experiments using our baseline, Yash's exploratory results, and research papers.
Experiments E1 through E4 completed on 2026-12-02. Their runner uses saved features and compact classifier comparisons.
See [their results](A2_E1_4_classifier_comparison_results.md) for all comparisons and selection limits.
E5-E10 and the E11 stability follow-up subsequently completed. Their reports retain the fixed comparisons and interpretation limits.

See [running and monitoring](00_running_experiments.md#aim-2-experiments-1-4) for commands and saved evidence.

## Aim 2 validation, geometry, and site follow-up

The follow-up completed on 2026-12-02. It used a separate runner and preserved the earlier experiments.
See [the report](A2_E5_6_validation_results.md) for the completed results, figure, and limits.
The fixed plan includes E5 pairwise geometry, E6 site diagnostics, and permutation validation of both selected Alpha gradient-boosting procedures.
The run uses 1,000 shuffles per permutation scheme and saves each completed shuffle.
See [running and monitoring](00_running_experiments.md#aim-2-validation-and-follow-up) for commands and interpretation limits.

## E6: training-only site standardization

The fixed E6 comparison completed on 2026-12-02.
It used the same Alpha radii, encoders, classifier settings, and patient folds before and after correction.
The observed cognitive score changed from 69.1% to 60.0% balanced accuracy.
The paired interval included zero. The comparison does not support adopting this correction.

The run completed 1,000 shuffles per scheme, using the checked earlier reference null.
The audit verified correction parameters, saved fits, permutation records, and paired calculations.
See [the E6 report](A2_E6_site_correction_results.md) for the figure, results, and interpretation limits.

## Final HGCN evaluation

The [Aim 1 final report](A1_04_final_evaluation_results.md) evaluated 20 saved checkpoint models across two bands and five folds.
It retained the official validation selections and left original training records unchanged.

The [Aim 2 final report](A2_01_final_evaluation_results.md) retained original fold-specific encoders and 71 one-month VCI labels.
It evaluated eight procedures per band, plus majority references, with matched raw and degree controls.
Every fixed procedure completed 1,000 within-site target-label shuffles. Holm correction covers the 16 fixed procedure/band cells.

Independent prediction replay, saved-round checks, and restart checks passed. All 45 HGCN tests passed.
Final local outputs are under `results/final_evaluation/aim1/` and `results/final_evaluation/aim2/`.
These ignored artifacts contain patient-level evidence. Shared reports contain aggregate results only.

## A1_05: Delta frequency-band extension

The fixed Delta baseline completed five patient folds with seed zero. Source files define Delta as 2–4 Hz.
The experiment reused the shared patients, graph density, split rules, and common HGCN settings.
Its isolated preparation preserved the shared Alpha and Theta inputs.
VCI ROC-AUC reached 0.9540, with AP 0.9527. The group template remained stronger.
See the [Delta report](A1_05_delta_band_results.md) for cohort results, uncertainty, checks, and commands.
