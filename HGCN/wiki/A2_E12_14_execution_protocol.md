# E12-E14: fixed execution protocol

[Wiki home](index.md)

Date: 2026-12-04. We fixed this protocol before examining the new experiment results.
These studies use the previously inspected population. Their results remain exploratory.

## Shared inputs and patient separation

Use the audited original HGCN baseline encoders and feature caches. Keep the original five patient folds.
Use only visit-1 graphs for patient features. Every outer evaluation patient remains outside encoder training and checkpoint validation.
Keep Alpha and Theta separate. Preserve all existing results and their frozen sources.

One-month classification uses 71 VCI patients: 42 normal and 29 impaired.
Six-month prediction uses 52 paired patients: 36 normal and 16 impaired at six months.
The primary six-month outcome is the actual MoCA score. The secondary outcome is impairment derived from the predicted score.
True impairment means a score below 26. Predicted impairment means a predicted score below 25.5, matching Yash's rounding rule.
The carry-forward class reference uses the observed one-month cutoff of 26.

## E12: classifier sweep

Compare the original shared M1-M4 procedures with the bounded classifier grids in the E12 config.
Tune matched raw-PLV and binary-degree RF/SVM controls with the same family-specific grids.
RF grids change tree count, depth, leaf size, and feature sampling. They include the original 500-tree configuration.
SVM grids change C and gamma. M3 grids change C and the Laplace distance-kernel scale.
M4 grids change regularization and optional training-fitted PCA. Classification uses logistic regression, and regression uses ridge.
Retain balanced class weights for classifiers. Use seed zero and one CPU thread per worker.

## E13: six-month prediction

Compare graph-only M1-M4 regressors, one-month MoCA-only regressors, and graph-plus-MoCA regressors.
Include carry-forward score, training-mean score, and training-fitted linear MoCA references.
Normalize regression targets with fitting-split statistics. Report predictions in original MoCA points without clipping.
Report MAE, RMSE, R², Spearman correlation, balanced accuracy, AUC, macro-F1, and confusion counts.

M1, M2, and M4 append one-month MoCA as one feature for combined-input predictions.
For combined M3, add absolute MoCA differences divided by fitting-split SD to median-normalized graph distances.
The MoCA-only M3 uses only that scaled absolute difference. The coefficient of the MoCA term stays at one.
These combined-input procedures extend Yash's original graph-only analysis.

## E14: functional subnetworks

Reuse Yash's exact Baker mapping and feature helper. Eight overlapping networks cover 52 distinct AAL regions.
Compare all 90 regions, eight subnetwork means, and the 52 selected regional features.
Mean features contain eight radii and 16 tangent coordinates. Restricted-region features contain 52 radii and 104 tangent coordinates.
Distance features use Yash's corresponding-region definitions. Symmetrize distance matrices and set their diagonals to zero.
The SN mapping follows the supplementary list. Preserve the unresolved main-text versus supplement discrepancy.
Apply both shared procedures and bounded sweeps to one-month classification and six-month prediction.
This experiment changes readouts. It does not retrain encoders or remove graph regions before embedding.

## Training-only selection

Use three inner folds inside each outer training fold. Refit every scaler, PCA transform, and target normalization in each inner split.
For the sweep, also fit the M3 distance normalization inside each inner split.
The unchanged shared helper retains its original outer-training M3 normalization. This difference remains visible in the reports.

Rank classification candidates by pooled inner balanced accuracy, then AUC, then macro-F1, then candidate order.
Rank regression candidates by pooled inner MAE, then RMSE, then candidate order.
Refit the selected configuration on all outer training patients. Predict the outer evaluation patients once.
Also form a training-only selector across model families. E14 additionally selects feature mode inside the training folds.
Never select a reported clinical winner by maximizing outer evaluation scores.

Frozen representations make inner selection conditional on the outer-fold encoder. We do not retrain encoders inside inner classifier splits.
The same population informed earlier E1-E11 experiments. This procedure does not create independent clinical confirmation.

## Uncertainty and inference

Use 2,000 paired patient-bootstrap draws within target class. Preserve identical resamples for each paired comparison.
Report changes against shared full-region procedures and the clinical references where applicable.
The intervals condition on saved fits. They exclude encoder-training randomness and earlier experiment selection.

The predeclared comparison set contains every procedure in the three frozen configurations and specification lists.
We run no new permutation tests for this expanded search. Do not reuse earlier fixed-method p-values for these tuned procedures.
A future permutation test must repeat the entire label-dependent search. It needs a separately declared computational budget and comparison family.
No significance or confirmed-superiority claim follows from these exploratory score tables.

## Persistence and checks

Save every inner candidate and completed outer fold with integrity checks. Reject changed source, inputs, configurations, or dependency versions.
Use two low-priority workers. Keep each worker at one CPU thread.
Run E12, E13, and E14 in order. Generate each stage's report before starting the next stage.
Audit all candidate rankings, patient roles, outer predictions, and aggregate metrics after completion.
Keep patient identifiers, labels, and predictions under ignored `HGCN/results/aim2_extended/`.

```bash
uv run python HGCN/scripts/A2_E12_14_prediction_studies.py start
uv run python HGCN/scripts/A2_E12_14_prediction_studies.py status
```

The independent launcher saves logs under `HGCN/results/aim2_extended/` and prevents idle sleep on macOS.
A restart checks fingerprints and reuses valid candidates and folds. An interrupted candidate repeats from its beginning.
