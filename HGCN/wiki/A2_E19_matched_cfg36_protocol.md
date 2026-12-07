# E19: matched cfg36 comparison protocol

[Wiki home](index.md) | [Earlier consolidation](00_experiment_consolidation.md)

Status: completed matched comparison, separate precision reproduction, inference, and audits.

[Read the completed results](A2_E19_matched_cfg36_results.md) and [reproduction notes](A2_E19_comparison_handoff.md).

## Purpose

Reproduce Yash’s final-model setup with HGCN and compare it with a fresh FHNN reference.
Use the same inputs, training settings, feature construction, clinical model, and evaluation rules.
The treatment difference is the native graph encoder architecture.

The reference is [Yash’s concise report](../../VCI_FHNN/deep_learning_wiki/wiki/final-model/final-model-report-concise.md).
His selected model uses Alpha cfg36 embeddings, 52 functional regions, 104 tangent features, and M4 ridge regression.
It predicts the six-month score from a first-visit brain graph. The fixed class cutoff is 25.5.

## Reproduction scope

Yash’s original checkpoints and cached embeddings are absent locally. His recorded software versions also differ from this environment.
Train fresh FHNN and HGCN encoders in one environment. Keep archived FHNN metrics as a separate historical reference.

An initial float32 HGCN attempt failed the hyperboloid-validity check. It produced no accepted checkpoint or clinical result.
Preserve that attempt under `HGCN/results/matched_cfg36_float32_failed/`.
Use float64 for both encoders in the controlled run. This is a shared numerical change from the archived float32 run.

## Fixed experiment

1. Load the same Alpha graphs, patient folds, validation patients, and positive/negative edge pairs.
2. Transfer cfg36 settings unchanged, except for the shared float64 precision.
3. Train five HGCN encoders and five FHNN encoders with seed zero.
4. Select checkpoints using validation link-prediction scores only.
5. Embed full first-visit graphs with the corresponding outer-fold encoder.
6. Apply the same Lorentz feature helper and the same 52-region map.
7. Fit the same four downstream model families, including M4 ridge.
8. Evaluate pooled predictions for the same 52 patients with six-month labels.
9. Run 1,000 within-site score shuffles per encoder, repeating all four clinical fitting procedures.
10. Report matching metrics, intervals, site counts, and paired encoder differences.

The two encoders share width 128, two layers, two intrinsic dimensions, and curvature −1.
They also share optimizer settings, margin loss, negative samples, batches, and stopping rules.
Their native transformation and aggregation operations remain different. ReLU placement follows each architecture’s implementation.

The link decoder uses FHNN’s squared Lorentz chord quantity for both encoders.
This differs from the geodesic-squared decoder in the earlier HGCN experiments.
The clinical readout uses the same hyperbolic log-map feature construction for both encoders.

## Clinical fitting and inference

Use brain features only. One-month MoCA, site, and age do not enter the cognitive predictor.

M4 standardizes features within training and selects ridge alpha from 0.1, 1, 10, and 100.
Three inner folds select alpha by score MAE. Target scaling repeats the shared outer-training normalization.
Impairment means a true score below 26. Predicted scores below 25.5 define predicted impairment.

Use 2,000 class-stratified patient resamples for clinical intervals.
Use seeds 10000–10999 for within-site score shuffles. Every shuffle refits M3, M1, M4, and M2.
Match the four-model Holm family separately within each encoder. It does not correct the full earlier experiment history.

Aim 1 scores all 257 test graphs, matching the supplied figure. It also reports VCI and MCI separately.
Aim 1 intervals resample graphs. Clinical intervals resample patients.

## Limits

The setting comes from FHNN tuning. This comparison does not estimate each architecture’s independently tuned maximum performance.
The same patients informed earlier experiments and the choice of the final model. This is not independent clinical validation.
The original global config selection has a broader scope than a fully nested clinical encoder-selection procedure.
Inner classifier tuning conditions on frozen outer-fold encoders, as in Yash’s report.

One seed does not establish training stability. Mixed-site folds do not establish generalization to an unseen hospital.
The paired patient intervals do not constitute a formal test of encoder superiority.

## Saved progress and checks

Each completed encoder and outer prediction group receives a checksum record. Incomplete groups repeat after a restart.
The runner saves each permutation result separately. The process runs independently and prevents idle sleep on macOS.

Tests check native FHNN parity, the shared decoder, patient separation, hidden edges, target isolation, and saved-file integrity.
The final audit replays predictions and a complete permutation for each encoder. Additional checks re-encode the selected checkpoints.
Patient-level outputs remain in ignored local folders.

```bash
uv run python HGCN/scripts/A2_E19_matched_cfg36.py status
uv run python HGCN/scripts/A2_E19_matched_cfg36.py start
```

Settings: [config](../config/A2_E19_matched_cfg36.yaml). Implementation: [runner](../scripts/A2_E19_matched_cfg36.py).
