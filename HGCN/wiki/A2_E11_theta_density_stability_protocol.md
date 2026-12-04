# E11: fixed Theta density-stability protocol

[Wiki home](index.md) | [E7 discovery results](A2_E7_graph_construction_results.md)

Date: 2026-12-03. Status: fixed before new training-seed results.

## Question

Does the Theta 20% density lead survive changes to encoder-training randomness?
The earlier seed-0 comparison reached 64.5% balanced accuracy at 20% density and 51.2% at 5% density.
Its paired interval included zero. This observation is a lead, not a confirmed improvement.

## Fixed comparisons

1. Repeat 5% and 20% density with encoder seeds 1 and 2.
2. Compare both densities using an equal-weight probability ensemble of seeds 0, 1, and 2.
3. Report JHU and UTH performance separately for each seed and the ensemble.

Retain the 71 patients, one-month MoCA target, and five outer patient folds.
Retain two intrinsic dimensions, curvature -1, 24 hidden units, and the original link-prediction settings.
Retain the 500-epoch maximum, 100-epoch minimum, and 50-epoch validation patience.
Use the same fixed gradient-boosting classifier on 90 radii. Keep its random seed at zero.
Encoder seeds change initialization, dropout, graph order, and negative sampling together.

The graphs retain 200 and 801 unique edges. Stable sorting and preprocessing match E7.
The classifier threshold remains 0.5. We will not select the highest-scoring seed or tune additional densities in this batch.

Every outer evaluation patient stays outside encoder fitting, encoder validation, and classifier fitting.
MCI supplies only allowed pretraining graphs. It supplies no VCI cognitive labels.

## Primary result

The primary result is the mean paired balanced-accuracy change across new seeds 1 and 2: 20% density minus 5% density.
Historical seed 0 does not enter this primary mean.
Report the change separately for each new seed. Report the mean across all three seeds as a secondary description.

Resample patients within target class for the 2,000-draw paired bootstrap.
Use the same sampled patients for both densities and every seed.
Repeated seeds remain 71 patients. Do not treat their predictions as independent new patients.

The secondary ensemble averages all three out-of-fold probabilities, then applies threshold 0.5.
Each patient's component encoder and classifier excluded that patient during fitting and selection.
The ensemble keeps every declared seed with equal weight.

## Work and saved progress

Reuse the ten audited seed-0 E7 fold jobs. Verify their features, predictions, and patient roles.
Train twenty new encoders: two seeds, two densities, and five folds.
Save each fold atomically with its checkpoint, training history, features, classifier, predictions, and integrity record.
Reject damaged results or changed frozen inputs when the process resumes.
Use one CPU thread at lower priority. Keep private outputs under ignored `HGCN/results/encoder_studies/E11/`.

## Interpretation limits

We chose this lead after inspecting the same patients. Additional training seeds check optimization stability, not independent clinical replication.
The patient-bootstrap interval does not correct for earlier model selection or include all training uncertainty.
No permutation inference runs in this first stability batch.

Site-specific scores describe known-site patient folds. They do not establish performance at an unseen hospital.
Changing density also changes link-prediction supervision. We cannot attribute a gain only to weaker connections.
If the gain fails to persist, report that result before expanding the density search.

## Commands

```bash
uv run python HGCN/scripts/A2_E11_theta_density_stability_run.py check
uv run python HGCN/scripts/A2_E11_theta_density_stability_run.py run
uv run python HGCN/scripts/A2_E11_theta_density_stability_run.py status
```

The runner writes `status.json` and `run.log` inside its result folder.
Repeat the same `run` command to skip valid completed folds. An interrupted fold restarts without discarding earlier completed folds.

## Reproducible preprocessing

The run entry point sets float64 before preprocessing. The upstream normalizer uses Torch's default precision.
Use this entry point for a fresh run or restart. The underlying frozen experiment source remains unchanged.
