# E15–E18: fixed subnetwork follow-ups

[Wiki home](index.md)

## Scope

These experiments follow the Alpha six-month M4 lead from E14.
The same patients informed earlier experiments. These results remain exploratory.
New encoder seeds test training stability. They do not add independent patients.

All four experiments use the same 52 patients with six-month scores.
Sixteen patients have scores below 26, which defines impairment.
The original patient folds, graph preparation, and baseline encoder settings remain fixed.
Outer evaluation patients never enter encoder training or checkpoint selection.

## E15: seed stability

1. Reuse the five historical Alpha checkpoints for seed zero.
2. Train five fold-specific Alpha encoders for each new seed: one, two, and three.
3. Apply the original M4 ridge procedure to all 90 regions and the functional 52 regions.
4. Average the paired balanced-accuracy change across the three new seeds.

Each encoder still uses all 90 regions. Region masks change the classifier features after embedding.
The two readouts share the same encoder within each seed and fold.
We do not select the best seed.

## E16: region-count controls

Create 25 random masks before fitting classifiers.
Each mask contains 26 bilateral pairs, which gives 52 regions.
Use the E15 ridge procedure for each mask and encoder seed.
Compare the functional mask with the fixed random-mask distribution.

This comparison diagnoses the effect of region count.
It does not establish a formal permutation p-value.
We do not replace the functional mask with the best random mask.

## E17: direct classification

Use balanced logistic regression to predict six-month impairment directly.
Compare all 90 regions with the functional 52 regions.
Compare direct classification with the original ridge-score cutoff.

Select C from 0.01, 0.1, 1, and 10 in three inner training folds.
Rank candidates by pooled inner balanced accuracy, then AUC, then declared candidate order.
Fit the scaler within each inner training split.
Outer evaluation labels never select C.

## E18: value beyond one-month MoCA

Compare these fixed inputs with both ridge and logistic regression:

- One-month MoCA alone.
- The functional 52-region embeddings alone.
- The embeddings with one-month MoCA as an additional feature.

Retain linear MoCA regression, score carry-forward, and the training mean as references.
Use identical evaluation patients and folds for each comparison.
Report paired changes in balanced accuracy and mean absolute error where applicable.

## Shared fitting rules

Ridge repeats the original M4 helper exactly.
It selects alpha from 0.1, 1, 10, and 100 using three-fold mean absolute error.
Its target normalization uses the outer-training mean and standard deviation, as in the original helper.
Regression converts scores below 25.5 into predicted impairment.
The carry-forward reference uses the clinical cutoff of 26.

Encoders remain fixed during inner classifier selection.
This makes the inner comparison conditional on the outer-fold encoder.
Inner validation patients can inform that encoder through unsupervised training.
Outer evaluation patients remain excluded.

## Intervals and conditional inference

Use 2,000 class-stratified patient resamples for paired intervals.
Retain each resampled patient across all seeds and both compared procedures.
Do not treat three seed predictions as three independent patients.
Site results describe the two known sites, not transfer to another hospital.

Additional permutation tests require all three E15 stability conditions:

1. The new-seed mean balanced-accuracy gain is positive.
2. Its paired 95% interval excludes zero.
3. Both known-site changes are nonnegative.

If the gate passes, run 1,000 score-label shuffles within site and outer fold.
Repeat classifier selection for each shuffle.
Apply Holm correction to four declared graph-only procedures.
This conditional test does not establish added value beyond MoCA or correct the full experiment history.

If the gate fails, complete E15 through E18 without additional permutation tests.
Do not expand the search.

## Saved progress and validation

Each completed encoder and classifier job receives a file-integrity record.
A restart reuses complete jobs and reruns an incomplete job.
The workflow uses one CPU thread and prevents idle sleep while it runs.
The workflow saves reports between experiments.

The final audit re-encodes every checkpoint and refits every outer classifier.
It checks patient roles, selected parameters, predictions, aggregate metrics, and frozen source hashes.
Historical seed-zero ridge predictions must match E13 and E14.
Patient-level results remain in ignored local folders.

Run all four experiments independently:

```bash
uv run python HGCN/scripts/A2_E15_18_subnetwork_studies.py start
```

Check progress:

```bash
uv run python HGCN/scripts/A2_E15_18_subnetwork_studies.py status
```
