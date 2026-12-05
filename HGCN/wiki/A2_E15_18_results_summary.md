# E15–E18: functional-subnetwork follow-up findings

[Wiki home](index.md) | [Execution protocol](A2_E15_18_execution_protocol.md)

Status: all four experiments, prediction audits, and restart checks completed on 2026-12-05.

## Findings

The functional-region readout retained a modest average lead over all regions.
Its paired interval included zero, and the two sites showed different directions of change.
MoCA alone outperformed graph-plus-MoCA under both fixed fitting procedures.

| Experiment | Question | Result |
|---|---|---|
| E15 | Does the 52-region lead survive new encoder seeds? | BA change +5.32 pp, paired 95% interval [-2.08, +12.62] pp |
| E16 | Is functional membership better than equal-size random masks? | Functional BA 60.2%, random median 54.6%. 2/25 random masks matched or exceeded it |
| E17 | Does direct classification help the functional readout? | BA change -1.62 pp versus ridge score conversion |
| E18 | Do the functional features add to one-month MoCA? | Ridge BA change -13.31 pp, MAE change +0.714. Logistic BA change -18.63 pp |

BA means balanced accuracy. It averages sensitivity and specificity.
MAE means mean absolute error in MoCA points. Lower MAE means smaller score errors.
A percentage point is an absolute difference between percentages. These changes compare paired procedures on the same patients.

## What we ran

- Fifteen new Alpha encoders: three seeds with five patient folds each.
- Five historical Alpha checkpoints for context and exact prediction checks.
- Six hundred forty-five outer classifier jobs with saved predictions and fitting roles.
- Twenty-five fixed random bilateral masks as a region-count diagnostic.
- Two thousand patient resamples for each reported interval.

All primary graph results average seeds one, two, and three. We did not choose the seed with the highest score.
There are 52 patients, not 156 independent seed-patient observations.
All graph classifiers use first-visit embeddings to predict six-month outcomes.

## Conditional inference

The E15 stability gate did not pass. The workflow skipped additional permutation tests.
All four fixed experiments completed. The workflow did not expand the search.
The conditional inference does not establish incremental brain value beyond MoCA or correct all earlier experiment selection.

## Detailed reports

- [E15: Subnetwork stability across encoder seeds](A2_E15_subnetwork_seed_stability_results.md)
- [E16: Controls for the number of regions](A2_E16_region_count_controls_results.md)
- [E17: Direct six-month classification](A2_E17_six_month_classifier_results.md)
- [E18: Subnetwork features with one-month MoCA](A2_E18_subnetwork_moca_added_value_results.md)
- [Conditional inference](A2_E15_18_inference.md)

## Interpretation limits

These patients informed earlier experiments. The findings remain exploratory, including the new-seed comparisons.
The analysis tests repeatability across encoder training seeds on the same patient population. It does not provide independent clinical confirmation.
The patient intervals condition on the saved models. They do not include every source of training or site uncertainty.

Both known sites appear in the patient folds. Site summaries do not test a new hospital.

## Validation

All saved checkpoints re-encoded successfully. All 645 outer predictions and selected classifier parameters reproduced.
The historical seed-zero ridge predictions matched the earlier E13 and E14 artifacts.
An additional audit checked independent metrics, patient separation, feature counts, mask construction, and protected original files.
A real restart preserved all completed encoder and classifier files.

All 59 HGCN tests passed. Patient-level files remain ignored by Git.

## Reproduce and monitor

```bash
uv run python HGCN/scripts/A2_E15_18_subnetwork_studies.py status
uv run python HGCN/scripts/A2_E15_18_subnetwork_studies.py start
```

The second command resumes valid completed jobs. It does not create a new experiment.
After the workflow completes, regenerate the final report format:

```bash
uv run python HGCN/scripts/A2_E15_18_report.py
```

Local artifacts: `HGCN/results/subnetwork_followup/`.
The workflow records source hashes, settings, package versions, selected checkpoints, classifier choices, and audit results.
