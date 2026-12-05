# Simple Aim 2 experiment graphs

[Wiki home](index.md) | [E12–E14 findings](A2_E12_14_results_summary.md) | [E15–E18 findings](A2_E15_18_results_summary.md)

Each graph shows one experiment. These graphs summarize saved results and do not introduce new experiments.
Balanced accuracy averages sensitivity and specificity. Higher values mean better category prediction.
MAE means mean absolute error in MoCA points. Lower values mean smaller score errors.

Whiskers show 95% patient intervals. They describe uncertainty conditional on the saved fits.
The results remain exploratory because earlier experiments used the same patients.
New encoder seeds do not add independent patients.

## Classifier tuning

Tuning did not produce a clear improvement in one-month cognitive classification.
The original classifier and the tuned selector are different procedures.
![Classifier tuning](../figures/A2_E12_classifier_tuning_simple.png)

## Six-month score prediction

One-month MoCA alone produced smaller score errors than either graph-only selector.
This graph uses MAE, not classification accuracy.
![Six-month score prediction](../figures/A2_E13_six_month_score_simple.png)

## Functional-region selection

The 52-region readout performed better on average than the 90-region readout.
The paired improvement interval included zero. JHU improved, while UTH worsened.
![Functional-region selection](../figures/A2_E15_functional_regions_simple.png)

## Random-region controls

The functional set performed better than 23 of 25 fixed random sets of the same size.
This comparison tests region choice while preserving region count and bilateral pairs.
It is a diagnostic comparison, not a formal significance test.
![Random-region controls](../figures/A2_E16_random_region_controls_simple.png)

## Direct classification

Predicting impairment directly did not improve the average result over score regression with a cutoff.
The paired interval does not establish a difference between the procedures.
![Direct classification](../figures/A2_E17_direct_classification_simple.png)

## Added value beyond MoCA

Adding these brain embeddings reduced performance under both fitting procedures.
This conclusion applies to the tested features and procedures.
![Added value beyond MoCA](../figures/A2_E18_moca_added_value_simple.png)

## Reproduce the graphs

```bash
uv run python HGCN/scripts/A2_E12_18_simple_figures.py
```

The script requires the existing local result folders. It uses only aggregate metrics and does not train models.
The script records source hashes and plotted values in `HGCN/results/subnetwork_followup/simple_figures_manifest.json`.
