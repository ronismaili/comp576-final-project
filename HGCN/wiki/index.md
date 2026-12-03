# HGCN project wiki

[Wiki home](index.md) | [Progress report](00_progress_report.md)

HGCN learns representations of MEG brain graphs. We test hidden-edge prediction, then use the representations to classify one-month MoCA categories.

The baseline and MCI comparison are complete. Cognitive classification remains a preliminary pilot. The hyperparameter sweep is running at this snapshot.

Snapshot: **2026-12-02 20:05 CST**. The static pages describe this snapshot, not live training progress.

Use the [experiment-order table](../README.md#experiment-order) to match each stage with its script, config, and report.

## Start here

| Page | Purpose |
|---|---|
| [Progress report](00_progress_report.md) | Work completed, results, limits, and next steps |
| [Data and evaluation](00_data_evaluation_pipeline.md) | Shared preprocessing, patient folds, edge splits, and Aim 2 inputs |
| [Graph ML concepts](00_graph_ml_concepts.md) | Plain explanations of the terms we discussed |
| [Experiment record](00_experiment_log.md) | Which experiments ran, their evidence, and the sweep design |
| [Aim 2 experiment proposal](A2_E1_10_experiment_plan.md) | Ten ranked experiments, research sources, and validation rules |
| [Aim 2 experiments 1-4](A2_E1_4_classifier_comparison_results.md) | Completed classifier, threshold, band-fusion, and connectivity comparisons |
| [Aim 2 follow-up report](A2_E5_6_validation_results.md) | Permutation validation, pairwise geometry, site diagnostics, and interpretation |
| [E6 site-correction report](A2_E6_site_correction_results.md) | Fixed before/after comparison, paired intervals, and permutation validation |
| [Running and monitoring](00_running_experiments.md) | Setup, notebooks, background jobs, reports, and Colab considerations |

For live progress, run this command from the repository root:

```bash
uv run python HGCN/scripts/A1_03_sweep_report.py status
```

## Scope and sources

Ron implements HGCN. Yash implements FHNN. Yash proposed that Daniel choose a Euclidean method.

The HGCN results do not establish the status of Daniel's implementation.
The [project description](../../docs/project_description.md) gives the original aims.
[Yash's wiki](../../VCI_FHNN/deep_learning_wiki/wiki/index.md) gives the broader FHNN record.
This wiki uses regular Markdown links so it works in the repository and in Obsidian.

## Documentation convention

Use the asd-ste100 skill in STE-flavored mode for future documentation.
Keep technical terms, numbers, conditions, and uncertainty when simplifying prose.
Only aggregate results belong in this wiki. Private recordings, labels, predictions, and embeddings stay outside Git.
