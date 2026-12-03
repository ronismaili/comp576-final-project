# HGCN project wiki

[Wiki home](index.md) | [Progress report](00_progress_report.md)

HGCN learns representations of MEG brain graphs. We test hidden-edge prediction, then use the representations to classify one-month MoCA categories.

The baseline, MCI comparison, and E1-E10 exploratory comparisons are complete. The validation-only sweep completed 390 jobs with zero failures.

Snapshot: **2026-12-03 02:39 CST**. The static pages describe saved results.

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
| [E7-E10 results summary](A2_E7_10_encoder_comparison_results.md) | All four completed encoder studies, checks, and interpretation |
| [E7-E10 execution protocol](A2_E7_10_execution_protocol.md) | Fixed encoder comparisons, budgets, patient isolation, and commands |
| [E7 results](A2_E7_graph_construction_results.md) | Completed encoder comparison, site results, paired differences, and limits |
| [E8 results](A2_E8_embedding_dimensions_results.md) | Completed encoder comparison, site results, paired differences, and limits |
| [E9 results](A2_E9_supervised_fine_tuning_results.md) | Completed encoder comparison, site results, paired differences, and limits |
| [E10 results](A2_E10_contrastive_pretraining_results.md) | Completed encoder comparison, site results, paired differences, and limits |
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
