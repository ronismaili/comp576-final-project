# HGCN project wiki

[All HGCN experiments](00_experiment_consolidation.md) | [Simple Aim 2 graphs](A2_E12_18_simple_graphs.md)

HGCN learns representations of MEG brain graphs. We test hidden-edge prediction, cognitive classification, and six-month MoCA forecasting.

Aim 1 final checkpoint evaluation and the fixed Aim 2 analysis are complete.
The sweep saved 390 jobs. Aim 2 completed 1,000 within-site permutations for 16 fixed procedure/band cells.

Latest follow-up snapshot: **2026-12-06**. Earlier pages retain their recorded snapshots. The static pages describe saved results.
Start with the [consolidated experiment record](00_experiment_consolidation.md). It covers all Aim 1 stages, Aim 2 E1–E20, classifiers, figures, and poster preparation.
The [concept guide](00_results_explained.md) explains the model and earlier experiments.
The E11 stability check did not reproduce the earlier Theta density gain.

Use the [experiment-order table](../README.md#experiment-order) to match each stage with its script, config, and report.

Latest studies: [E15–E18 functional-subnetwork findings](A2_E15_18_results_summary.md). Seed stability, region-count controls, direct classification, and added MoCA value are complete.

Earlier follow-ups: [E12–E14 results](A2_E12_14_results_summary.md).

[Simple Aim 2 graphs](A2_E12_18_simple_graphs.md): one graph per experiment, with short explanations.

Main team comparison: [Reported FHNN, matched HGCN, and matched GCN](A2_E20_three_model_comparison.md).

## Start here

| Page | Purpose |
|---|---|
| [Consolidated experiment record](00_experiment_consolidation.md) | All experiments, current findings, classifier definitions, figures, and team handoff |
| [Earlier fixed findings](00_final_results_summary.md) | Original final evaluation and archived team comparisons |
| [What we tested and why](00_results_explained.md) | Plain-language guide to the model, splits, readouts, and E1-E11 |
| [Aim 1 final evaluation](A1_04_final_evaluation_results.md) | Selected checkpoints, test scores, paired intervals, and sites |
| [Delta-band Aim 1 follow-up](A1_05_delta_band_results.md) | Five-fold common baseline, graph references, and band comparison |
| [Aim 2 final findings](A2_01_final_evaluation_results.md) | Original readouts, matched controls, 1,000 shuffles, and Holm correction |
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
| [E11 results](A2_E11_theta_density_stability_results.md) | Completed new-seed and ensemble stability comparison |
| [E11 protocol](A2_E11_theta_density_stability_protocol.md) | Fixed Theta density comparison across new training seeds |
| [Running and monitoring](00_running_experiments.md) | Setup, notebooks, background jobs, reports, and Colab considerations |

For live progress, run this command from the repository root:

```bash
uv run python HGCN/scripts/A1_04_final_evaluation.py status
uv run python HGCN/scripts/A2_01_final_evaluation.py status
```

## Scope and sources

Ron implements HGCN. Yash implements FHNN. Yash proposed that Daniel choose a Euclidean method.

The [final findings](00_final_results_summary.md) also include descriptive comparisons with the saved Euclidean GCN reports.
The [project description](../../docs/project_description.md) gives the original aims.
[Yash's wiki](../../VCI_FHNN/deep_learning_wiki/wiki/index.md) gives the broader FHNN record.
This wiki uses regular Markdown links so it works in the repository and in Obsidian.

## Documentation convention

Use the asd-ste100 skill in STE-flavored mode for future documentation.
Keep technical terms, numbers, conditions, and uncertainty when simplifying prose.
Only aggregate results belong in this wiki. Private recordings, labels, predictions, and embeddings stay outside Git.
