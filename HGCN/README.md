# HGCN

HGCN learns embeddings of MEG brain graphs for link prediction and cognitive prediction.

Start with the [consolidated experiment record](wiki/00_experiment_consolidation.md) for all HGCN methods, results, figures, and the team handoff.
The [plain-language explanation](wiki/00_results_explained.md) introduces the model and evaluation concepts.
Aim 1 selected-checkpoint evaluation and Aim 2's fixed 1,000-permutation analysis are complete.
The [wiki](wiki/index.md) links the detailed reports, earlier experiments, and their limits.

Latest follow-ups: [E15–E18 results](wiki/A2_E15_18_results_summary.md). All four functional-subnetwork experiments and validation checks are complete.

Earlier follow-ups: [E12–E14 results](wiki/A2_E12_14_results_summary.md).

Main team comparison: [Reported FHNN, matched HGCN, and matched GCN](wiki/A2_E20_three_model_comparison.md).

## Experiment order

`A1` means Aim 1: link prediction. `A2` means Aim 2: cognitive classification.

`E` numbers match the [experiment proposal](wiki/A2_E1_10_experiment_plan.md). Underscores keep Python imports valid.
Scripts and configs share a stem. Experiment result reports add `_results`. General support documents use `00_`.
Saved result folders retain their recorded names and integrity records.

| Stage | Purpose | Matching script and config stem | Report |
|---|---|---|---|
| A1_01 | Link-prediction baseline | `A1_01_link_prediction` ([script](scripts/A1_01_link_prediction.py), [config](config/A1_01_link_prediction.yaml)) | [Report](wiki/00_progress_report.md) |
| A1_02 | VCI-only versus MCI augmentation | `A1_02_mci_augmentation` ([script](scripts/A1_02_mci_augmentation.py), [config](config/A1_02_mci_augmentation.yaml)) | [Report](wiki/00_progress_report.md) |
| A1_03 | Link-prediction hyperparameter sweep | `A1_03_hyperparameter_sweep` ([script](scripts/A1_03_hyperparameter_sweep.py), [config](config/A1_03_hyperparameter_sweep.yaml)) | [Report](wiki/00_experiment_log.md) |
| A1_04 | Final selected-checkpoint test evaluation | `A1_04_final_evaluation` ([script](scripts/A1_04_final_evaluation.py), [config](config/A1_04_final_evaluation.yaml)) | [Report](wiki/A1_04_final_evaluation_results.md) |
| A1_05 | Delta-band common baseline | `A1_05_delta_band` ([script](scripts/A1_05_delta_band.py), [config](config/A1_05_delta_band.yaml)) | [Report](wiki/A1_05_delta_band_results.md) |
| A2_00 | Original MoCA classification baseline | `A2_00_moca_baseline` ([script](scripts/A2_00_moca_baseline.py), [config](config/A2_00_moca_baseline.yaml)) | [Report](wiki/00_progress_report.md) |
| A2_E1_4 | Classifiers, thresholds, band fusion, and PLV features | `A2_E1_4_classifier_comparison` ([script](scripts/A2_E1_4_classifier_comparison.py), [config](config/A2_E1_4_classifier_comparison.yaml)) | [Report](wiki/A2_E1_4_classifier_comparison_results.md) |
| A2_E5_6 | Permutation validation, pairwise geometry, and site diagnostics | `A2_E5_6_validation` ([script](scripts/A2_E5_6_validation.py), [config](config/A2_E5_6_validation.yaml)) | [Report](wiki/A2_E5_6_validation_results.md) |
| A2_E6 | Training-only site-standardization comparison | `A2_E6_site_correction` ([script](scripts/A2_E6_site_correction.py), [config](config/A2_E6_site_correction.yaml)) | [Report](wiki/A2_E6_site_correction_results.md) |
| A2_E7 | Graph construction | `A2_E7_graph_construction` ([script](scripts/A2_E7_graph_construction.py), [config](config/A2_E7_graph_construction.yaml)) | [Report](wiki/A2_E7_graph_construction_results.md) |
| A2_E8 | Embedding dimensions | `A2_E8_embedding_dimensions` ([script](scripts/A2_E8_embedding_dimensions.py), [config](config/A2_E8_embedding_dimensions.yaml)) | [Report](wiki/A2_E8_embedding_dimensions_results.md) |
| A2_E9 | Supervised fine tuning | `A2_E9_supervised_fine_tuning` ([script](scripts/A2_E9_supervised_fine_tuning.py), [config](config/A2_E9_supervised_fine_tuning.yaml)) | [Report](wiki/A2_E9_supervised_fine_tuning_results.md) |
| A2_E10 | Contrastive pretraining | `A2_E10_contrastive_pretraining` ([script](scripts/A2_E10_contrastive_pretraining.py), [config](config/A2_E10_contrastive_pretraining.yaml)) | [Report](wiki/A2_E10_contrastive_pretraining_results.md) |
| A2_E11 | Theta density across training seeds | `A2_E11_theta_density_stability` ([run](scripts/A2_E11_theta_density_stability_run.py), [source](scripts/A2_E11_theta_density_stability.py), [config](config/A2_E11_theta_density_stability.yaml)) | [Report or protocol](wiki/A2_E11_theta_density_stability_results.md) |
| A2_01 | Final original readouts, matched controls, and 1,000 shuffles | `A2_01_final_evaluation` ([script](scripts/A2_01_final_evaluation.py), [config](config/A2_01_final_evaluation.yaml)) | [Report](wiki/A2_01_final_evaluation_results.md) |

Start with [data exploration](notebooks/00_data_exploration.ipynb). The table groups the logical study stages.
The sweep and Aim 2 comparisons can run independently. The report monitor uses `A1_03_sweep_report.py`.
The [E7-E10 protocol](wiki/A2_E7_10_execution_protocol.md) records the completed encoder comparisons.

Run them in order. Each runner saves completed folds and accepts `run`, `check`, and `status`.
Each experiment produces its report before the next experiment starts.

## Setup

Use Python 3.11 and run these commands from the repository root:

```bash
uv sync --locked
uv run python HGCN/scripts/A1_01_link_prediction.py --check
```

The upstream checkout belongs in `HGCN/fhnn_vci_public/`:
[upstream repository](https://github.com/dimitriospantazis/fhnn_vci_public).
Use the same prepared inputs, patient folds, and edge splits as Yash's pipeline.
Shared inputs remain under `VCI_FHNN/data/interim/`.
Aim 2 also needs the private label table configured in `config/A2_00_moca_baseline.yaml`.

## Run experiments

These commands start fresh experiment runs:

```bash
uv run python HGCN/scripts/A1_01_link_prediction.py
uv run python HGCN/scripts/A1_02_mci_augmentation.py
uv run python HGCN/scripts/A2_00_moca_baseline.py
```

Their settings are in `config/A1_01_link_prediction.yaml`, `config/A1_02_mci_augmentation.yaml`, and `config/A2_00_moca_baseline.yaml`.
All three runners support `--check`.
The augmentation comparison uses identical VCI validation/test patients and edge pairs in both arms.
The original Aim 2 runner defaults to a historical 20-permutation pilot.
The final evaluator completed 1,000 shuffles and added matched raw-PLV and degree controls.
Use these commands to inspect the completed final stages:

```bash
uv run python HGCN/scripts/A1_04_final_evaluation.py status
uv run python HGCN/scripts/A2_01_final_evaluation.py status
```

Both final evaluators accept `run` and reuse valid saved results.
Keep their input, configuration, and source fingerprints unchanged when resuming.

## Aim 2 experiments 1-4

These comparisons reuse the saved baseline embeddings and full PLV matrices. They do not retrain encoders.

```bash
uv run python HGCN/scripts/A2_E1_4_classifier_comparison.py check
uv run python HGCN/scripts/A2_E1_4_classifier_comparison.py start
uv run python HGCN/scripts/A2_E1_4_classifier_comparison.py status
```

Settings are in `config/A2_E1_4_classifier_comparison.yaml`. The runner saves each fit and skips valid completed fits after a restart.
It uses one CPU thread at lower process priority. Results remain exploratory, without permutation inference.
See [the experiment proposal](wiki/A2_E1_10_experiment_plan.md) and [running guide](wiki/00_running_experiments.md).

## Aim 2 validation and follow-up

```bash
uv run python HGCN/scripts/A2_E5_6_validation.py check
uv run python HGCN/scripts/A2_E5_6_validation.py start
uv run python HGCN/scripts/A2_E5_6_validation.py status
```

Settings are in `config/A2_E5_6_validation.yaml`. This runner tests pairwise geometry, site diagnostics, and the two selected Alpha classifiers.
Each permutation scheme uses 1,000 label shuffles. Completed fits and shuffles survive a restart.
The output folder is `HGCN/results/aim2_followup/validation_e5_site/`.
See [the completed follow-up report](wiki/A2_E5_6_validation_results.md) for results, a figure, and interpretation limits.

## E6 site correction

```bash
uv run python HGCN/scripts/A2_E6_site_correction.py check
uv run python HGCN/scripts/A2_E6_site_correction.py start
uv run python HGCN/scripts/A2_E6_site_correction.py status
```

This fixed comparison tests training-only within-site standardization of Alpha radii.
It preserves the classifier, patient folds, original encoders, and earlier results.
Settings are in `config/A2_E6_site_correction.yaml`. Completed classifier fits and permutation rounds survive a restart.
See [the E6 report](wiki/A2_E6_site_correction_results.md) for the completed comparison and its limits.

## Run or resume the sweep

```bash
uv run python HGCN/scripts/A1_03_hyperparameter_sweep.py start
uv run python HGCN/scripts/A1_03_sweep_report.py start
```

Training and report monitoring run independently in the background.
Restarting training skips completed folds after integrity checks. An unfinished fold repeats from its beginning.
The sweep uses `config/A1_03_hyperparameter_sweep.yaml` and never scores test edges during tuning.

For a short status message to paste into chat:

```bash
uv run python HGCN/scripts/A1_03_sweep_report.py status
```

See [running and monitoring](wiki/00_running_experiments.md) for live updates, saved reports, recovery, and runtime considerations.
See [the experiment record](wiki/00_experiment_log.md) for the search budget and ranking rule.

## Notebooks and layout

| Path | Purpose |
|---|---|
| [Data exploration](notebooks/00_data_exploration.ipynb) | Explore preparation and graph checks |
| [Aim 1 baseline notebook](notebooks/A1_01_link_prediction.ipynb) | Run aligned link prediction without executing notebook 1 |
| [Aim 2 baseline notebook](notebooks/A2_00_moca_baseline.ipynb) | Run and inspect Aim 2 |
| `config/` | YAML settings for the HGCN experiments and sweep |
| `scripts/` | HGCN training, experiments, sweep, and reporting commands |
| `tests/` | Checks for features, patient separation, and saved artifacts |
| `figures/` | Standalone result figures and presentation PDF |
| `wiki/` | Project report, methods, concepts, and experiment record |
| `results/` | Local checkpoints, metrics, and generated reports, ignored by Git |
| `fhnn_vci_public/` | Local upstream model checkout, ignored by Git |

Baseline defaults use Alpha and Theta, five folds, seed 0, and two intrinsic dimensions.
Each run preserves its configuration and source fingerprints.
Keep private data and patient-level outputs out of Git. Clear notebook outputs before committing.

Run the tests from the repository root:

```bash
uv run python -m unittest discover -s HGCN/tests -v
```

## E12-E14 follow-up results

The classifier sweeps, six-month score prediction, and functional-subnetwork studies are complete.
Read the [follow-up findings](wiki/A2_E12_14_results_summary.md) for audited results, clinical references, and interpretation limits.

| Stage | Script and config | Report |
|---|---|---|
| E12 | [Script](scripts/A2_E12_classifier_sweep.py), [config](config/A2_E12_classifier_sweep.yaml) | [Report](wiki/A2_E12_classifier_sweep_results.md) |
| E13 | [Script](scripts/A2_E13_six_month_prediction.py), [config](config/A2_E13_six_month_prediction.yaml) | [Report](wiki/A2_E13_six_month_prediction_results.md) |
| E14 | [Script](scripts/A2_E14_functional_subnetworks.py), [config](config/A2_E14_functional_subnetworks.yaml) | [Report](wiki/A2_E14_functional_subnetworks_results.md) |

```bash
uv run python HGCN/scripts/A2_E12_14_prediction_studies.py status
```

The shared runner saves each inner candidate and completed outer fold. A restart checks frozen inputs before reusing them.
New tuned results remain exploratory. Earlier fixed-method p-values do not apply to these searches.

## E15–E18 functional-subnetwork follow-ups

Read the [findings](wiki/A2_E15_18_results_summary.md) and [fixed protocol](wiki/A2_E15_18_execution_protocol.md).

| Stage | Script and config | Report |
|---|---|---|
| E15 | [Script](scripts/A2_E15_subnetwork_seed_stability.py), [config](config/A2_E15_subnetwork_seed_stability.yaml) | [Report](wiki/A2_E15_subnetwork_seed_stability_results.md) |
| E16 | [Script](scripts/A2_E16_region_count_controls.py), [config](config/A2_E16_region_count_controls.yaml) | [Report](wiki/A2_E16_region_count_controls_results.md) |
| E17 | [Script](scripts/A2_E17_six_month_classifier.py), [config](config/A2_E17_six_month_classifier.yaml) | [Report](wiki/A2_E17_six_month_classifier_results.md) |
| E18 | [Script](scripts/A2_E18_subnetwork_moca_added_value.py), [config](config/A2_E18_subnetwork_moca_added_value.yaml) | [Report](wiki/A2_E18_subnetwork_moca_added_value_results.md) |

```bash
uv run python HGCN/scripts/A2_E15_18_subnetwork_studies.py status
uv run python HGCN/scripts/A2_E15_18_subnetwork_studies.py start
```

The runner saves completed encoders and classifiers. A restart verifies their integrity before reusing them.
