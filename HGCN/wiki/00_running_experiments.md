# Running and monitoring

[Wiki home](index.md) | [Progress report](00_progress_report.md)

## Setup and notebooks

Run these commands from the repository root with Python 3.11 and uv:

```bash
uv sync --locked
uv run python HGCN/scripts/A1_01_link_prediction.py --check
```

The local upstream checkout belongs in `HGCN/fhnn_vci_public/`.
The shared prepared inputs belong in `VCI_FHNN/data/interim/`.
See [the HGCN README](../README.md) for prerequisites.

| Notebook | Purpose |
|---|---|
| [01 Explore connectivity](../notebooks/00_data_exploration.ipynb) | Inspect preparation and graph checks |
| [02 HGCN link prediction](../notebooks/A1_01_link_prediction.ipynb) | Run the configured Aim 1 baseline |
| [03 MoCA classification](../notebooks/A2_00_moca_baseline.ipynb) | Run the Aim 2 pilot or configured permutation budget |

Notebook 2 reads shared prepared inputs. It does not run notebook 1.
Each notebook has a distinct role, so repeated exploration does not silently rebuild the training dataset.

## Background sweep

```bash
uv run python HGCN/scripts/A1_03_hyperparameter_sweep.py start
uv run python HGCN/scripts/A1_03_sweep_report.py start
```

The first command starts or resumes training in a separate process.
The second starts a separate report monitor.
A process lock blocks duplicate sweep launches.
One training model runs at a time, with one CPU thread configured.

Completed folds include a checkpoint, history, metrics, plot, and completion record.
The worker saves these files before it marks the fold complete.
Restarting skips completed folds after hash checks. An unfinished fold repeats from its beginning.
We did not implement recovery from every epoch.

The runner records the candidate list, code, data fingerprints, and dependency versions.
Changes to those inputs stop reuse under the same sweep folder.
Documentation edits do not change the frozen training code.

## A status message to paste into chat

```bash
uv run python HGCN/scripts/A1_03_sweep_report.py status
```

The message shows saved jobs, failures, stage counts, current settings, and the last logged epoch.
It also shows provisional validation leaders. Job percentage does not measure elapsed-time percentage.
Epoch messages occur at epoch 1 and every 25 epochs.

For live terminal updates:

```bash
uv run python HGCN/scripts/A1_03_sweep_report.py watch
```

Ctrl-C stops this monitor, not the separate training process.
Closing Terminal does not stop the background sweep.

## Saved reports

The background monitor refreshes aggregate exports every 30 seconds while training runs.
It exits after training stops. Restart it after resuming training if needed.

| File under `HGCN/results/sweep/main/report/` | Content |
|---|---|
| `status.txt`, `snapshot.json` | Current progress |
| `report.md` | Generated validation report |
| `candidates.csv`, `runs.csv` | Settings, fold outcomes, timings, and validation scores |
| `epoch_history.csv` | Per-epoch histories for completed folds |
| `leaderboard.csv` | Separate screening and complete-fold rankings |
| `events.jsonl` | Completion and failure events, including backfilled artifact timestamps |
| `report_provenance.json` | Reporter and training-manifest hashes |

These generated exports remain ignored by Git.
This wiki is a reviewed narrative snapshot. It does not update itself when a job finishes.

## Mac heat and remote execution

The Mac reported Heavy thermal pressure during the sweep. This is a pressure category, not a temperature in degrees Celsius.
The user chose to continue overnight. The scripts do not include automatic thermal pausing.

A built-in check is:

```bash
sudo powermetrics --samplers thermal -i 1000 -n 1
```

Keep the laptop and charger uncovered on a stable, ventilated surface.
[Apple's guidance](https://support.apple.com/en-us/102336) explains operating conditions and the limits of third-party temperature readings.
The runner uses caffeinate on macOS to prevent idle sleep. It does not provide cooling.

We discussed Colab, but did not migrate or test the workflow there.
A migration needs the code, upstream checkout, frozen prepared inputs, compatible dependencies, and persistent backups after completed jobs.
The current model explicitly uses CPU. A GPU runtime alone does not enable GPU training.

Colab runtimes can terminate, and local runtime files are temporary.
A detached process cannot bypass those limits. See the [Colab FAQ](https://research.google.com/colaboratory/faq.html).
Patient-related files need an approved cloud location before transfer.

## Repository rules

Keep private recordings, clinical labels, checkpoints, embeddings, and individual predictions outside Git.
Clear notebook outputs before committing.
Aggregate wiki tables can be shared with the code.
The [meeting visuals](../results/meeting_visuals_2026-12-01/HGCN_all_results.pdf) contain the earlier result snapshot.
They do not include later sweep outcomes.

## Aim 2 experiments 1-4

The isolated runner reuses the original baseline features. It leaves the Aim 1 sweep unchanged.

```bash
uv run python HGCN/scripts/A2_E1_4_classifier_comparison.py check
uv run python HGCN/scripts/A2_E1_4_classifier_comparison.py start
uv run python HGCN/scripts/A2_E1_4_classifier_comparison.py status
```

The fixed plan contains 24 procedures across five outer folds, giving 120 saved classifier fits.
Each fit can contain several inner fits. The 120 count excludes these inner fits.
Three inner folds select classifier settings and thresholds from training patients only.
A separate result row selects among the planned procedures using those inner scores.

The runner uses one CPU thread and lower process priority.
It saves classifier checkpoints, inner selection records, predictions, and completion checksums after each outer fit.
A restart skips valid completed fits. An unfinished fit repeats.
Code, input, configuration, or dependency changes require a new output folder.

Outputs stay in `HGCN/results/aim2_experiments/exp1_4/`:

- `run.log` and `status.json` show progress.
- `manifest.json` fixes the candidate list, source hashes, and package versions.
- `summary.csv` and `report.md` contain aggregate results after all fits finish.
- `fits/`, `population.csv`, `prepared_features.npz`, and `predictions.csv` contain private derived data.

The run includes the original forests as reproduction checks.
It tests E1 through E4 from the [proposal](A2_E1_10_experiment_plan.md).
It does not run permutation inference. Do not treat an exploratory maximum as a validated improvement.

## Aim 2 validation and follow-up

```bash
uv run python HGCN/scripts/A2_E5_6_validation.py check
uv run python HGCN/scripts/A2_E5_6_validation.py start
uv run python HGCN/scripts/A2_E5_6_validation.py status
```

The fixed plan contains two pairwise-distance classifiers, four site-prediction classifiers, and one site-only cognitive classifier.
All use the existing patient folds and original baseline encoders.
Scaling, PCA, and classifier settings use inner training splits.
Site-prediction scores measure recording-site information. They do not measure cognitive classification.

The runner also validates the two selected Alpha gradient-boosting procedures.
Its primary shuffle preserves labels within each site and outer fold.
Its sensitivity shuffle preserves labels within site only, matching the earlier shared protocol.
Each scheme contains 1,000 shuffles. Every shuffle refits both fixed classifiers.
The analysis adjusts their balanced-accuracy p-values across 34 distinct reported MoCA procedures.

It does not rerun the complete 24-procedure selector in every shuffle.

The runner uses one CPU thread at lower process priority.
It saves every completed shuffle with an integrity checksum. A restart reuses valid completed work.
Outputs stay under `HGCN/results/aim2_followup/validation_e5_site/`.
The folder contains the fixed manifest, observed scores, permutation scores, status, logs, and a report after completion.
Private patient-level files remain ignored by Git.

## E6 site correction

```bash
uv run python HGCN/scripts/A2_E6_site_correction.py check
uv run python HGCN/scripts/A2_E6_site_correction.py start
uv run python HGCN/scripts/A2_E6_site_correction.py status
```

The runner compares uncorrected Alpha radii with within-site standardization.
Each outer fold supplies its own correction parameters from training patients only.
The test patient uses the saved parameters for the known recording site. MoCA labels never enter the correction fit.
The classifier settings and patient folds remain fixed. This comparison does not tune settings.

Two additional matched classifiers measure residual site separation before and after correction.
They use site-aware preprocessing. Their scores do not describe blind prediction of an unknown site.

The corrected cognitive classifier uses 1,000 shuffles per scheme.
The runner reuses the checked reference null from the earlier follow-up and adjusts p-values across 35 reported MoCA procedures.
Each new shuffle has a saved integrity record. A restart reuses valid completed fits and shuffles.
The process uses one CPU thread at lower priority.
Outputs stay under `HGCN/results/aim2_site_correction/alpha_radii/`.

## Inspect the completed final evaluations

```bash
uv run python HGCN/scripts/A1_04_final_evaluation.py status
uv run python HGCN/scripts/A2_01_final_evaluation.py status
```

Both stages completed. Their `run` commands check provenance and reuse valid saved work.
The final Aim 1 results remain separate from the validation-only sweep artifacts.
The original sweep monitor therefore describes search jobs, rather than the later test evaluation.

```bash
uv run python HGCN/scripts/A1_04_final_evaluation.py run
uv run python HGCN/scripts/A2_01_final_evaluation.py run
```

The Aim 2 evaluator saves every observed fold and every signed permutation round.
Its fixed protocol uses two low-priority, single-thread workers.
A restart does not repeat valid completed rounds. Changed frozen inputs or source files stop reuse.
See [final findings](00_final_results_summary.md) for the completed reports and their interpretation.
