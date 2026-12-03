# HGCN

HGCN learns embeddings of MEG brain graphs for link prediction and one-month MoCA classification.

Start with the [progress report](wiki/progress-report.md) or [wiki](wiki/index.md).
They explain the completed baseline, MCI comparison, Aim 2 pilot, and current sweep.
See the [Aim 2 experiment proposal](wiki/aim2-experiments.md) for planned classification improvements.

## Setup

Use Python 3.11 and run these commands from the repository root:

```bash
uv sync --locked
uv run python HGCN/scripts/hgcn.py --check
```

The upstream checkout belongs in `HGCN/fhnn_vci_public/`:
[upstream repository](https://github.com/dimitriospantazis/fhnn_vci_public).
Use the same prepared inputs, patient folds, and edge splits as Yash's pipeline.
Shared inputs remain under `VCI_FHNN/data/interim/`.
Aim 2 also needs the private label table configured in `config/aim2.yaml`.

## Run experiments

These commands start fresh experiment runs:

```bash
uv run python HGCN/scripts/hgcn.py
uv run python HGCN/scripts/augmentation.py
uv run python HGCN/scripts/aim2.py
```

Their settings are in `config/hgcn.yaml`, `config/augmentation.yaml`, and `config/aim2.yaml`.
All three runners support `--check`.
The augmentation comparison uses identical VCI validation/test patients and edge pairs in both arms.
The default Aim 2 run uses original baseline encoders and a preliminary 20-permutation budget.
The planned final permutation budget is 1,000:

```bash
uv run python HGCN/scripts/aim2.py --permutations 1000
```

## Aim 2 experiments 1-4

These comparisons reuse the saved baseline embeddings and full PLV matrices. They do not retrain encoders.

```bash
uv run python HGCN/scripts/aim2_experiments.py check
uv run python HGCN/scripts/aim2_experiments.py start
uv run python HGCN/scripts/aim2_experiments.py status
```

Settings are in `config/aim2_experiments.yaml`. The runner saves each fit and skips valid completed fits after a restart.
It uses one CPU thread at lower process priority. Results remain exploratory, without permutation inference.
See [the experiment proposal](wiki/aim2-experiments.md) and [running guide](wiki/operations.md).

## Aim 2 validation and follow-up

```bash
uv run python HGCN/scripts/aim2_followup.py check
uv run python HGCN/scripts/aim2_followup.py start
uv run python HGCN/scripts/aim2_followup.py status
```

Settings are in `config/aim2_followup.yaml`. This runner tests pairwise geometry, site diagnostics, and the two selected Alpha classifiers.
Each permutation scheme uses 1,000 label shuffles. Completed fits and shuffles survive a restart.
The output folder is `HGCN/results/aim2_followup/validation_e5_site/`.
See [the completed follow-up report](wiki/aim2-followup-report.md) for results, a figure, and interpretation limits.

## E6 site correction

```bash
uv run python HGCN/scripts/aim2_site_correction.py check
uv run python HGCN/scripts/aim2_site_correction.py start
uv run python HGCN/scripts/aim2_site_correction.py status
```

This fixed comparison tests training-only within-site standardization of Alpha radii.
It preserves the classifier, patient folds, original encoders, and earlier results.
Settings are in `config/aim2_site_correction.yaml`. Completed classifier fits and permutation rounds survive a restart.
See [the E6 report](wiki/aim2-site-correction-report.md) for the completed comparison and its limits.

## Run or resume the sweep

```bash
uv run python HGCN/scripts/sweep.py start
uv run python HGCN/scripts/sweep_report.py start
```

Training and report monitoring run independently in the background.
Restarting training skips completed folds after integrity checks. An unfinished fold repeats from its beginning.
The sweep uses `config/sweep.yaml` and never scores test edges during tuning.

For a short status message to paste into chat:

```bash
uv run python HGCN/scripts/sweep_report.py status
```

See [running and monitoring](wiki/operations.md) for live updates, saved reports, recovery, and runtime considerations.
See [the experiment record](wiki/experiments.md) for the search budget and ranking rule.

## Notebooks and layout

| Path | Purpose |
|---|---|
| [Notebook 1](notebooks/01_explore_connectivity.ipynb) | Explore preparation and graph checks |
| [Notebook 2](notebooks/02_hgcn_link_prediction.ipynb) | Run aligned link prediction without executing notebook 1 |
| [Notebook 3](notebooks/03_moca_classification.ipynb) | Run and inspect Aim 2 |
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
