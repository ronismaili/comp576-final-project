# Brain-Network Embeddings After Stroke

ELEC/COMP 576 final project, Rice University.

Compare Euclidean and hyperbolic embeddings of MEG brain networks through link
prediction. Then use the embeddings to predict cognitive impairment (MoCA category)
with random forests and SVMs.

## Setup

Use Python 3.11 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
uv run jupyter lab
```

For HGCN setup, notebooks, configuration, and run commands, see
[HGCN/README.md](HGCN/README.md). For results and explanations, read the
[consolidated HGCN experiment record](HGCN/wiki/00_experiment_consolidation.md) and
[plain-language explanation](HGCN/wiki/00_results_explained.md).

## Layout

```text
data/             Private VCI and MCI datasets (ignored)
docs/             Project documents and reference papers
HGCN/             HGCN code, config, notebooks, and local results
euclidean_gcn/    Euclidean GCN implementation and archived reports
pyproject.toml    Python dependencies
uv.lock           Locked dependency versions
VCI_FHNN/         FHNN arm: code, results, figures, wiki; one-click run (see VCI_FHNN/README.md)
```

## VCI_FHNN: the FHNN arm

[`VCI_FHNN/`](VCI_FHNN) holds the fully hyperbolic neural network (FHNN) arm of the project.
It covers Aim 1 (link prediction on alpha- and theta-band PLV graphs) and Aim 2 (MoCA classification from
the FHNN embeddings). It uses its own conda environment (`VCI_FHNN/environment.yml`, Python 3.10).
Read [`VCI_FHNN/README.md`](VCI_FHNN/README.md) for the setup, the run order, and the data rules.

**Run everything:** `VCI_FHNN/run_all.bat` (Windows, double-click) or `VCI_FHNN/run_all.sh`.
The runner skips steps whose output exists. `python run_all.py --list` shows the status of each step.

| Path | Content |
|---|---|
| [`run_all.py`](VCI_FHNN/run_all.py), `run_all.bat`, `run_all.sh` | One-click pipeline (60 steps, alpha and theta, resumable) |
| [`environment.yml`](VCI_FHNN/environment.yml) | Conda environment `vci-fhnn` (PyTorch 2.5.1 CPU, geoopt, scikit-learn) |
| [`config/study_config.yaml`](VCI_FHNN/config/study_config.yaml) | Every frozen study choice: band, threshold, folds, sweep space, sweep winners |
| [`scripts/`](VCI_FHNN/scripts) | One script for each step: dataset, labels, Run 0, sweep, Stage A, Aim 1 evaluation, Aim 2 models and tuning, plots |
| [`src/`](VCI_FHNN/src) | Shared helpers: data loading, fold graphs, edge splits, subnetwork features |
| [`results/`](VCI_FHNN/results) | Group-level results: `run0_original/`, `aim1/` (sweep, Stage A, test scores), `aim2/` (models, tuning, subnetworks). `theta/` sub-folders |
| [`figures/`](VCI_FHNN/figures) | Learning curves, sweep curves, Stage A test curves. `theta/` sub-folder |
| [`deep_learning_wiki/wiki/`](VCI_FHNN/deep_learning_wiki/wiki) | Project wiki (Obsidian): plan, study design, code notes, results, background concepts, source summaries |
| [`deep_learning_wiki/deliverables/`](VCI_FHNN/deep_learning_wiki/deliverables) | Revised 4-page proposal (`.tex`, `.pdf`) and its review notes |
| `data/`, `fhnn_vci_public/`, `logs/`, `runs/` | Local only (git-ignored): PLV matrices and labels, the original FHNN repo, training logs, Run 0 copies |

Start reading here:

- [Project hub](VCI_FHNN/deep_learning_wiki/wiki/final-project/final-project.md)
- [Plain-language report of the FHNN arm](VCI_FHNN/deep_learning_wiki/wiki/final-project/final-project-simplified-report.md)
- [Results overview with the headline numbers](VCI_FHNN/deep_learning_wiki/wiki/results/results-overview.md)
- [Code overview: one page for each script](VCI_FHNN/deep_learning_wiki/wiki/implementation/impl-overview.md)

## Data rules

Keep research data and patient-level outputs out of Git, and clear notebook outputs
before committing. Use shared subject splits across experiments.

See the [description](docs/project_description.md) and
[proposal](docs/project_proposal.pdf) for the full requirements.
