# Brain-Network Embeddings After Stroke

ELEC/COMP 576 final project, Rice University. Team: Yash S. Vakilna, Ron Ismaili, Daniel Richards.

We embed MEG brain networks of patients after a minor stroke with three graph encoders of matched size:
two hyperbolic (FHNN, HGCN) and one Euclidean (GCN).

- **Aim 1:** compare the encoders on link prediction (recover hidden edges of each brain graph).
- **Aim 2:** use the frozen embeddings to predict cognitive impairment (MoCA class at 1 and 6 months).

## Layout

| Path | Content |
|---|---|
| [`docs/`](docs) | [Project description](docs/project_description.md) and the [submitted proposal](docs/project_proposal.pdf) |
| [`VCI_FHNN/`](VCI_FHNN) | FHNN arm and the **shared data pipeline** (dataset build, labels, subject folds, edge splits) that all three arms use |
| [`HGCN/`](HGCN) | HGCN arm and the matched three-encoder comparison |
| [`euclidean_gcn/`](euclidean_gcn) | Euclidean GCN arm |
| `pyproject.toml`, `uv.lock` | Python 3.11 environment for the HGCN arm (uv) |

Each arm has its own README with setup and run commands:
[VCI_FHNN/README.md](VCI_FHNN/README.md), [HGCN/README.md](HGCN/README.md) and
[euclidean_gcn/README.md](euclidean_gcn/README.md).

## Run order

1. Put the private `PLV mats` folder in `VCI_FHNN/data/` (ask the data owner). It stays out of Git.
2. Build the shared inputs with the FHNN pipeline. `VCI_FHNN/run_all.sh` (or `run_all.bat`) runs every FHNN step,
   starting with `step0_build_dataset.py` and `make_labels.py`. They write the graphs, folds and labels to
   `VCI_FHNN/data/interim/` and `VCI_FHNN/data/labels/`.
3. HGCN: `uv sync --locked`, then follow [HGCN/README.md](HGCN/README.md).
4. Euclidean GCN: create the environment from `euclidean_gcn/requirements.txt`, then follow
   [euclidean_gcn/README.md](euclidean_gcn/README.md).

The HGCN and Euclidean GCN scripts read the shared inputs and import some scripts from `VCI_FHNN/`, so do step 2 first.

| Arm | Environment |
|---|---|
| FHNN | conda env `vci-fhnn` from `VCI_FHNN/environment.yml` (Python 3.10) |
| HGCN | `uv sync --locked` from `pyproject.toml` (Python 3.11) |
| Euclidean GCN | `euclidean_gcn/requirements.txt` (Python 3.10) |

## Where the reported numbers come from

| Result | Source |
|---|---|
| Aim 1 and Aim 2 with the three matched encoders (FHNN, HGCN, GCN on `cfg36`) | [HGCN/wiki/A2_E20_three_model_comparison.md](HGCN/wiki/A2_E20_three_model_comparison.md) |
| FHNN Aim 1: sweep, tuned model, group template | [results-final-aim1-best.md](VCI_FHNN/deep_learning_wiki/wiki/results/results-final-aim1-best.md), [results-aim1-alpha.md](VCI_FHNN/deep_learning_wiki/wiki/results/results-aim1-alpha.md) |
| Final FHNN model for the 6-month class, per-site results | [final-model-report.md](VCI_FHNN/deep_learning_wiki/wiki/final-model/final-model-report.md) |
| HGCN sweep (baseline vs tuned) | [HGCN/wiki/A1_04_final_evaluation_results.md](HGCN/wiki/A1_04_final_evaluation_results.md) |
| HGCN experiments E1–E18: MCI augmentation, 52 vs 90 regions, MoCA-only reference | [HGCN/wiki/00_experiment_consolidation.md](HGCN/wiki/00_experiment_consolidation.md) |
| Euclidean GCN: small and size-matched GCN, seeds, improvement attempts | [euclidean_gcn/RESULTS.md](euclidean_gcn/RESULTS.md), [euclidean_gcn/IMPROVEMENT_LOG.md](euclidean_gcn/IMPROVEMENT_LOG.md) |

Plain-language summaries: [FHNN](VCI_FHNN/deep_learning_wiki/wiki/final-project/final-project-simplified-report.md),
[HGCN](HGCN/wiki/00_results_explained.md), [Euclidean GCN](euclidean_gcn/SUMMARY_PLAIN.md).

## Data rules

Keep research data and patient-level outputs out of Git, and clear notebook outputs
before committing. Use the shared subject folds in every experiment.
