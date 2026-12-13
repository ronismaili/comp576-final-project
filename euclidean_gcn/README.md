# Euclidean GCN arm

The flat-space (Euclidean) control for the hyperbolic encoders. A two-layer GCN autoencoder runs through the
same data, subject folds, edge splits, metrics and statistics as the FHNN arm in [`../VCI_FHNN/`](../VCI_FHNN).

## Read

| File | Content |
|---|---|
| [RESULTS.md](RESULTS.md) | Technical results for Aim 1 and Aim 2, limitations, and the full reproduction table (section 6) |
| [SUMMARY_PLAIN.md](SUMMARY_PLAIN.md) | The same results in plain language, with a glossary (figures in `figures/plain/`) |
| [IMPROVEMENT_LOG.md](IMPROVEMENT_LOG.md) | Every improvement attempt, including negative results (the `improve_*` scripts) |

## Setup

Python 3.10, versions pinned to match the FHNN environment:

```bash
uv venv euclidean_gcn/.venv --python 3.10
uv pip install --python euclidean_gcn/.venv/bin/python -r euclidean_gcn/requirements.txt
```

The data are not in the repository. Build the shared inputs first with `VCI_FHNN/scripts/step0_build_dataset.py`
(alpha, then `--band Theta`) and `VCI_FHNN/scripts/make_labels.py`. The scripts here import parts of
`VCI_FHNN/scripts/` unchanged.

## Run

Run from the repository root. [RESULTS.md, section 6](RESULTS.md#6-reproduce) lists every step. In short:

| Step | Scripts |
|---|---|
| Check the setup | `phase1_smoke.py`, `test_equivalence.py`, `test_integrity.py` |
| Aim 1 | `run_gcn_matrix.py` → `summarize_matrix.py` → `aim1_compare.py`; sweep: `sweep_gcn.py` |
| Aim 2 | `aim2_embed_gcn.py` → `aim2_classify_gcn.py --band <Alpha/Theta> --task <current/moca6m>` → `summarize_aim2.py` |
| Figures | `plot_aim1.py`, `plot_aim2.py`, `plot_architecture.py`, `plot_plain.py` |

## Layout

| Path | Content |
|---|---|
| `scripts/` | Training (`gcn_lib.py`, `train_fold.py`, `euclid_patch.py` for size matching), runners, summaries, plots, checks |
| `results/` | Aggregate CSV and JSON results (no subject-level data) |
| `figures/` | Result figures; `figures/plain/` for the plain-language summary |
| `runs/` | Embeddings, per-subject predictions and checkpoints (local only, git-ignored) |
