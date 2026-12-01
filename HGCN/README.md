# HGCN

HGCN link prediction using the same prepared graphs, patient folds, edge pairs,
and evaluation helpers as Yash's FHNN pipeline. MoCA classification is not yet implemented.

## Run

From the repository root, using the shared Python 3.11 uv environment:

```bash
uv sync --locked
uv run python HGCN/hgcn.py --check
uv run python HGCN/hgcn.py
```

Or open [notebook 1](notebooks/01_explore_connectivity.ipynb) to inspect graphs and
[notebook 2](notebooks/02_hgcn_link_prediction.ipynb) to run the experiment.

Edit [hgcn.yaml](hgcn.yaml) before running. Defaults: alpha and theta, five folds,
seed 0, two intrinsic dimensions. Checkpoints are selected on validation; test
pairs are scored after every configured checkpoint has been selected.

## Local prerequisites

- Clone the [upstream repository](https://github.com/dimitriospantazis/fhnn_vci_public)
  into `HGCN/fhnn_vci_public/`.
- Shared recordings remain under the repository's `data/` directory.
- Shared arrays, `manifest.csv`, and label-stratified `splits.csv` remain under
  `VCI_FHNN/data/interim/`; they are created by Yash's scripts. Preserve frozen
  assignments and use the same clinical-label inputs when reproducing them.

## Layout

```text
hgcn.py             Training and evaluation runner
hgcn.yaml           HGCN experiment settings
notebooks/          Graph exploration and experiment notebooks
results/            Saved runs, checkpoints, scores, plots (ignored)
fhnn_vci_public/    Local upstream model code (ignored)
```

Each new run writes a unique folder under `HGCN/results/`. Existing runs were moved
without changing their contents; their frozen configs and source hashes describe
the original run locations. Keep patient-level outputs out of Git and clear
notebook outputs before committing. Shared dependencies stay in the root
`pyproject.toml` and `uv.lock`.
