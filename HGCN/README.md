# HGCN

HGCN link prediction using the same prepared graphs, patient folds, edge pairs,
and evaluation helpers as Yash's FHNN pipeline. Includes a controlled MCI
augmentation experiment and an initial one-month MoCA classification pipeline.

## Run

From the repository root, using the shared Python 3.11 uv environment:

```bash
uv sync --locked
uv run python HGCN/hgcn.py --check
uv run python HGCN/hgcn.py
```

For the controlled VCI-only versus VCI+MCI training comparison:

```bash
uv run python HGCN/augmentation.py
```

For initial Aim 2 classification using the existing baseline encoders:

```bash
uv run python HGCN/aim2.py
```

All three runners support `--check`. Settings are in `hgcn.yaml`,
`augmentation.yaml`, and `aim2.yaml`, respectively. The augmentation comparison
uses identical VCI validation/test patients and edge pairs in both arms.
Aim 2 uses full first-visit graphs, the same outer patient folds, and four
pre-specified classifiers. Its default **20-permutation pilot is preliminary**;
the planned final budget is 1,000 permutations (`--permutations 1000`).
The initial Aim 2 run uses the original baseline encoders, not the new ablation arms.

Or open [notebook 1](notebooks/01_explore_connectivity.ipynb) to inspect graphs and
[notebook 2](notebooks/02_hgcn_link_prediction.ipynb) to run the baseline, and
[notebook 3](notebooks/03_moca_classification.ipynb) for Aim 2.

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
hgcn.yaml           HGCN baseline settings
augmentation.py     Controlled MCI augmentation runner
augmentation.yaml   Fixed comparison settings
aim2.py             Full-graph features and MoCA classification
aim2.yaml           Aim 2 source encoders, models, and permutation budget
notebooks/          Graph exploration and experiment notebooks
results/            Saved runs, checkpoints, scores, plots (ignored)
fhnn_vci_public/    Local upstream model code (ignored)
```

Each new run writes a unique folder under `HGCN/results/`. Existing runs were moved
without changing their contents; their frozen configs and source hashes describe
the original run locations. Keep patient-level outputs out of Git and clear
notebook outputs before committing. Shared dependencies stay in the root
`pyproject.toml` and `uv.lock`.
