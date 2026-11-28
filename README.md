# Brain-Network Embeddings After Stroke

ELEC/COMP 576 final project, Rice University.

Compare Euclidean and hyperbolic embeddings of MEG brain networks through link
prediction, then use the embeddings to predict cognitive impairment (MoCA category)
with random forests and SVMs.

## Setup

Use Python 3.11 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
uv run jupyter lab
```

Start with `notebooks/01_explore_connectivity.ipynb`, then run
`notebooks/02_hgcn_link_prediction.ipynb` for the HGCN baseline. The second notebook
requires the [upstream code](https://github.com/dimitriospantazis/fhnn_vci_public)
in a local `fhnn_vci_public/` folder.

## Layout

```text
data/             Private VCI and MCI datasets (ignored)
docs/             Project documents and reference papers
notebooks/        Analysis and experiments
results/          Generated experiment runs (ignored)
pyproject.toml    Python dependencies
uv.lock           Locked dependency versions
```

Keep research data and patient-level outputs out of Git, and clear notebook outputs
before committing. Use shared subject splits across experiments.

See the [description](docs/project_description.md) and
[proposal](docs/project_proposal.pdf) for the full requirements.
