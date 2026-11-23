# Brain-Network Embeddings After Stroke

ELEC/COMP 576 final project, Rice University.

Compare Euclidean and hyperbolic embeddings of MEG brain networks through link
prediction, then use the embeddings to predict cognitive impairment (MoCA category)
with random forests and SVMs.

## Setup

Use Python 3.11 and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync --extra graph --extra notebooks --extra dev
uv run python scripts/inspect_data.py
uv run jupyter lab
```

## Repository layout

```text
configs/                  Shared settings and encoder configuration templates
data/                     Private VCI and MCI datasets (ignored)
docs/                     Project description, proposal, and reference papers
notebooks/                Data exploration
scripts/                  Runnable commands, including the data inventory
src/brain_embeddings/     Shared processing, models, training, and evaluation
tests/                    Tests as functionality is implemented
results/                  Metrics and figures; private/generated outputs ignored
pyproject.toml            Python dependencies and tool configuration
```

## Important notes

- Keep research data and patient-level outputs out of Git, and clear notebook outputs before committing.
- Share preprocessing, subject splits, seeds, and embedding dimensions across models. Keep all recordings from one
  subject in the same split.

See the [project description](docs/project_description.md) and
[proposal](docs/project_proposal.pdf) for methods, evaluation requirements, and deadlines.
