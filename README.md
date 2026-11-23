# Brain-Network Embeddings for Cognitive Impairment After Stroke

ELEC/COMP 576 final project at Rice University.

Compare Euclidean and hyperbolic graph representations of resting-state MEG
connectivity, then test whether the learned representations predict cognitive
impairment after minor stroke.

## Current status

The repository contains the project scaffold, experiment configuration templates,
a data-inventory command, and an introductory notebook. Encoder implementations,
preprocessing, training, and evaluation are not implemented yet. The local
`fhnn_vci_public/` directory is an ignored upstream reference, not an integrated
dependency of this package.

The team is Yash S. Vakilna, Ron Ismaili, and Daniel Richards. The proposal says
each member owns an encoder and evaluates both aims, but does not assign models
to specific members. GraphSAGE remains a proposed extension.

## Project aims

1. **Link prediction:** train graph encoders without cognitive labels and evaluate
   held-out connections in graphs from unseen subjects using ROC-AUC and average
   precision.
2. **MoCA classification:** freeze the encoder, convert each subject's node
   embeddings to patient features, and evaluate random forest and RBF-SVM
   classifiers using balanced accuracy, macro-F1, and confusion matrices.

The proposed encoders are FHNN/HyboNet, HGCN, GCN autoencoder, and node2vec. Compare
against majority-class, raw-connectivity, node-degree, and shuffled-label baselines.

## Repository layout

```text
configs/                  Shared experiment settings and encoder templates
data/                     Private VCI and MCI data (ignored by Git)
docs/                     Project description and submitted proposal
fhnn_vci_public/          Local upstream reference code (ignored by Git)
notebooks/                Exploratory analysis; start with notebook 01
scripts/                  Runnable experiment entry points as they are implemented
src/brain_embeddings/
    data.py               Shared data loading and inventory
    graphs.py             Graph construction and input features
    splits.py             Subject-level and within-graph edge splits
    models/               Encoder-specific implementations
    pretrain.py           Shared neural-encoder training
    decoding.py           Distance decoder and probability margin loss
    features.py           Node embeddings to patient feature vectors
    evaluation.py         Shared metrics and classification pipeline
tests/                    Future graph-construction and split-isolation checks
results/
    metrics/              Aggregate, de-identified experiment summaries
    figures/              Aggregate plots for the report and presentation
    embeddings/           Generated embeddings (ignored)
    checkpoints/          Model weights (ignored)
    features/             Patient-level derived features (ignored)
    predictions/          Patient-level predictions (ignored)
```

## Setup

Use Python 3.11. Dependencies are declared in `pyproject.toml`; installation and
compatibility with the older upstream code still need to be verified.

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra graph --extra notebooks --extra dev
uv run python scripts/inspect_data.py
uv run jupyter lab
```

Alternatively, with an existing Python 3.11 interpreter:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[graph,notebooks,dev]'
python scripts/inspect_data.py
jupyter lab
```

Configure PyCharm to use `.venv/bin/python`. The `graph` extra adds PyTorch and
PyTorch Geometric. Specialized extensions for methods such as node2vec may need
additional installation after selecting the PyTorch version and platform; see
the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

After the first successful `uv sync`, review and commit the generated `uv.lock`
so team members can reproduce the resolved dependency versions.

The inventory command also works without installing dependencies:

```bash
python3 scripts/inspect_data.py
```

It counts files, not unique subjects or usable labels, and prints no patient IDs.

## Data and preprocessing contract

Keep the existing `data/VCI/` and `data/MCI/` layout. The supplied inventory has
151 VCI recordings and 106 MCI recordings. VCI has repeated visits; these counts
are not unique-patient counts. A JHU clinical CSV is present, but subject/visit
matching, usable one-month MoCA labels, and UTH label availability need checking.

The proposal specifies theta-band `band(2).plv_rms` in MATLAB, equivalent to
`S["band"][1].plv_rms` after the documented SciPy loading procedure. Each graph
has 90 AAL regions. Clear the diagonal, check off-diagonal finite values and
symmetry, and retain the strongest 5% of unique undirected edges per graph.
Use one-hot region identities as node features. Decide and share rounding and
tie-handling rules before generating graphs.

MCI graphs augment link-prediction training only; MoCA classification uses VCI.
All sessions and bands from the same subject must stay in the same subject split.
Within each graph, reserve 5% of edges for validation and 10% for testing. These
edge fractions are separate from the subject-level split, which is not specified
in the proposal. Held-out edges must not appear in encoder inputs, training loss,
or features derived from connectivity. Reserve classification test subjects from
encoder training as well, and fit feature scaling and classifier selection only
on the appropriate training folds.

For neural encoders, the proposal specifies a distance-based Fermi-Dirac decoder
and a margin loss on positive/negative edge probabilities. node2vec uses its own
random-walk objective. Neural encoders use a proposed 90 -> 24 -> d architecture;
the output dimension must be agreed across the team. For Lorentz models, record
intrinsic dimension separately from the extra ambient coordinate.

## First steps

1. Run `python3 scripts/inspect_data.py` to check the supplied files.
2. Open `notebooks/01_explore_connectivity.ipynb` to inspect one theta matrix.
3. Agree on model ownership, output dimension, margin, subject splits, and seeds.
   Null configuration values deliberately identify decisions still needed.
4. Implement shared graph construction and split handling before encoder training.
5. Integrate one encoder, save its complete run configuration, and evaluate Aim 1.
6. Add patient feature extraction, classifier evaluation, and the shared baselines.

Config files are templates; no training program currently consumes them. Use the
same graphs and splits for every encoder, document the parameter counts, and
compare training with and without MCI augmentation. Do not assume that a model
will exceed the proposal's performance targets.

## Data handling and results

Research matrices, clinical records, patient-level outputs, and model weights
stay out of Git. Clear notebook outputs before committing; the starter notebook
contains no saved data or figures. Only publish aggregate metrics and figures
after checking that they contain no subject identifiers or patient-level records.
The ignore rules protect designated paths, not the contents of arbitrary files.

Save each experiment's configuration, seed, split identifier, parameter count,
and aggregate metrics together. Confidence intervals should respect repeated
recordings grouped by subject. Fixed graph density does not eliminate site effects;
evaluate site differences explicitly.

## Project documents and timeline

- [Project description](docs/project_description.md): practical data and task guide.
- [Project proposal](docs/project_proposal.pdf): submitted methods and commitments.

Where the description offers examples, follow the proposal's explicit settings
unless the team agrees on and records a revision.

| Milestone | Proposal date (2026) |
| --- | --- |
| Link prediction complete | December 1 |
| MoCA classification complete | December 6 |
| Poster and presentation | December 8-9 |
| Final report | December 15 |

## Reference implementations

- [VCI FHNN code base](https://github.com/dimitriospantazis/fhnn_vci_public)
- [HGCN](https://github.com/HazyResearch/hgcn)
- [Fully hyperbolic neural networks](https://github.com/chenweize1998/fully-hyperbolic-nn)
- [MEG HGCN / hyperBrain](https://github.com/ColeSBaker/hyperBrain)
- [MEG FHNN / age prediction](https://github.com/Hramir/age_prediction)
- [GraphSAGE, proposed extension](https://github.com/williamleif/GraphSAGE)

Record source versions and preserve upstream licenses and attribution when
integrating code. Do not assume the original repositories run unmodified in the
new project environment.
