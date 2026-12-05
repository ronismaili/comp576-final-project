# Data and evaluation

[Wiki home](index.md) | [Progress report](00_progress_report.md)

## The input graphs

The supplied matrices describe five-minute resting-state MEG recordings.
Source imaging estimates activity in the brain from measurements outside the head.
The AAL atlas defines the 90 regions used as graph nodes.

A recording has a separate connectivity matrix for each frequency band.
The original description emphasizes Theta. The aligned study uses Alpha as primary and Theta as an alternative.
Alpha spans 8-12 Hz. Theta spans 4-8 Hz.

| Cohort | Recordings | People | Role |
|---|---:|---:|---|
| VCI | 151 | 79 | Main stroke cohort and cognitive-classification population |
| MCI | 106 | 106 | Additional graphs for encoder learning |
| Combined | 257 | 185 | Shared Aim 1 baseline population |

A person can have several VCI visits. A recording is not necessarily a unique patient.
The binary Aim 2 target uses 71 eligible VCI patients with first-visit graphs and one-month MoCA labels.

## Preparing a graph

1. Select the frequency band by name and check its limits.
2. Check the matrix shape and AAL region order.
3. Set the diagonal to zero, including diagonal NaNs.
4. Reject non-finite off-diagonal values and invalid PLV values.
5. Rank the 4,005 unique region pairs within each recording.
6. Keep exactly 200 pairs, then mirror them across the diagonal.
7. Set kept edges to one and other edges to zero.
8. Use the 90-by-90 identity matrix for node features.

The resulting graph is binary, symmetric, and approximately 5% dense.
Ties use the region-index order. A percentile cutoff alone could retain more than 200 tied edges.
Notebook 1 reports isolated nodes and disconnected components. It does not add replacement edges.

The input graph has no self-connections. The shared encoder normalization later adds self-loops so a region can retain its own information.

Training reads the frozen arrays from `VCI_FHNN/data/interim/`.
Notebook 2 does not execute notebook 1. Notebook 1 supports exploration, while the training scripts reuse the shared prepared inputs.

## Why we use two splits

**Patient splits test transfer to other people.** All visits from one patient stay in one outer fold.
The five-fold design creates a fresh encoder for each fold, band, and configuration.

| Round | Test patients | Patients available for fitting and validation |
|---|---|---|
| 1 | Group 1 | Groups 2, 3, 4, 5 |
| 2 | Group 2 | Groups 1, 3, 4, 5 |
| 3 | Group 3 | Groups 1, 2, 4, 5 |
| 4 | Group 4 | Groups 1, 2, 3, 5 |
| 5 | Group 5 | Groups 1, 2, 3, 4 |

A separate validation group inside each outer training partition selects the checkpoint.
Each patient supplies test predictions once across the five rounds.
We summarize those predictions. We do not select the model from the easiest test fold.

**Edge splits define the prediction task within each graph.** Of the 200 retained edges, 170 remain visible, 10 support validation, and 20 support testing.
Hidden positive edges stay outside the encoder adjacency.
The shared helpers fix validation and test non-edges, with equal positive and negative counts.
Training can sample different non-edges each epoch.

Checkpoint selection uses validation edges from validation patients.
Test scoring uses test edges from test patients.
At inference, the model can inspect the test patient's visible edges without fitting its parameters on that patient.

## Cohorts and sites

The aligned baseline includes VCI and MCI during encoder training and validation.
Its combined test score includes both cohorts, matching Yash's report.
VCI-only and MCI-only test summaries describe separate subsets of those predictions.
They are not separate cohort-only training experiments.

The augmentation comparison instead uses VCI-only validation and testing in both arms.
One arm trains on VCI graphs. The other adds the assigned MCI training graphs.
Both arms use the same VCI patients and evaluation pairs.

VCI includes JHU and UTH. MCI includes UTH and UTSW.
The shared folds use cohort, site, and available MoCA categories for stratification.
Stratification tries to preserve these groups across folds.
Site summaries check performance differences, but mixed-site folds do not test transfer to an unseen scanner site.

## Aim 2 keeps evaluation patients outside encoder fitting

For each outer fold, we load its baseline encoder and freeze its parameters.
That encoder excluded the fold's evaluation patients during training and checkpoint selection.
We encode full 200-edge first-visit graphs because Aim 2 predicts cognition, not hidden edges.

The same encoder embeds the classifier's training and evaluation patients within a fold.
This keeps their coordinates in the same frame.
Classifier tuning uses inner three-fold validation on the classifier's training patients.

The current fixed-baseline encoders support this separation.
The sweep selects settings jointly across outer folds. Reusing its winners in Aim 2 needs fold-specific selection to preserve the separation.

## Sources

- [Project description](../../docs/project_description.md)
- [Shared data and split helpers](../../VCI_FHNN/src/fhnn_data.py)
- [HGCN training](../scripts/A1_01_link_prediction.py) and [configuration](../config/A1_01_link_prediction.yaml)
- [Controlled augmentation](../scripts/A1_02_mci_augmentation.py) and [configuration](../config/A1_02_mci_augmentation.yaml)
- [Aim 2 extraction and checks](../scripts/A2_00_moca_baseline.py)
