# Graph ML concepts

[Wiki home](index.md) | [Progress report](00_progress_report.md)

## From signals to a graph

**A time series** records a value over time. A brain-region signal is a time series.
**PLV**, or phase-locking value, measures how consistently two signals maintain their phase relationship across observations.
The supplied `plv_rms` matrix summarizes connectivity for a recording and band. It is not the original time series.

High PLV describes functional synchronization. It does not establish a physical nerve connection, causation, or physical closeness.
`ciplv_rms` is a corrected imaginary PLV variant. We discussed it, but the reported experiments use `plv_rms`.

An **adjacency matrix** describes connections between nodes. Entry A[i,j] refers to the pair of regions i and j.
An undirected graph has a symmetric matrix. We count 90 x 89 / 2 = 4,005 unique off-diagonal pairs.

A **weighted graph** retains connection strengths. A **binary graph** keeps only presence or absence.
Our thresholding keeps the strongest 200 pairs within each recording. It removes other pairs from the model graph, not from the original recording.
Sparsity is a study choice, not a guarantee that every graph model improves when we remove edges.

## What an embedding is

An embedding is a numerical representation of an object.
In this project, the encoder gives each brain region a vector, using its graph and node features.
The training objective determines which information those vectors should preserve.

| Object | Meaning | Shape in the aligned baseline |
|---|---|---|
| A | Binary region connections before edge masking | 90 x 90 |
| X | One-hot region identities | 90 x 90 |
| Z | Learned region embeddings | 90 x 3 stored coordinates |

A one-hot region identity has one value of one and other values of zero.
Its position identifies the AAL region. It supplies no patient identity or clinical label.
The adjacency tells the model which regions connect. The feature matrix gives the model a distinct starting input for each region.
Other features could describe regional signal properties or graph structure, but we did not use them in the aligned baseline.

## Encoder, decoder, and training objective

```mermaid
flowchart LR
    A[Visible graph and region features] --> B[HGCN encoder]
    B --> C[Region embeddings]
    C --> D[Decoder scores region pairs]
    D --> E[Training loss updates encoder parameters]
    E --> B
```

The **encoder** produces embeddings. The **decoder** uses pairs of embeddings to score possible connections.
Our Fermi-Dirac decoder converts a distance-based score into an edge probability.

Training compares scores for known training edges and sampled training non-edges.
The loss measures prediction errors. The optimizer adjusts model parameters to reduce that loss.
Validation and test targets do not update those parameters.

This is a graph-autoencoder-style workflow: encode a graph, then reconstruct aspects of its connections.
It is **self-supervised** because the graph supplies training targets without MoCA labels.
A good edge-prediction score does not guarantee useful cognitive-classification features.

## GCN, HGCN, and GraphSAGE

A **graph ML model** uses nodes, connections, and any supplied features to learn a prediction or representation.
A graph convolutional network, or **GCN**, combines each node's representation with information from neighboring nodes.
One layer uses direct neighbors. Additional layers can carry information from more distant neighbors.

[The GCN paper](https://arxiv.org/abs/1609.02907) describes a Euclidean graph-convolution model.
[The HGCN paper](https://arxiv.org/abs/1910.12933) extends graph convolution to hyperbolic geometry.
Our runner uses the HGCN class in the local [FHNN upstream checkout](https://github.com/dimitriospantazis/fhnn_vci_public).
The [original HGCN repository](https://github.com/HazyResearch/hgcn) remains a useful learning reference.

We also discussed **GraphSAGE**, an older inductive alternative that learns embeddings by aggregating neighbor features.
See its [paper](https://arxiv.org/abs/1706.02216) and [original implementation](https://github.com/williamleif/GraphSAGE).
We did not train GraphSAGE in the HGCN arm.

## Why hyperbolic embeddings store an extra coordinate

Euclidean space uses ordinary flat geometry. Hyperbolic space has negative curvature and can represent tree-like hierarchies efficiently.
A hub connects to many other nodes. A hierarchy can contain nested groups within larger groups.
These patterns motivate the brain-graph comparison. They do not prove that hyperbolic embeddings must perform better.

A radius measures distance from the hyperbolic origin, not physical distance inside the brain.
Our baseline has two intrinsic dimensions in the hyperboloid model.
It stores three coordinates constrained by one equation:

```text
-x0^2 + x1^2 + x2^2 = -1, with x0 > 0
```

Only two coordinates can vary independently. The third follows the constraint.
The extra coordinate belongs to this representation. Other hyperbolic models can use a different storage convention.
Earlier discussion used eight-dimensional examples. The aligned results and current sweep use two intrinsic dimensions.

## Turning 90 region embeddings into patient information

Ninety node vectors are not automatically one patient vector.
Aim 2 needs a defined representation that the classifier can compare across patients.
We tried four approaches:

| ID | Approach | Patient information |
|---|---|---|
| M3, primary | Geodesic SVM | Distances between corresponding regional embeddings across patients |
| M1 | Radii and random forest | 90 distances from the hyperbolic origin |
| M4 | Tangent coordinates and logistic regression | 180 Euclidean tangent coordinates |
| M2 | Radii and RBF-SVM | The same 90 radius features, with another classifier |

These are downstream classifiers using frozen HGCN encoders.
They are not four new encoder architectures. Primary means designated before seeing results, not the highest observed score.

## What the metrics mean

**ROC-AUC** measures how well scores rank positives above negatives across thresholds.
**Average precision**, or AP, summarizes precision and recall over ranked predictions.
Neither metric is ordinary classification accuracy. A random ranking has an expected ROC-AUC of 0.5.

For Aim 2, **balanced accuracy** averages recall for the normal and impaired categories.
An always-normal prediction has 59.2% ordinary accuracy in our population, but only 50% balanced accuracy.
**Macro-F1** averages the F1 score of each category with equal weight.
A **confusion matrix** counts correct predictions and both kinds of classification error.

A confidence interval describes uncertainty under a specified resampling procedure.
An interval crossing zero does not establish an augmentation benefit.
An interval covering 50% balanced accuracy does not establish reliable classification above chance.

A permutation test shuffles labels and repeats classifier fitting.
Our pilot shuffles labels within sites, then applies Holm adjustment across four classifiers per band.
Its 20 shuffles are not the planned final 1,000-shuffle analysis.
