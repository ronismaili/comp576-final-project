---
title: Graph Neural Networks
type: concept
sources: [vci-meg-report-draft, net-sci-pd-eeg-fhnn]
tags: [final-project, gnn, architecture, message-passing]
updated: 2026-11-11
---

# Graph Neural Networks

**Graph neural networks (GNNs)** learn on graphs by **message passing**. Each node repeatedly aggregates transformed features from its neighbours, with weights **shared across nodes**. The lecture PDFs do not cover GNNs, so this page is mostly *(background)*. It is here because the [[final-project]] data are graphs (90-node brain networks) and its embedding model ([[hyperbolic-neural-networks|FHNN]]) is a GNN. The [[vci-meg-report-draft]] mentions only the adjacency-based aggregation step.

## Core idea *(background)*
- **GCN layer** (Kipf & Welling 2017): $H^{(l+1)}=\sigma\big(\tilde D^{-1/2}\tilde A\tilde D^{-1/2}H^{(l)}W^{(l)}\big)$ with $\tilde A=A+I$. Neighbours are averaged with symmetric normalization, then a shared linear map is applied.
- **General message passing:** $h_v'=\phi\big(h_v,\ \bigoplus_{u\in\mathcal N(v)}\psi(h_u,h_v,e_{uv})\big)$, where $\bigoplus$ is sum, mean, max or attention.
- **Graph-level tasks** (one label per subject, as here) need a **readout**: mean/sum pooling over nodes, attention pooling, or hierarchical pooling. The FHNN pipeline's "average radius within subnetworks" is a hand-designed readout.

## Mapping to course ideas

| Course concept | Graph analogue *(background)* |
|---|---|
| [[convolutional-layer]]: local receptive field, weight sharing, translation equivariance | Neighbourhood aggregation, weights shared over nodes, **permutation** equivariance |
| Pooling and global average pooling ([[cnn-architectures]]) | Readout / graph pooling |
| [[attention-and-transformers]] | GAT is attention restricted to graph edges. A Transformer is a GNN on the **complete graph**, which is why [[positional-encoding]] is needed |
| [[autoencoders]], [[variational-autoencoder]] | GAE/VGAE: GNN encoder + inner-product decoder trained to reconstruct $A$. See [[link-prediction]] |
| [[word-embeddings]] (word2vec) | DeepWalk/node2vec: word2vec on random walks |
| Vanishing depth benefit ([[backpropagation]]) | **Over-smoothing:** deep GNNs make node features indistinguishable, so 2–3 layers is typical |

## Brain-connectome specifics *(background)*
- **Fixed node identity:** the atlas defines node *i* for everyone. Models can therefore use node-specific parameters or one-hot node features, which helps with small n. The net-sci FHNN does exactly this: one-hot parcel features, one encoder shared across subjects, so a subject's embedding differs only through its adjacency ([[net-sci-pd-eeg-fhnn]]).
- **Dense weighted graphs:** PLV is defined for every pair, so practitioners threshold (top-k%, kNN, or per-subject density matching) or use edge weights directly.
- **Connectome-specific architectures:** BrainNetCNN (Kawahara et al. 2017) uses edge-to-edge and edge-to-node cross-shaped filters on the adjacency matrix. BrainGNN (Li et al. 2021) uses ROI-aware convolution and pooling. Brain Network Transformer (Kan et al. 2022).
- Simple baselines such as **logistic regression or an SVM on the vectorized upper triangle** (4005 features with strong L2 or PCA) are often competitive at small n. Include one.

## Related
[[hyperbolic-neural-networks]] · [[link-prediction]] · [[convolutional-layer]] · [[attention-and-transformers]] · [[brain-network-graph-metrics]] · [[meg-functional-connectivity]] · [[final-project]]

## Sources
[[vci-meg-report-draft]] (aggregation step only) · [[net-sci-pd-eeg-fhnn]] (Lorentz aggregation, one-hot node features); the rest is background
