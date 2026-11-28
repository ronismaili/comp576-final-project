---
title: Link Prediction as Self-Supervision
type: concept
sources: [vci-meg-report-draft, vci-aazhang-talk-outline, net-sci-pd-eeg-fhnn, baker-2024-hyperbolic-meg-scd, ramirez-2025-fhnn-aging, xu-2021-mg2g-meg-ad]
tags: [final-project, self-supervised, gnn, embeddings]
updated: 2026-11-27
---

# Link Prediction

**Link prediction** hides some edges of a graph along with an equal number of non-edges, and trains a model to tell which pairs are connected. No labels are needed, so it is a **self-supervised** pretext task. The node embeddings it produces are reused downstream. In the [[final-project]] the [[hyperbolic-neural-networks|FHNN]] is trained this way, and the MoCA classification is a **separate** step. This separation is why the sources argue there is no label leak.

## Recipe (from the sources, details *(background)*)
1. Split edges into train / held-out. Sample **negative** pairs (non-edges), matched in number.
2. Encode nodes with a GNN to get $z_v$.
3. Score each pair: a Fermi–Dirac function of hyperbolic distance (FHNN), an inner product $\sigma(z_u^\top z_v)$ (GAE), or an MLP.
4. Train with a margin (ranking) loss or binary cross-entropy. Evaluate with ROC-AUC / average precision on held-out edges.

## Worked setup ([[net-sci-pd-eeg-fhnn]])
- For each subject: binarize the top 5% of edges as $\mathcal E_s^+$, then sample $|\mathcal E_s^+|$ non-edges uniformly as $\mathcal E_s^-$. Pool $\mathcal E^\pm=\bigcup_s\mathcal E_s^\pm$ into one margin loss for **one shared encoder**.
- **Split by subject** (70/20/10): validation and test edges come from **unseen subjects**, so the test measures generalization across brains, not just filling in held-out edges of a known graph.
- **As a benchmark:** keep the model fixed and swap the connectivity estimator (PLV vs AEC). Higher held-out AUC is read as "this estimator's graphs have more learnable structure". Caveat: source leakage makes neighbouring-parcel edges transitive and easy to predict, so learnability can reward artefacts. Compare against a leakage-corrected estimator and a spatial-null graph *(background reasoning)*.
- **CIs:** edges within a subject are dependent. Bootstrap **test subjects** and average per-subject AUC (the `.tex` has this version commented out) rather than pooling edges into Clopper–Pearson or Hanley–McNeil intervals.

## Prior MEG results
- [[xu-2021-mg2g-meg-ad]]: Gaussian node embeddings (MG2G) on weighted mutual-information graphs, edges split 85/10/5 **within** graphs. Link prediction is used only to **choose the embedding size**: test AUC peaks at about 0.96 for $L=16$ and falls at $L=32$ *(figure)*.
- [[baker-2024-hyperbolic-meg-scd]]: HGCN, 20% global threshold, MAP 0.952 at D = 3; it beat a Euclidean GCN at every dimension tested (GCN 0.563 at D = 2, 0.827 at D = 8). Its loss regresses Fermi–Dirac probabilities onto continuous PLV, so the training targets are not binary. The CV splits **by participant**, and both scans of one subject stay in one fold.
- [[ramirez-2025-fhnn-aging]]: FHNN, test AUC-ROC 0.895 on Cam-CAN, though its own grid-search text reports about 0.70. The 587 graphs are split 70/20/10, but the age regression refers to a 70/30 split.
- Project plan: train on VCI + MCI with subject-level splits ([[project-readme]]). Code defaults are 5% val / 10% test edges, but the current code hides them from the encoder input without ever scoring them; its logged metrics are computed on all edges ([[fhnn-vci-code]]).

## Same idea elsewhere in the course
- **word2vec skip-gram with negative sampling** ([[word-embeddings]]): predict whether a (word, context) pair co-occurs, against sampled negatives. The co-occurrence graph is the graph. Lec 10's "word2vec ≈ implicit PMI factorization" has a graph analogue: link-prediction embeddings implicitly factorize a transformed adjacency matrix *(background)*.
- **Masked autoencoding** ([[autoencoders]], MAE / BERT): hide part of the input and reconstruct it. Masked-edge prediction is the graph version.
- **Metric learning** ([[siamese-networks-and-face-recognition]]): the margin loss over positive and negative pairs is a triplet-style loss.

## Caveats for the project
- **Objective mismatch:** the embedding is optimized to reconstruct edges, not to separate outcome groups. Nothing guarantees that outcome-relevant variation survives. End-to-end or semi-supervised fine-tuning is the natural deep-learning extension ([[transfer-learning]]).
- **Binarization at 5% density** discards weight information. The model only learns which edges are in the top 5%.
- Because it is label-free, link prediction can use **all 90 recruited subjects × 5 bands**, including unlabeled ones, which gives more pretraining data than the 53 labeled.

## Related
[[hyperbolic-neural-networks]] · [[graph-neural-networks]] · [[word-embeddings]] · [[autoencoders]] · [[transfer-learning]] · [[final-project]]

## Sources
[[vci-meg-report-draft]] · [[vci-aazhang-talk-outline]] · [[net-sci-pd-eeg-fhnn]] · [[baker-2024-hyperbolic-meg-scd]] · [[ramirez-2025-fhnn-aging]] · [[xu-2021-mg2g-meg-ad]]
