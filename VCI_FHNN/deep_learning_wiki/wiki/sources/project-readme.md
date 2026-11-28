---
title: "Project README: Brain-Network Embeddings for Predicting Cognitive Impairment After Stroke"
type: source
raw: "raw/project/README.md"
sources: [project-readme]
tags: [final-project, plan, link-prediction, classification, moca, related-work]
updated: 2026-11-16
---

# Project README: the Working Plan

The README in the project folder is the **current working plan** for the [[final-project]]. It was written in this wiki's earlier sessions and is now ingested as a source. Each team member takes **one embedding method** (Euclidean or hyperbolic) and runs it through two shared tasks. **Task 1** is link prediction on VCI graphs augmented with MCI graphs. **Task 2** is RF/SVM classification of 3-class MoCA from frozen embeddings. Everyone uses the same graphs, splits and dimension, so the results form one comparison table.

## Data (summary)
- **VCI** (main, labelled): sites UTH (Elekta) and JHU (KIT); `ses-01`…`ses-04` = 1/6/12/24 months; 73/41/28/9 files.
- **MCI** (augmentation only): UTH 60 + UTSW 46. Used **only** for Task 1 and never in a VCI test set.
- 257 graphs × 5 bands. The adjacency matrix is `band(k).plv_rms` (theta is MATLAB `band(2)` = Python index 1). Zero the NaN diagonal. Keep the **top 5% per subject**, about 200 edges.
- Site effect: stratify CV by site or report results per site.
- Format details: [[meg-functional-connectivity]].

## Tasks

| | Task 1: link prediction | Task 2: MoCA classification |
|---|---|---|
| Train data | VCI + MCI graphs (± other bands/sessions) | VCI `ses-01` embeddings, frozen |
| Split | **By subject**; all sessions of a subject on one side | Stratified subject-level CV (LOSO or repeated k-fold) |
| Model | One encoder per participant | RF and SVM |
| Features | — | Radius per region (90), mean radius per subnetwork (8), or concatenated coordinates |
| Metrics | ROC-AUC, AP; with vs without MCI | Balanced accuracy, macro-F1, confusion matrix |

**Required baselines:** majority class, raw PLV edges → RF/SVM, node degree → RF/SVM, and a shuffled-label permutation test.

**Target:** 1-month MoCA in 3 classes: normal ≥ 26, mild 19–25, severe ≤ 18. If the severe class is too small, fall back to normal vs impaired.

## Participant split

| # | Method | Geometry | Code |
|---|---|---|---|
| 1 | FHNN / HyboNet | Hyperbolic | [[fhnn-vci-code]] `model=HyboNet` |
| 2 | HGCN | Hyperbolic | same, `model=HGCN` |
| 3 | GCN autoencoder (matched size) | Euclidean | same, `model=GCN, manifold=Euclidean` |
| 4 | node2vec or VGAE | Euclidean, shallow | PyTorch Geometric |
| opt. | GraphMAE / PTGB pretraining on MCI | Euclidean | external |
| base | BrainGB GCN; raw edges and degree → RF/SVM | — | BrainGB, scikit-learn |

## Related work (20 entries, three tiers)
- **Most promising (code, similar size):** BrainGB, IBGNN, PTGB, HGCN, HyboNet, GAE/VGAE, node2vec, PyG, [[baker-2024-hyperbolic-meg-scd]], [[ramirez-2025-fhnn-aging]].
- **Usable with care:** GraphMAE, PyG-SSL, BrainNetCNN, Brain Network Transformer, BrainGFM, Hypformer, HypLL.
- **Background (no code):** Katsman & Gilbert 2025 (match parameter counts), Han et al. 2025 (classical ML is competitive on connectomes), Wang et al. 2024 (topology-aware augmentation).

## Expected outcome
One table: every method × {Task 1, Task 2} against the baselines. It should answer three questions: which geometry fits best, which embeddings carry clinical signal, and whether learned features beat raw connectivity or degree.

## Conflicts with other sources
- The README specifies a per-subject top 5% and 10/10 edge splits, while [[fhnn-vci-code]] uses a global 95th percentile and 5/10.
- Its theta indexing is correct, but `step1` in [[fhnn-vci-code]] loads **alpha**.
- The 3-class MoCA target differs from the binary `moca_mild_*` labels in [[vci-meg-report-draft]], on which [[final-project]] proposed `moca_mild_1m` as the primary target.
- The README says `band` is a "1×5 struct array"; scipy loads it as 5×1. Both index the same way in MATLAB.

## Related
[[final-project]] · [[final-project-deliverables]] · [[link-prediction]] · [[small-sample-evaluation]] · [[hyperbolic-neural-networks]] · [[graph-neural-networks]]

## Sources
[[project-readme]]
