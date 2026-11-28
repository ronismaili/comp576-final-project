---
title: "Net-Sci project: Benchmarking EEG Connectivity and Detecting PD with FHNNs"
type: source
raw: "raw/net-sci project final.tex (primary; clean LaTeX) · raw/net_sci_project_final.pdf (compiled, with figures)"
authors: Yash S. Vakilna
date: 2025 (cites Sept 2025 work; NeurIPS-2023 template)
tags: [final-project, prior-work, eeg, parkinsons, fhnn, link-prediction, connectivity-benchmark, evaluation]
updated: 2026-11-11
---

# Net-Sci Project: Benchmarking EEG Functional Connectivity and Detecting Parkinson's Disease with FHNNs

**Raw:** `raw/net-sci project final.tex` is the primary text, because the PDF text extraction (`raw/md/net_sci_project_final.md`) loses spaces and mangles equations. `raw/net_sci_project_final.pdf` is the compiled version and the only place the figures appear. This is an earlier course project by the same author and is the **direct predecessor** of the DL [[final-project]]. Its future-work section names VCI / post-stroke cognitive decline and an **end-to-end hyperbolic model with a supervised or multi-task objective**.

## Summary

Same pipeline idea as [[vci-meg-report-draft]], applied to an **open EEG dataset**. Resting hdEEG from Parkinson's disease (PD) patients and controls is source-reconstructed and parcellated (Schaefer-100). Alpha-band connectivity is computed two ways, **PLV and AEC**, and each subject's graph is embedded with a **shared FHNN trained on link prediction**. The project has two aims:
1. **Benchmark** connectivity estimators by how learnable their graphs are: link-prediction accuracy on held-out *subjects*.
2. **Classify** PD vs controls from raw connectivity, from hyperbolic embeddings, and from both concatenated.

It specifies the FHNN much more fully than the VCI report (architecture, node features, optimizer, early stopping), and its evaluation is more careful (LOSO, balanced accuracy, AUC-PR, stratified subject bootstrap). Both are worth reusing.

## Key points

- **Data:** Singh et al., OpenNeuro **ds004584** (U. Iowa, 2017–21). 149 subjects (100 PD, 49 controls). 64-ch actiCAP, 500 Hz, Pz reference, 5 min rest.
  - **Analysed subset: 19 PD with dementia (MoCA < 22) vs 14 controls (n = 33).** These are the clinically extreme groups.
- **Preprocessing / source** (Brainstorm):
  - visual QC and bad-channel removal;
  - ICBM152 template, 3-shell symmetric BEM (OpenMEEG; conductivities 1 : 0.0125 : 1);
  - 15,000 cortical dipoles, **sLORETA** with orientations normal to the cortex;
  - **Schaefer-100 / Yeo-7** parcels, alpha 8–12 Hz (Kaiser FIR), 4-s epochs with 50% overlap.
- **Graphs:** **per-subject proportional threshold** (top 5% of edges), then binarize. This is the fix for VCI's global-threshold density problem.
- **FHNN** (HyboNet configuration, PyTorch + Riemannian ops):
  - Encoder: `LorentzGraphConvolution` 100 → 24 → embedding, with `LorentzAgg`.
  - **One-hot parcel identity as node features.**
  - **2527 trainable parameters.**
  - Decoder and loss: Fermi–Dirac decoder with learnable $r$ and temperature $t$; margin ranking loss.
  - **One model per connectivity estimator, shared across subjects.** Positives and negatives are pooled over subjects, with negatives sampled 1:1 per subject.
  - Optimizer: RiemannianAdam, lr 0.05, weight decay 1e-3, gradient-norm clipping 0.1, ≤ 150 epochs, early stopping on validation loss (patience 50), fixed seed.
  - Split: **stratified subject-level 70/20/10**, so link-prediction test metrics come from unseen subjects.
- **Link-prediction CIs:** Clopper–Pearson for accuracy and precision, Hanley–McNeil for AUC, all on test-edge confusion counts pooled across subjects.
- **Classification:** Random Forest (500 trees), **leave-one-subject-out**.
  - Features: raw = strict lower triangle of $W_s$ (4950); embedding = concatenated node coordinates ($N d_H$); combined = both.
  - Metrics: AUC-ROC, AUC-PR, **balanced accuracy**, with **stratified subject bootstrap** CIs (B = 2000).
- **Results:**
  - **Link prediction:** PLV beats AEC on accuracy, precision and AUC-ROC (with lower loss) throughout training. Numbers appear only in Fig. 5.
  - **Classification (LOSO):**

| Features | PLV AUC-ROC | PLV AUC-PR | PLV BalAcc | AEC AUC-ROC | AEC AUC-PR | AEC BalAcc |
|---|---|---|---|---|---|---|
| Raw | 0.786 [0.60, 0.92] | 0.824 | 0.690 [0.52, 0.84] | 0.658 | 0.724 | 0.611 |
| Embeddings | 0.776 [0.59, 0.93] | 0.864 | 0.752 [0.59, 0.89] | 0.707 | 0.804 | 0.671 |
| Raw + emb | **0.816** [0.66, 0.94] | **0.898** | **0.765** [0.61, 0.90] | 0.711 | 0.846 | 0.709 |

- **Embedding geometry:** in two example subjects, PD nodes sit closer to the Poincaré-disk centre (smaller radii) than control nodes, more clearly for PLV. The direction agrees with Baker et al. (lower radius = higher hierarchy). The authors say this needs subject-level statistics.
- **Stated limits:** n = 33 gives wide CIs, and the radius effect is read qualitatively from 2-D projections.
- **Future work:**
  1. larger and more heterogeneous cohorts, **including VCI and post-stroke decline**;
  2. an **end-to-end hyperbolic model** trained with a supervised or multi-task objective;
  3. sensitivity sweeps over connectivity estimator and sparsification, plus group-level tests on the geometry.

## Issues found while ingesting

- **Overstated claims:**
  - "Embeddings improved performance for both pipelines" is not true for PLV AUC-ROC (0.776 vs raw 0.786).
  - Every CI overlaps every other one, so no feature-set difference is established. A paired comparison (DeLong test, or a paired bootstrap of the AUC difference on the same LOSO predictions) is needed.
- **Chance levels:** AUC-PR chance is the prevalence, 19/33 = 0.58, not 0.5. The AUC-PR values look better than they are against that baseline.
- **Link-prediction CIs treat edges as independent.** Pooling edges across ~3 test subjects and applying Clopper–Pearson or Hanley–McNeil makes the intervals too narrow.
  - The `.tex` contains a **commented-out graph-level bootstrap** (resample test subjects, macro per-subject AUC, B = 10,000) that fixes this. That is the version to use.
  - With a 10% test split of 33 subjects, the test set has only about 3–4 subjects.
- **"More learnable" ≠ "more faithful".** PLV graphs may be easier to predict partly because **source leakage** produces spatially clustered, transitive edges among neighbouring parcels *(background reasoning)*. Link-prediction AUC alone cannot separate genuine architecture from leakage structure. Add ciPLV/orthogonalized AEC and a spatial-null graph.
- **Two equation typos** (the code is presumably correct):
  1. *Curvature sign.* With $K<0$ the hyperboloid should be $\langle x,x\rangle_L = 1/K$ (the HL layer's $\sqrt{\|\cdot\|^2-1/K}$ assumes this), and the distance should be $\tfrac{1}{\sqrt{|K|}}\operatorname{arcosh}(K\langle x,y\rangle_L)$. The text writes $-1/K$ and $-K$.
  2. *Centroid / aggregation denominators.* These should be $\sqrt{|K|}\,\|\cdot\|_L$, but the text puts the square root over the norm too, $\sqrt{|K|\,\|\cdot\|_L}$, which takes the square root twice and leaves the point off the manifold *(background check against Chen et al.)*.
- **Small inconsistencies:**
  - Aim 2 says "e.g., SVM", but the methods use a Random Forest.
  - The sentence ending "used both for link prediction benchmarking" is truncated.
  - The embedding dimension $d_H$ is not stated. The 2527-parameter count suggests a very small output width (about 4 ambient coordinates) *(inference, unconfirmed)*.
- **Selection effect:** comparing dementia-PD with controls (extreme groups) inflates separability compared with the full 100 vs 49 cohort.

## What transfers to the DL final project

See [[final-project#Borrowing from the net-sci project]]. In short: the FHNN code and hyperparameters, per-subject proportional thresholding, the raw / embedding / combined design, LOSO with balanced accuracy, AUC-PR and stratified subject bootstrap, the commented-out graph-level bootstrap for link prediction, and the open PD dataset as a second cohort or as pretraining data.

## Concepts touched

[[hyperbolic-neural-networks]] · [[hyperbolic-geometry]] · [[link-prediction]] · [[graph-neural-networks]] · [[meg-functional-connectivity]] · [[small-sample-evaluation]] · [[transfer-learning]] · [[final-project]]
