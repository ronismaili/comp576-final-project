---
title: "Final Project: The Submitted Proposal (4-page, IEEE)"
type: project
sources: [project-readme, fhnn-vci-code, baker-2024-hyperbolic-meg-scd, ramirez-2025-fhnn-aging, fp-rubric-timeline-2026]
tags: [final-project, proposal, link-prediction, classification, hyperbolic, moca]
updated: 2026-11-25
---

# Final Project: The Submitted Proposal

**"Learning Brain-Network Embeddings to Predict Cognitive Impairment After Minor Stroke"**, by Yash S. Vakilna, Ron Ismaili and Daniel Richards. It is a 4-page IEEE conference paper, last edited 2026-11-19. It is the **binding scope** of the [[final-project]] and the base text for the final report. The pipeline: resting-state MEG → 90×90 theta PLV graphs → hyperbolic and Euclidean graph encoders pretrained without labels on link prediction (Aim 1) → frozen embeddings → shallow classifiers for 3-class MoCA (Aim 2). This page records what the proposal commits to, the decisions the team made in review, and where other wiki pages differ from it. The runnable protocol built on it is [[final-project-study-design]].

## File
- `C:/Users/yvakilna/Dropbox/Apps/Overleaf/deep_learning_proposal/vci_meg_proposal_4page_final.tex` + `references.bib` (35 entries, 19 cited). Compiles with pdfLaTeX + BibTeX (natbib, `IEEEtranN.bst`).
- Earlier versions are in `older/`: the long NeurIPS-style `vci_meg_proposal.tex`, `neurips_2023.sty` and `vci_meg_proposal_4page_revised.tex`. Review notes and the team's responses: `deliverables/proposal-review-4page-final.md`.

## Framing
- **Problem:** cognitive impairment after **MRI-negative minor stroke** (a clinical stroke, but no lesion visible on MRI). With no lesion to map, function has to be studied through connectivity, which MEG measures directly ([[meg-functional-connectivity]]).
- **Question:** "whether the arrangement of this coordination reflects cognition". This deliberately softer wording replaced the claim that overall connectivity strength does not track cognition (review 2.4).
- **Why hyperbolic:** brain networks are hub-and-periphery, tree-like. Trees grow exponentially and so does hyperbolic space, so it embeds hierarchies with low distortion ([[hyperbolic-geometry]]). Prior MEG work: [[baker-2024-hyperbolic-meg-scd]] (SCD) and [[ramirez-2025-fhnn-aging]] (aging, 587 adults).
- **Claimed gap:** no learned graph embedding has been applied to MEG after stroke.
- **Expected impact:** an objective marker from a 5-minute resting recording, for patients whose deficits are invisible on MRI. A test of whether hyperbolic beats size-matched Euclidean embeddings on clinical brain networks (Katsman & Gilbert 2025). A reusable self-supervised pipeline for label-scarce conditions.

## Aims

| | Aim 1: link prediction | Aim 2: cognitive-impairment classification |
|---|---|---|
| Question | Which embedding space best represents the MEG networks? | Do the learned embeddings separate cognitively normal from impaired subjects? |
| Design | Hyperbolic and Euclidean encoders of matched size, identical graphs and splits. Recover held-out edges in graphs from **unseen subjects** | Frozen encoders → features → random forest and RBF-SVM |
| Expectation | Hyperbolic encoders perform best (no dimension claim; review 2.5) | None stated |

## Methods as written
- **Data:** 257 resting-state recordings (eyes closed, 5 min) from MRI-negative minor-stroke subjects and MCI subjects. Three sites: UTHealth, JHU, UT Southwestern. Up to 4 visits over 24 months. MoCA for "about 50–70" subjects. Coded IDs only.
- **Graphs:** AAL-90 nodes, PLV in 5 bands, **theta** for the main analysis. Diagonal zeroed, **per-subject top 5% of edges**, binary $A^{(s)}$. One-hot node features. Construction follows Baker 2024.
- **Learning setup:** many graphs and few labels, so self-supervised pretraining. Unlabelled recordings are used only for pretraining.
- **Encoders:**
  - FHNN: Lorentz model, two Lorentz graph-convolution layers 90 → 24 → d ([[hyperbolic-neural-networks]]).
  - HGCN: tangent-space message passing, fixed or learned curvature.
  - GCN autoencoder: same depth, width and output dimension, run in the same code base with `manifold=Euclidean`.
  - node2vec: PyTorch Geometric.
- **Radius:** the geodesic distance from the hyperboloid origin. Hubs sit near the centre. For Euclidean encoders, the vector norm (review 2.10).
- **Pretraining loss:** Fermi–Dirac decoder $p_{ij}=[e^{(d_{ij}^2-r)/t}+1]^{-1}$ on squared distances. Each true edge is paired with one sampled non-edge. Margin loss $\frac1N\sum\max(0,m-p_{\text{edge}}+p_{\text{non-edge}})$ with **$m<1$** (the code default of 2.0 must change; review 1.4). node2vec keeps its random-walk objective. RiemannianAdam, published hyperparameters, gradient clipping, early stopping ([[link-prediction]]).
- **Aim 1 experiment:** one encoder per method, trained on graphs from the training subjects. **5% validation / 10% test edges** per graph (review 2.11), each paired with as many non-edges. Splits by subject. ROC-AUC and AP, with CIs from a **bootstrap over whole graphs**.
- **Aim 2 experiment:** 1-month MoCA in 3 classes: normal ≥ 26, mild 19–25, severe ≤ 18. **Fallback to normal vs impaired if "severe" is too small, decided from class counts before any model is trained.** Features: 90 radii (or norms) and concatenated coordinates. Random forest and RBF-SVM with class weights. Repeated stratified k-fold CV by subject. Balanced accuracy and macro-F1.
- **Implementation table:** the 9 methods with paper and repository (fhnn_vci_public, HyboNet, HGCN, Hramir/age_prediction, hyperBrain, tkipf/gae, node2vec, PyG, scikit-learn). See [[fhnn-vci-code]].

## Timeline (proposal Fig. 2)
Proposal final **Nov 19** → Aim 1 done **Dec 1** → Aim 2 done **Dec 6** → poster and talk **Dec 8–9** → final report **Dec 15**. Graphs, splits, seeds, embedding dimension and the classification pipeline are fixed **before any experiment runs**. Course deadlines: [[final-project-deliverables]].

## Risks and mitigations (as written)

| Risk | Mitigation |
|---|---|
| Small sample, overfitting | Pretrain on unlabelled recordings. Evaluate graph data augmentation. Report variance across CV repeats and **permutation p-values** |
| MoCA class imbalance | Class-weighted classifiers, balanced metrics, binary fallback |
| Multi-site equipment | **Stratify CV by site, report per-site results**, per-subject thresholding |
| Unstable hyperbolic training | Published hyperparameters, clipping, early stopping, check consistency across seeds |

## Team decisions recorded in review (2026-11-18/19)
- **No baselines** (2.6): "we are not using baseline, remove it from everywhere." Majority, raw-PLV and degree baselines are out of scope. Permutation p-values remain in Risks.
- **No dimension claim** (2.5): the "at low dimension" hypothesis was removed, so no dimension sweep is promised.
- **5/10 edge split** (2.11), matching the code.
- **"Aim 1/2" everywhere**, not "Task 1/2" (2.8).
- **"Subjects", not "patients"** (2.2). Not all subjects had a stroke, and not all are impaired (2.3).
- Fig. 1 keeps "One-hot encoded" under the PLV box (2.9). "Ours" was removed from Table I (4.1).
- Comment 2.7 (whether the GCN autoencoder and node2vec really build on the listed repos) has no response. The table still says "the public repository our implementation builds on".

## Open points in the text
- **Three members, four encoders.** The abstract and timeline say "each team member trains one encoder". Fig. 1 and the methods list four (FHNN, HGCN, GCN-GAE, node2vec). Yash works on **FHNN only** (2026-11-25), so HGCN needs an owner or should be dropped from the text.
- **RBF-SVM on raw Lorentz coordinates** is not geometry-aware. The suggested replacement is a geodesic Laplacian-kernel SVM ([[hyperbolic-embedding-classifiers]]).
- **Labelled count.** "About 50–70" with MoCA. Earlier wiki pages give 53 labelled ([[final-project]]). A format-only file count gives 79 VCI subjects with 73 visit-1 recordings, and 106 MCI subjects.
- **Sites.** The Dataset section names UTSW as a VCI-study site, but in `VCI_FHNN/data/PLV mats/` UTSW appears only in the MCI cohort.
- **Leakage between aims.** One encoder trained on the "training subjects" also embeds Aim 2 subjects it saw during pretraining. [[final-project-study-design]] resolves this with one cross-fitted 5-fold split.
- **Risks vs Experiments.** Risks promises permutation p-values, site-stratified CV and per-site reporting. The Aim 2 paragraph does not mention them.
- **Augmentation** is mentioned only in Risks ("are evaluating graph data-augmentation strategies").
- **Band.** The text says theta. The team chose **alpha** as the primary band on 2026-11-25, because the original pipeline used it. Theta is the first alternative. Change the band sentence in the final report. The global threshold in the code must still be replaced with the per-subject top 5% ([[fhnn-vci-code]]).

## Related
[[final-project]] · [[final-project-study-design]] · [[final-project-deliverables]] · [[final-project-literature-search]] · [[project-readme]] · [[fhnn-vci-code]] · [[hyperbolic-neural-networks]] · [[link-prediction]] · [[small-sample-evaluation]]

## Sources
[[project-readme]] · [[fhnn-vci-code]] · [[baker-2024-hyperbolic-meg-scd]] · [[ramirez-2025-fhnn-aging]] · [[fp-rubric-timeline-2026]]
