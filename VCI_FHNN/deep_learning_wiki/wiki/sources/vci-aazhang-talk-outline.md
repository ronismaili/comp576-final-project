---
title: "VCI talk outline and Q&A prep (Aazhang group)"
type: source
raw: "raw/Aazhang PPT outline.md"
date: 2026 (file dated Aug 24)
tags: [final-project, talk, critique, hyperbolic, evaluation]
updated: 2026-11-11
---

# Aazhang PPT outline

**Raw:** `raw/Aazhang PPT outline.md` (already Markdown; no conversion needed)

## Summary

The planning document for [[vci-aazhang-talk-slides]]: a time budget, section-by-section content, and the questions the audience is expected to ask. It covers more ground than the deck because it includes the full **geometric ML section** (12 min, "the centerpiece"). Its **four hard questions** are the most useful critique of the method so far, and they map directly onto risks for the [[final-project]].

## Key points

- **Audience model:** ECE/neuroengineering. Expect questions on hyperbolic geometry, methodology, baselines and class imbalance. Plan about 45 minutes of material for a 60-minute slot.
- **Section 6, geometric ML (not in the deck):**
  - Why hyperbolic: tree-like graphs embed with low distortion, and volume grows exponentially with radius. Show the Poincaré disk. See [[hyperbolic-geometry]].
  - Radius as hierarchical position: hubs sit near the origin. "The interpretive claim the whole approach rests on."
  - **FHNN, Ramirez et al. 2025 (IEEE JBHI)**: the consortium's own methods paper (Mosher, Funke and Marsh are co-authors). Lorentz model, Lorentzian linear transform, in-manifold nonlinearity, adjacency aggregation, Fermi–Dirac decoder, margin loss. See [[hyperbolic-neural-networks]].
  - Link-prediction training is **separate** from MoCA classification, so there is no label leak. See [[link-prediction]].
  - A **global 95th-percentile threshold** over pooled data means edge density varies across subjects.
  - 8 subnetwork radii instead of 4005 edges. LR / SVM-RBF / RF, 5-fold stratified CV, bootstrap CIs.
- **Results framing:** lead with the negative-plus-positive descriptor dissociation, and **show majority-class baselines (0.88, 0.86) next to the trajectory accuracies.**
- **Future directions:** full cohort; the four other bands; ciPLV leakage control; multiple-comparison and permutation testing; participation coefficient instead of whole-graph modularity; a **degree control**.
- **Four hard questions:**
  1. *Is hyperbolic radius just degree in disguise?* On a 5%-density binarized graph the two may be nearly monotone. Planned control: rerun the same CV with subnetwork-averaged degree.
  2. *Best accuracies equal the baseline.* Compute balanced accuracy or macro-F1.
  3. *Why a global threshold rather than per-subject?* Density varies by subject as a result.
  4. *The two approaches run on different graphs:* BCT on unthresholded weighted matrices, FHNN on a binarized 5% graph.
- **Presentation note:** Clustering and Efficiency are identical across all 12 cells, a known export bug.

## Concepts touched

[[hyperbolic-geometry]] · [[hyperbolic-neural-networks]] · [[link-prediction]] · [[small-sample-evaluation]] · [[brain-network-graph-metrics]] · [[meg-functional-connectivity]] · [[final-project]]
