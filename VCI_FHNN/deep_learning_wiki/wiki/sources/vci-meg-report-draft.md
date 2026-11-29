---
title: "VCI MEG Report (first draft): Network Topology to Hyperbolic Geometry"
type: source
raw: "raw/VCI_MEG_Hyperbolic_Report first draft.docx"
authors: Yash S. Vakilna, with Nastaran Lotfi and John C. Mosher (UTHealth Houston), per the companion deck
date: 2026 (draft; file dated Aug 10)
tags: [final-project, meg, connectivity, graph-theory, hyperbolic, classification, small-data]
updated: 2026-11-11
---

# VCI MEG Report (first draft)

**Full title:** *Mapping Cognitive Decline After Minor Stroke: From Network Topology to Hyperbolic Geometry. A MEG Functional Connectivity Analysis of the Vascular Cognitive Impairment Cohort.* · **Raw:** `raw/VCI_MEG_Hyperbolic_Report first draft.docx` → `raw/md/VCI_MEG_Hyperbolic_Report first draft.md` (figures are embedded images; only captions survive in the Markdown).

## Summary

An interim research report on the dataset chosen for the course [[final-project]]. Resting-state MEG recorded **one month after a minor ischemic stroke** (53 of 90 recruited patients, two sites) is turned into **theta-band PLV connectivity matrices** over 90 AAL regions. Two analyses run on the same matrices. **Approach 1** computes eight weighted graph descriptors, averages them in six anatomical networks, and tests group differences between MoCA outcome groups. **Approach 2** embeds each thresholded graph in **hyperbolic space with a fully hyperbolic neural network (FHNN)** trained on link prediction, takes each node's **hyperbolic radius**, averages radii in eight functional subnetworks, and trains three shallow classifiers on the resulting 8-dim vectors. The report presents everything as interim and descriptive.

## Key points

- **Clinical question:** up to a third of minor-stroke patients develop persistent vascular cognitive impairment (VCI). Does network organization at one month predict who deteriorates over two years? Prior work in this cohort (Marsh et al. 2020, PNAS) found that small lesions cause acute decline regardless of location, which points to a **network** effect.
- **Data:** see [[meg-functional-connectivity]]. Elekta Neuromag (UTHealth) + KIT (JHU, SQD → FIF). tSSS, artefact rejection, ICA, 4-s epochs, LCMV beamformer on a 1 cm MNI grid, 90 AAL v1 ROIs. PLV in five bands; **theta (4–8 Hz)** analysed. One symmetric 90×90 matrix per band per subject, with the **diagonal holding intra-regional connectivity**.
- **Labels:** MoCA at 1, 6, 12, 24 months. Two families with **opposite polarity**:
  - cross-sectional `moca_mild_*`: 1 = MoCA < 26 (impaired);
  - trajectory `moca_6m_1m`, `moca_12m_6m`, `moca_24m_12m`: 1 = stable/improved, 0 = regressed.
- **Group sizes (Table 1):** mild_1m 34/19; mild_6m 30/8; mild_12m 20/11; mild_24m 7/7; trajectory 1→6 m **4 regressed vs 30**; 6→12 m **3 vs 19**; 12→24 m 1 vs 8. Severe-impairment labels are nearly empty (0–2 positives).
- **Approach 1 ([[brain-network-graph-metrics]]):** Brain Connectivity Toolbox, weighted, unthresholded. Two-sided Mann–Whitney U shown as −log₁₀ p; Cohen's d (label 1 − label 0).
  - **Dissociation:** node strength, clustering and path length are flat. **Std of connection weights, intra-regional connectivity and eigenvector centrality** account for all 9 marked cells (6 at 1→6 m, 3 at 6→12 m).
  - **Relocation:** temporal/parietal at 1→6 m (std temporal d = 1.25, p ≈ 2.0×10⁻³) → limbic at 6→12 m (intra limbic d = 2.04, p ≈ 8.3×10⁻⁶).
  - Appendix: right cuneus (46), right superior occipital (50) and left middle temporal pole (87) recur across regional charts.
- **Approach 2 ([[hyperbolic-neural-networks]]):** keep PLV edges above the **95th percentile** (computed on pooled data), embed with an FHNN (Lorentz linear layer, in-manifold nonlinearity, adjacency aggregation), train on [[link-prediction]] with a Fermi–Dirac decoder and margin loss. Radius = distance from the origin, read as hierarchical position (hubs near the origin). Radii are averaged in 8 functional subnetworks (pDMN, aDMN, DAN, VAN, FPN, VN, SN, SMN): **4005 edges → 8 features**.
- **Classifiers:** logistic regression, RBF-SVM (γ = 0.1, C = 10), random forest (100 trees). 5-fold stratified CV with pooled out-of-fold predictions; support-weighted metrics; 2000-sample bootstrap CIs.
- **Reported accuracies:** mild_1m LR 0.64; mild_6m RF 0.82; mild_12m 0.39–0.58; mild_24m LR 0.79 (AUC 0.90, n = 14); trajectory 1→6 m RF/LR 0.88 (AUC 0.62/0.50); 6→12 m LR **0.91** (AUC 0.74).
- **Stated limits:** tiny minority groups, p uncorrected for 48 comparisons per panel, modularity is a whole-graph scalar. **Next steps:** full cohort, other four bands, ciPLV, multiple-comparison correction and permutation tests.

## Issues found while ingesting

These are reviewer-style notes, not claims from the report.

- **The headline p-value is not achievable as described.** With 3 vs 19 subjects, the smallest possible two-sided exact Mann–Whitney p is $2/\binom{22}{3} \approx 1.3\times10^{-3}$ (−log₁₀ ≈ 2.89); the normal approximation floors at ≈ 7.4×10⁻³. The reported intra-limbic p ≈ 8.3×10⁻⁶ (−log₁₀ 5.08) therefore cannot come from a subject-level test on these groups. Likely causes: regions pooled as samples (pseudo-replication), a parametric test, or different n. Std-parietal at 6→12 m (−log₁₀ 2.88) sits exactly at the exact-test floor, i.e. perfect separation of 3 subjects. Checked with `scipy.stats.mannwhitneyu`.
- **Bonferroni over 48 tests** gives a threshold of p < 1.04×10⁻³. At 6→12 m that floor (1.3×10⁻³) is above the threshold, so *no* subject-level cell could survive correction there.
- **Accuracies sit at the majority-class baseline.** See the table in [[small-sample-evaluation]]: 1→6 m 0.88 = baseline 30/34; 6→12 m 0.91 = 20/22 vs baseline 19/22 (one extra subject); mild_1m 0.64 = baseline 34/53; mild_12m is *below* baseline. Support-weighted F1 hides this. Only mild_24m (7/7, n = 14) beats chance clearly, on the smallest sample.
- **PLV equation typo:** the draft writes $e^{2\pi j(\phi_i - \phi_i)}$ without modulus. It should be $\left|\frac1T\sum_t e^{\,\mathrm{i}(\phi_i(t)-\phi_j(t))}\right|$ *(background)*.
- **Internal inconsistencies:** the abstract lists "strength, clustering, path length" as flat while §3.2 says "strength, clustering, global efficiency". The abstract gives an accuracy range of 0.58–0.91 while the conclusion says 0.64–0.91, though 12-month results go down to 0.39. The conclusion's "instead" sentence lacks its antecedent.
- **Two different parcellations:** Approach 1 uses 6 anatomical networks and Approach 2 uses 8 functional subnetworks, but the AAL → functional-network mapping is not given.
- **Under-specified FHNN details:** one model per subject vs one shared model, node input features, embedding dimension for the features (2-D is stated only for the figure), and training hyperparameters.

## Concepts touched

[[meg-functional-connectivity]] · [[brain-network-graph-metrics]] · [[hyperbolic-geometry]] · [[hyperbolic-neural-networks]] · [[graph-neural-networks]] · [[link-prediction]] · [[small-sample-evaluation]] · [[final-project]]
