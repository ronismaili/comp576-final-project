---
title: "Yu et al. 2015: Small-World Brain Network and Dynamic Functional Distribution in Subcortical Vascular Cognitive Impairment"
type: source
raw: "raw/Yu et al. - 2015 - Small-World Brain Network and Dynamic Functional Distribution in Patients with Subcortical Vascular.pdf · raw/md/yu-2015-small-world-svci-meg.md"
authors: Yu, Zhou, Wang, Hu, Zhu, Xu, Zhang, Sun (Anhui Medical University)
date: 2015 (PLoS ONE 10(7):e0131893; doi 10.1371/journal.pone.0131893; CC BY)
sources: [yu-2015-svci-fmri-small-world]
tags: [final-project, prior-work, vci, svci, fmri, graph-theory, small-world, aal]
updated: 2026-11-27
---

# Yu et al. 2015: Small-World Networks in Subcortical Vascular Cognitive Impairment

A classical graph-theory study of **vascular cognitive impairment**, the clinical topic of the [[final-project]]. It uses **resting-state fMRI, not MEG**. (The Markdown file name says "meg". That name is wrong, but it is kept so that links do not break.) It builds 90-region AAL correlation graphs over a range of densities. It finds that both groups are small-world, but that patients with subcortical VCI (SVCI) have lower clustering and efficiency and a longer path length, mainly in frontal–temporal regions. Some subcortical nodes show higher values. It is the hand-crafted-feature view that [[brain-network-graph-metrics]] describes, applied to a VCI population. The PDF text converted cleanly.

## Data
- Recruited 27 SVCI and 22 controls (right-handed, matched for age, sex and education). Excluded 3 SVCI who could not have MRI, and 2 controls + 1 SVCI for head motion (> 3 mm or 3°). **Final: 23 SVCI, 20 controls.**
- SVCI criteria: a cognitive complaint, plus a subcortical vascular sign (focal neurological sign, white-matter hyperintensities (WMH) or lacunar infarcts on MRI). Controls: MMSE ≥ 27.
- Neuropsychology within one week of the scan: MMSE, **MoCA**, CAMCOG-C and its subscales, word recall, Stroop, global deterioration scale, ADL, CDR (2–2.5 h).
- Group means (Table 1): MoCA **18.87 ± 5.11 (SVCI) vs 24.65 ± 1.84 (controls)**. MMSE 23.35 vs 28.10. Age 69.7 vs 68.8. Education 8.2 vs 9.6 years ($p=.060$). Lacunes 74% vs 40%. WMH (Fazekas > 1) 100% vs 50%.

## Methods
- 3 T GE scanner, SPM8 + DPARSF. First 10 volumes dropped, 230 remain. Slice timing, realignment, MNI normalization (3 mm), 6 mm smoothing, band-pass 0.01–0.08 Hz.
- **90 AAL regions** (the same atlas as VCI). Pearson correlation of regional mean time series → 90×90 graph per subject.
- **Proportional thresholds**: sparsity 0.05–0.40 in steps of 0.01, binary graphs. Metrics (GAT toolbox): clustering coefficient $C_p$, characteristic path length $L_p$, global and local efficiency, normalized $\gamma$ and $\lambda$ against matched random graphs.
- Group tests: two-sample t-tests at each sparsity, and on the **area under the metric-vs-sparsity curve**. FDR correction. Regional results reported at one "typical" threshold, 0.18.
- Gray-matter volume by VBM. Pearson correlations of metrics with CAMCOG-C.

## Results
- **Small-world in both groups** for sparsity 0.15–0.40 ($\gamma > 1$, $\lambda \approx 1$). No group difference in $\gamma$ or $\lambda$, "due to the large variance". No small-world shape below sparsity 0.15.
- Over the whole range, SVCI has a **longer path length** and a **lower clustering coefficient** (FDR $p<.05$). Global efficiency is lower for sparsity 0.05–0.36. Local efficiency is lower only for 0.20–0.40.
- **Regional changes** (Table 2): lower values mainly in the median cingulate / paracingulate gyri (DCG), SMA, middle and superior temporal gyri, temporal pole, precuneus, postcentral gyrus, paracentral lobule and inferior occipital gyrus. **Higher global efficiency and shorter path length** in the left putamen and pallidum. Higher local efficiency in the left olfactory cortex.
- No group difference in mean gray-matter volume ($t=-1.44$, $p=.159$). The authors conclude that the functional changes may come **before atrophy**.
- In SVCI, whole-network clustering in DCG and global efficiency in the temporal pole correlate positively with the CAMCOG-C total. Global efficiency in the right superior temporal gyrus correlates with the praxis subscore. The paper gives no r values in the text.
- The authors read the subcortical increases as a possible **compensation**.

## Limitations
- Stated: small sample, no split into mild SVCI vs subcortical vascular dementia, physiological noise in fMRI, first exploratory study.
- Not stated *(own reading)*:
  - Many t-tests (90 regions × 4 metrics × 36 thresholds). The paper does not say over which tests the FDR runs.
  - Some regional p values are near .05 although FDR-corrected. The Table 1 row "Perception" (6.83 ± 1.34 vs 7.09 ± 1.33, $p=.012$) does not match its means and SDs. A t-test on these values gives $p \approx .5$ *(own check)*.
  - Group comparison only. No prediction for individual subjects, no CV.
  - Fewer years of education in SVCI ($p=.060$) was not a covariate.

## What the final project takes from it
- **Disease context:** a published graph-level signature of VCI on the **same AAL-90 atlas**: less segregation and integration in frontal–temporal cortex, possible compensation in basal ganglia. It gives a prior for which VCI regions to inspect. But the modality (fMRI vs MEG), the population (chronic small-vessel disease vs one month after minor stroke) and the edge measure (correlation vs PLV) all differ.
- **MoCA scale:** the controls' mean MoCA is **24.65**, below the usual cut of 26 that the project uses ([[final-project-proposal]]). Chinese norms, education and age may explain this. It shows that the cut-off depends on the population.
- **Threshold sweep:** they report metrics over a density range and as the area under the curve, not at one threshold. This answers the single-threshold problem of the VCI pipeline (see [[final-project]] Problem 4) in a simple way.
- **Hand-crafted baseline:** clustering, path length and efficiency are among the 8 measures that radius beat in [[ramirez-2025-fhnn-aging]].

## Related
[[brain-network-graph-metrics]] · [[meg-functional-connectivity]] · [[small-sample-evaluation]] · [[vci-meg-report-draft]] · [[final-project]]

## Sources
[[yu-2015-svci-fmri-small-world]]
