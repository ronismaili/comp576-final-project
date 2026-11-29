---
title: Brain Network Graph Metrics (BCT descriptors)
type: concept
sources: [vci-meg-report-draft, vci-aazhang-talk-slides, vci-aazhang-talk-outline, yu-2015-svci-fmri-small-world, ramirez-2025-fhnn-aging]
tags: [final-project, graph-theory, network-science, statistics, hand-crafted-features]
updated: 2026-11-27
---

# Brain Network Graph Metrics

**Classical network science** summarizes each connectivity matrix with hand-designed descriptors from the Brain Connectivity Toolbox (BCT) and then tests them one at a time for group differences. In the [[final-project]] this is "Approach 1" and serves as the **hand-crafted-feature baseline** for anything learned. It is the graph analogue of SIFT/HOG versus learned convnet features in [[lec05-intro-to-convnets]] *(analogy is background)*.

## The eight descriptors

| Descriptor | What it measures |
|---|---|
| Node strength | Total weight of a region's connections: how strongly it couples overall |
| Std of connection weights | Whether a region couples **selectively** or uniformly |
| Intra-regional connectivity | Within-region synchrony (the matrix diagonal) |
| Characteristic path length | Typical number of weighted steps to the rest of the network (inverse integration) |
| Clustering coefficient | Whether a region's neighbours connect to each other (segregation) |
| Global efficiency | Mean inverse path length: capacity for parallel transfer |
| Eigenvector centrality | Importance weighted by the importance of neighbours |
| Modularity | A **whole-graph scalar**: strength of the community partition |

- Weighted, **unthresholded** matrices.
- Regional values are averaged into **six anatomical networks** (frontal, parietal, temporal, occipital, limbic, subcortical).
- Statistics: two-sided Mann–Whitney U, shown as −log₁₀ p (p = 0.05 ↔ 1.30), and Cohen's d.
- 8 metrics × 6 networks = **48 tests per panel**.

## Findings on the VCI cohort (theta, trajectory contrasts)
- **Dissociation:** strength, clustering and path length are flat. **Std of weights, intra-regional connectivity and eigenvector centrality** carry all nine nominally significant cells.
- **Relocation:** temporal/parietal at 1→6 months, limbic at 6→12 months (intra limbic d = 2.04).
- Several large effects are not significant (e.g. std limbic d = 1.61 at 6→12 m) while smaller ones are (d = 0.63). With 3–4 subjects in the minority group, magnitude and rank significance do not track each other.

## Published VCI and learned-feature comparisons
- **VCI in fMRI** ([[yu-2015-svci-fmri-small-world]]): 23 SVCI vs 20 controls, AAL-90 correlation graphs at sparsity 0.05–0.40. Both groups are small-world. SVCI has a longer path length, lower clustering and lower global efficiency, mainly in frontal–temporal regions and the cingulate. The left putamen and pallidum show higher efficiency, which the authors read as compensation. The paper reports metrics over a density sweep and as the area under the metric curve, which avoids one arbitrary threshold.
- **Radius vs graph measures** ([[ramirez-2025-fhnn-aging]]): on 587 Cam-CAN subjects, FHNN radii predict age with a lower MAE than each of 8 measures (path length, efficiency, clustering, degree, Katz, closeness, betweenness, average neighbour degree). Degree is the strongest measure, and its gap to the radius is the smallest (0.46–0.92 MAE). This supports a **degree baseline** for the project.

## Caveats
- **Univariate:** one descriptor × one network at a time. A group difference is not an individual prediction. This is the stated motivation for the learned approach.
- **Modularity** is constant across networks by construction, so it is uninformative network by network. The fix is a node-level measure such as the participation coefficient.
- The **Clustering and Efficiency** columns are identical because of a known export bug.
- The reported p ≈ 8.3×10⁻⁶ is below what a subject-level test with n = 3 vs 19 can produce, and multiple-comparison correction has not been applied. See [[small-sample-evaluation]] and [[vci-meg-report-draft]].
- Approach 1 uses weighted dense graphs and Approach 2 uses binarized top-5% graphs, so they are **not analysing the same network**.

## Formulas *(background)*
- Strength $s_i=\sum_j w_{ij}$.
- Eigenvector centrality: the leading eigenvector of $W$, $W x=\lambda_{\max} x$.
- Global efficiency $E=\frac{1}{N(N-1)}\sum_{i\ne j} 1/d_{ij}$, with $d_{ij}$ the shortest weighted path under lengths $1/w_{ij}$.

## Related
[[meg-functional-connectivity]] · [[hyperbolic-neural-networks]] · [[graph-neural-networks]] · [[small-sample-evaluation]] · [[final-project]]

## Sources
[[vci-meg-report-draft]] · [[vci-aazhang-talk-slides]] · [[vci-aazhang-talk-outline]] · [[yu-2015-svci-fmri-small-world]] · [[ramirez-2025-fhnn-aging]]
