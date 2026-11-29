---
title: "Baker et al. 2024: Hyperbolic Graph Embedding of MEG Brain Networks in Subjective Cognitive Decline"
type: source
raw: "raw/Baker et al. - 2024 - Hyperbolic Graph Embedding of MEG Brain Networks t.pdf (byte-identical copy in raw/project/) · raw/md/baker-2024-hyperbolic-meg-scd.md · raw/Baker et al. - 2024 - Supplementary.pdf · raw/md/baker-2024-supplementary.md"
authors: Baker, Suárez-Méndez, Smith, Marsh, Funke, Mosher, Maestú, Xu, Pantazis
date: 2024 (IEEE JBHI 28(12):7357–7368; doi 10.1109/JBHI.2024.3416890; CC BY 4.0)
code: https://github.com/ColeSBaker/hyperBrain
sources: [baker-2024-hyperbolic-meg-scd]
tags: [final-project, prior-work, meg, hgcn, hyperbolic, node-radius, scd, plv]
updated: 2026-11-27
---

# Baker et al. 2024: Hyperbolic MEG Embeddings in Subjective Cognitive Decline

The first paper to embed **MEG brain networks in hyperbolic space**, and the origin of the **node-radius** feature that the [[final-project]] uses. The authors adapt an **HGCN** and train it on [[link-prediction]] over alpha-band PLV graphs (AAL-90, the same atlas as VCI). They compare it with a Euclidean GCN and a shallow Poincaré embedding. Then they use the radii to classify subjective cognitive decline (SCD) against healthy controls (HC), and to test subnetwork "hierarchy" between groups. The MarkItDown text strips spaces. Tables and figures were read from rendered pages (2026-11-27). Values read from a bar chart are marked *(figure)*.

## Data
- Madrid cohort, recruited 2014–2015: **146 recruited → 90 analysed**. The authors removed 34 who missed the second MEG and 22 with source-reconstruction problems. Age 65–80, right-handed, Spanish natives. SCD follows the SCD-I criteria.
- The study sits inside a **6-month cognitive-training trial**: trained group 46 (22 HC, 24 SCD), non-trained group 44 (19 HC, 25 SCD). Total 41 HC, 49 SCD. Mean age by cell 69.4–73.2 years.
- MEG and cognitive tests **before and after** the 6 months, so each subject has **two 90×90 matrices**.
- Acquisition: 4 min resting MEG, Elekta Vectorview 306-channel, 1000 Hz, 0.1–330 Hz, tSSS, ICA for EOG/EKG.
- Source model: 1220 sources on a 1 cm MNI grid, single-shell head model from the individual T1, **LCMV beamformer** (1% regularization) → **90 AAL ROIs**. Non-overlapping **4 s epochs**.
- **ROI PLV = mean of all source-pair PLVs** between the two ROIs (eq. 1), not the PLV of one ROI time series. Band: **alpha 8–12 Hz** (AD relevance, highest SNR, link to attention and memory).
- **Global threshold 0.329 on PLV** → about **20% of edges** kept, binary graphs. The authors say this keeps robust edges and avoids a dense graph that loses the scale-free shape.
- Node features: **one-hot identity**.

## Subnetworks (important for VCI)
- 8 functional subnetworks, assigned by the spatial distance between each AAL region and published functional ROIs. Main-text counts: **pDMN 10, aDMN 6, DAN 6, FPN 10, VN 10, VAN 14, SN 10, SMN 2** (sum 68).
- The Supplementary Material (read 2026-11-27) gives the full map and the method. **Regions can be in more than one subnetwork**, so 68 counts memberships, not regions. The subnetworks contain **52 distinct ROIs**. **38 ROIs are "No Network"** (label in Figs. 1 and 4). The supplement lists 6 SN regions (12 ROIs), which conflicts with the main text's 10. Full map, method and problems: [[functional-subnetwork-definitions]]. *(Correction: the earlier version of this page said "68 of 90 ROIs, 22 unassigned".)*
- The VCI pipeline reuses the 8 names, but its AAL → subnetwork map is not documented ([[meg-functional-connectivity]]). If VCI follows Baker, 42% of the regions do not enter the 8 subnetwork means.

## Model
- HGCN ([[hyperbolic-neural-networks]]) on the **Poincaré ball**: 2 layers (hidden 6 → output $D$). Each layer is a feature transform (Möbius matrix–vector product and bias), an aggregation, and a SELU activation through log/exp maps.
- **Fréchet-mean aggregation** over $\{N(i), i\}$ replaces HGCN's tangent-space attention (differentiable Fréchet mean of Lou et al. 2020).
- **Fermi–Dirac decoder** with $r=2$, $t=1$.
- **Weighted loss:** HGCN normally uses cross-entropy on binary edges. Here the target is the **min–max-scaled PLV** as a proxy probability, with an **MSE** loss. This recovers the weight information that the threshold removes.
- Riemannian Adam, 100 epochs, batch size 1, learning rate 0.02, one K80 GPU. Curvature is fixed ($K=-1$) or **learned per layer**.

## Results
### Link prediction (Table II, mean average precision)
5-fold CV **across participants**. The pre- and post-intervention graphs of one subject stay in the same fold.

| Model | D = 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| GCN (Euclidean) | 0.563 | 0.702 | 0.793 | 0.813 | 0.827 |
| Poincaré (shallow) | 0.725 | 0.748 | 0.751 | 0.751 | 0.751 |
| HGCN, fixed $K=-1$ | 0.799 | 0.939 | 0.949 | 0.951 | 0.951 |
| **HGCN, learned $K$** | **0.818** | **0.952** | 0.955 | 0.960 | **0.964** |

- Learned curvatures differ by layer and by $D$: $K_1$ from −1.41 to −2.81, $K_2$ from −0.44 to −0.98.
- The shallow model wins over the GCN at $D \le 3$. The GCN wins at $D \ge 4$. HGCN wins at every $D$.
- The learned-$K$ HGCN flattens after $D=3$. The authors read this as less need for strict hierarchy in more dimensions. They select **$D=3$** for all later analyses.

### SCD classification (Fig. 5)
- Features from the **pre-intervention** scan only. RBF-SVM ($\gamma=0.1$, $C=10$), 5-fold CV, $n=90$.
- Three feature sets: (a) all 4005 PLV values, (b) **8 subnetwork-mean radii**, (c) both (4013 values).

| Features | Macro-F1 | AUC-ROC |
|---|---|---|
| PLV only (4005) | 0.69 | 0.68 |
| Radii only (8) | 0.73 | 0.77 |
| PLV + radii (4013) | 0.78 | 0.77 |

*(figure: values printed on the bars)*

- So the radii beat PLV on both metrics. Adding PLV to the radii raises macro-F1 but not AUC. *(The earlier version of this page said that the radii did not beat PLV on AUC. That was wrong.)*
- No CIs, no fold spread, no permutation test, and no hyperparameter search is reported for the SVM. The 4005-feature arm has no feature reduction. That is a weak comparison with $n=90$.

### Subnetwork radius (Fig. 6)
- Two-way repeated-measures ANCOVA per subnetwork: time (pre/post) × diagnosis (SCD/HC), age as covariate. FDR across the 8 subnetworks.
- Training was not a factor, because age variance differed between the trained and non-trained groups (Levene $F(1,88)=4.53$, $p=.036$). The authors analysed each group separately.
- **Non-trained group (n = 44): no effect survived FDR.**
- **Trained group (n = 46):** SCD had a **smaller radius (higher hierarchy)** in three subnetworks:

| Subnetwork | $F(1,43)$ | p (FDR) | partial $\eta^2$ | SCD radius M (SE) | HC radius M (SE) |
|---|---|---|---|---|---|
| DAN | 9.547 | .016 | .182 | 1.786 (.036) | 1.947 (.038) |
| FPN | 9.555 | .024 | .182 | 1.754 (.020) | 1.844 (.021) |
| VAN | 8.563 | .013 | .166 | 1.752 (.025) | 1.859 (.026) |

- Other p values in Fig. 6: pDMN .615, aDMN .489, VN .818, SN .520, SMN .072. The p values do not follow the order of $F$ with the same degrees of freedom. VAN has the smallest $F$ but the smallest p, and FPN has the largest $F$ but the largest p. A Benjamini–Hochberg adjustment keeps the order of the raw p values, so this order is unexpected *(own check)*. The paper does not explain it.
- pDMN and VN have the smallest radii (about 1.1–1.3) *(figure)*. No DMN effect was found, while the literature on DMN in SCD is mixed.
- No significant time effect, so no measurable effect of the cognitive training.

### Cognitive scores
- Post-intervention radius against scores: DAN radius $r(81)=.223$, $p=.043$ and VAN radius $r(81)=.245$, $p=.026$ with the Rey–Osterrieth Complex Figure B copy. So higher hierarchy goes with a worse copy.
- DAN radius with the Geriatric Depression Scale: $r(87)=-.206$, $p=.053$ (marginal).
- FPN radius with the change in the Functional Activities Questionnaire: $r(83)=-.261$, $p=.016$.
- These correlations have no multiple-comparison correction, and the paper does not say how many scores were tested.

## Internal inconsistencies
- Recording length: "four minutes" in Methods, "five minutes" in the Discussion.
- The Discussion says that the embeddings "markedly enhanced" both macro-F1 and AUC-ROC. On AUC this is true against PLV only, not when PLV is added.
- The subnetwork result holds only in the trained half of the cohort. The ANCOVA uses both time points, but Fig. 6 shows "the final scan".

## What the final project takes from it
- The **radius-per-subnetwork feature** and the 8-network grouping. Both are in [[vci-meg-report-draft]]. The full map is now in [[functional-subnetwork-definitions]]. Before reusing it, check that VCI used the same map, settle the SN count, and decide what to do with the 38 unassigned ROIs and the 8 shared regions.
- A **Euclidean GCN vs HGCN vs shallow** comparison across dimensions: the template for Task 1 of [[project-readme]]. On these data the hyperbolic advantage is largest at $D \le 3$ and small at $D=8$.
- The **PLV-weighted MSE loss**, an option that keeps the edge weights.
- A precedent for **keeping repeated scans of one subject in the same fold**. The VCI data have 1-, 6- and 12-month scans, so the same rule applies ([[small-sample-evaluation]]).
- Caveats to carry forward: a global threshold (see [[final-project]] Problem 4), 5-fold CV with $n=90$ and no CIs, no degree baseline, and group effects in only one sub-group.

## Related
[[hyperbolic-neural-networks]] · [[hyperbolic-geometry]] · [[link-prediction]] · [[meg-functional-connectivity]] · [[functional-subnetwork-definitions]] · [[ramirez-2025-fhnn-aging]] · [[xu-2021-mg2g-meg-ad]] · [[small-sample-evaluation]] · [[final-project]]

## Sources
[[baker-2024-hyperbolic-meg-scd]]
