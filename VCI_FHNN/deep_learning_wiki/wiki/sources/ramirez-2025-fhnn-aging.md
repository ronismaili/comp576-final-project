---
title: "Ramirez et al. 2025: Fully Hyperbolic Neural Networks for MEG Aging Trajectories"
type: source
raw: "raw/Ramirez et al. - 2025 - Fully Hyperbolic Neural Networks A Novel Approach.pdf (byte-identical copy in raw/project/) · raw/md/ramirez-2025-fhnn-aging.md"
authors: Ramirez, Tabarelli, Brancaccio, Belardinelli, Marsh, Funke, Mosher, Maestú, Xu, Pantazis
date: 2025 (IEEE JBHI 29(6):4463–4472; doi 10.1109/JBHI.2025.3540937; CC BY 4.0)
code: https://github.com/Hramir/age_prediction
sources: [ramirez-2025-fhnn-aging]
tags: [final-project, prior-work, meg, fhnn, hybonet, lorentz, node-radius, aging, cam-can]
updated: 2026-11-27
---

# Ramirez et al. 2025: FHNN for MEG Aging Trajectories

The methods paper that `fhnn_vci_public` ([[fhnn-vci-code]]) follows. It moves from Baker's HGCN ([[baker-2024-hyperbolic-meg-scd]]) to a **fully hyperbolic neural network** (FHNN, the HyboNet of Chen et al. 2022) on the **Lorentz model**. It embeds alpha-band MEG graphs of 587 healthy adults (Cam-CAN), tracks the **node radius** over 7 age decades, and shows that radii predict age better than 8 standard graph measures. The MarkItDown text strips spaces. Tables and figures were read from rendered pages (2026-11-27).

## Data
- **Cam-CAN**: about 700 imaging participants → 591 with resting MEG, empty-room MEG and T1 → **587** after 4 MRI segmentation failures. Age 18–89, 295 F. All MMSE > 24, no serious neurological or psychiatric condition.
- Age decades (Table I): 18–30: 67 · 30–40: 87 · 40–50: 101 · 50–60: 85 · 60–70: 100 · 70–80: 92 · 80–90: 55.
- 3 min eyes-closed resting MEG, Vectorview 306-channel, 1000 Hz. **Gradiometers only.** SSS with head-movement correction, muscle-artifact rejection (100–140 Hz z-score > 5 for ≥ 200 ms), Infomax ICA for EOG/ECG.
- Source model: CAT12 central surface, about 20,000 vertices (3.1 mm), fixed normal orientation, single-shell forward model, **MNE inverse** with empty-room noise covariance (10% regularization). This differs from Baker (LCMV on a volume grid).
- **2 s epochs**, sources averaged into the **360 HCP-MMP1 parcels** with sign flipping. PLV over $K$ epochs (eq. 1). Band: alpha, written as **8–13 Hz** in Methods and **8–12 Hz** in the Discussion.
- **Threshold 0.360 on PLV**, which the Methods text says keeps the **top 5%** of edges. The Fig. 1 caption also says 5%. The authors say the trends held over "a range of thresholds", but they show no numbers. *(The earlier version of this page treated 0.360 and 5% as a possible conflict. The text links them directly.)*
- 22 subnetworks (HCP-MMP1 grouping of Glasser et al.).

## Model and training
- HyboNet encoder, two Lorentz layers: **360 → 24 → 3**. Node features are one-hot (360). Each layer is:
  - a **Lorentz linear layer** (eq. 6) with dropout, bias and a scaled sigmoid that keeps the output on the manifold. The non-linearity is inside this layer, so no separate activation is used.
  - an **aggregation** by the closed-form Lorentz centroid of the squared Lorentz distance (Law et al. 2019), $h = Ay/\big(\sqrt{|K|}\,\|Ay\|_\mathcal{L}\big)$ (eq. 7). The paper calls it faster than a Fréchet mean and better than the Einstein midpoint.
- The adjacency is row-normalized. Weights use Xavier initialization.
- **Fermi–Dirac decoder** ($r=2$, $t=1$) and a **margin loss** with margin 2 (eq. 9). See [[hyperbolic-neural-networks]].
- Riemannian Adam, up to 300 epochs, early stopping patience 150, batch size 64, weight decay 0.001, curvature $C=1$.
- Grid search: lr {0.01, 0.025, 0.05, 0.1} × dropout {0, .25, .5, .75} × clip {0.01, 0.1, 1, 10}. **Best: lr 0.025, dropout 0.25, clip 0.1.** Curvature, $r$, $t$ and margin come from Chen et al. 2022, not from the search.
- The paper gives two splits. Link prediction: the **587 matrices** go to **70% train, 20% validation, 10% test**, and a set of edges plus an equal number of non-edges is masked. Age regression: "the same **70/30%** train–test split as in the FHNN training". The two statements do not agree. *(The earlier version of this page gave only 70/30.)*
- Runs on a CPU. 360×360 graphs are small.

## Results
### Link prediction
- Test loss 1.738, **accuracy 0.826, precision 0.837, AUC-ROC 0.895**.
- The grid-search paragraph says that the best AP and ROC-AUC were "approximately 70%". The paper does not reconcile the two values. No Euclidean or shallow baseline is reported for link prediction.

### Radius across age (Figs. 4–5)
- Mean radius per subnetwork per decade. The radius **increases with age** in most subnetworks, so hierarchy decreases.
- Slope = linear fit over the 7 decade means. Box plots from 1000 bootstrap samples. p values from **1000 age-label permutations**, FDR-corrected.
- **18 of 22 slopes are significant.** Largest medians: primary visual 0.074, early visual 0.057, somatosensory–motor 0.045, ventral stream visual 0.040, MT+ 0.033 (all $p=.002$). Not significant: superior parietal 0.009 ($p=.123$), auditory association 0.004, posterior opercular 0.002, early auditory 0.001 ($p=.827$).
- Subnetworks with a **small radius at baseline** tend to have **larger slopes**. The paper reads this as faster loss of hierarchy in regions that start high.
- The lowest radii are in posterior cingulate, primary visual, dorsal and ventral stream visual (about 1.0–1.5 over the decades). The highest are posterior opercular, early auditory and auditory association (about 2.1) *(figure)*.
- Prefrontal subnetworks (DP, ACMP) also have significant positive slopes.

### Age regression (Table II, MAE in "%")
Features: the hyperbolic radius of the 360 regions, or one of 8 graph measures, or a graph measure plus radius. Regressors: AdaBoost, Ridge, Random Forest.

| Features | AdaBoost | Ridge | RF |
|---|---|---|---|
| Best single graph measure (degree centrality) | 13.85 | 13.62 | 13.92 |
| Worst single graph measure | 15.29 (Katz) | 15.88 (Katz) | 15.36 (path length) |
| **Hyperbolic radius alone** | **13.01** | **13.16** | **13.00** |
| Degree centrality + radius (best combination) | 12.73 | 13.12 | 12.78 |

- The other measures are shortest path length, efficiency, clustering, Katz, closeness, betweenness and average neighbour degree. Radius alone beats every single measure with every regressor.
- Adding radius to any measure lowers the MAE by 0.50–2.18.
- Against the best graph measure (degree), radius gains only **0.46–0.92**, and degree + radius beats radius alone by 0.04–0.28. **No CIs or repeated splits** are given, so these small gaps may not be reliable.
- The unit "%" is not explained. The paper also does not say whether the graph measures are per node (360 values) or global.

## What the final project takes from it
- The exact FHNN design and hyperparameter grid for Task 1. The README command in [[fhnn-vci-code]] uses lr 0.05, while this paper's best was 0.025.
- Radius vs graph measures is the model for the **degree baseline** in [[project-readme]]. Here degree is the strongest graph measure, and its gap to the radius is the smallest. That was on 587 subjects. With 53–71 VCI subjects the gap may disappear.
- The **permutation-based slope test** (shuffle labels, refit, FDR) is a usable template for group tests on radii.
- The Discussion names **theta (4–8 Hz)** as a band for future work, which is the VCI band.
- Caveats: no Euclidean model at matched size (see Katsman & Gilbert 2025 in [[project-readme]]), the 0.895 vs "≈70%" conflict, the 70/20/10 vs 70/30 conflict, and cross-sectional age decades (no within-subject change).

## Related
[[hyperbolic-neural-networks]] · [[hyperbolic-geometry]] · [[link-prediction]] · [[brain-network-graph-metrics]] · [[baker-2024-hyperbolic-meg-scd]] · [[xu-2021-mg2g-meg-ad]] · [[final-project]]

## Sources
[[ramirez-2025-fhnn-aging]]
