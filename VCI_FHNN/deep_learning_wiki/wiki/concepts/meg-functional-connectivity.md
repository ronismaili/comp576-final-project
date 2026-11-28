---
title: MEG/EEG Functional Connectivity (PLV and AEC pipelines)
type: concept
sources: [vci-meg-report-draft, vci-aazhang-talk-slides, vci-aazhang-talk-outline, net-sci-pd-eeg-fhnn, baker-2024-hyperbolic-meg-scd, ramirez-2025-fhnn-aging, xu-2021-mg2g-meg-ad]
tags: [final-project, meg, neuroscience, connectivity, preprocessing]
updated: 2026-11-27
---

# MEG Functional Connectivity

How the [[final-project]] dataset is made: raw magnetoencephalography (MEG) → cleaned sensor data → source time series in 90 brain regions → a **90×90 phase-locking-value (PLV) matrix** per frequency band per subject. Each matrix is a weighted, undirected graph. That graph is the input to both [[brain-network-graph-metrics]] and the [[hyperbolic-neural-networks|FHNN embedding]]. For a deep-learning model, it is a small, dense, symmetric "image" with no translation structure but a fixed node identity. See [[graph-neural-networks]].

## Why MEG
- Measures neuronal currents directly at millisecond resolution. Magnetic fields pass skull and scalp with little distortion, unlike EEG's volume conduction.
- Captures **oscillatory phase coupling**, whereas fMRI measures a slow hemodynamic proxy.
- Resting state, eyes closed (5 min) needs no task compliance from patients.

## Pipeline (Bruña's `meeg_analysis`, UCM Madrid)
1. **Bad channels first:** marked visually before tSSS, because a bad channel propagates into every reconstructed channel.
2. **tSSS + movement compensation** (MaxFilter). KIT data is converted SQD → FIF so a single pipeline handles both sites.
3. **Artefacts:** automatic detection with expert visual check, then component analysis per sensor type to remove EOG/EKG/noise components. The report says ICA; a slide note says the repo stores SOBI. **Unresolved.**
4. **4-s artefact-free epochs.**
5. **Source reconstruction:** three-layer BEM (OpenMEEG) and **LCMV beamformer** on a 1 cm grid in MNI space. Cross-site harmonization happens here, through a separate forward model per system.
6. **Parcellation:** AAL v1 atlas, **90 cortical + subcortical ROIs** (odd index = left hemisphere).

## Phase-locking value
For regions $i,j$ with instantaneous phases $\phi_i(t),\phi_j(t)$ (typically from the Hilbert transform of band-passed signals) *(background)*:
$$\mathrm{PLV}_{ij} = \left|\frac{1}{T}\sum_{t=1}^{T} e^{\,\mathrm{i}\,(\phi_i(t)-\phi_j(t))}\right| \in [0,1]$$
- 0 means a uniformly distributed phase difference and 1 means a constant phase offset. PLV is **amplitude-invariant**.
- The report's printed formula has a typo. See [[vci-meg-report-draft]].
- **Bands:** delta 2–4, theta 4–8, alpha 8–12, beta 12–30, gamma 30–55 Hz. **Theta** is the only band analysed so far.
- The **diagonal** of each matrix holds intra-regional connectivity, which turned out to be informative.
- Unique off-diagonal entries: $90\cdot 89/2 = 4005$.

## Source leakage and ciPLV
- Beamformer reconstructions are spatially blurred, so neighbouring ROIs share signal. This produces spurious **zero-lag** coupling, and PLV is sensitive to it *(background)*.
- **ciPLV** (corrected imaginary PLV, Bruña et al. 2018) discards the zero-lag component and is the planned control *(background for the definition)*:
  $$\mathrm{ciPLV}_{ij} = \frac{\left|\operatorname{Im}\,\overline{e^{\mathrm{i}\Delta\phi}}\right|}{\sqrt{1-\left(\operatorname{Re}\,\overline{e^{\mathrm{i}\Delta\phi}}\right)^2}}$$

## EEG variant and AEC ([[net-sci-pd-eeg-fhnn]])

| | VCI (MEG) | PD (hdEEG, net-sci) |
|---|---|---|
| Sensors | Elekta 306 / KIT, two sites | 64-ch actiCAP, 500 Hz, Pz ref |
| Head model | Individual MRI, 3-layer BEM (OpenMEEG) | ICBM152 template, 3-shell BEM (OpenMEEG) |
| Inverse | LCMV beamformer, 1 cm volume grid | sLORETA, 15k cortical dipoles, normal orientation |
| Atlas | AAL v1, 90 ROIs (cortical + subcortical) | Schaefer-100 / Yeo-7 (cortical only) |
| Band | Theta 4–8 Hz | Alpha 8–12 Hz (Kaiser FIR) |
| Estimators | PLV (ciPLV planned) | PLV and **AEC** |
| Epochs | 4 s | 4 s, 50% overlap |
| Threshold for FHNN | Global 95th percentile (pooled) | **Per-subject proportional**, top 5% |
| Software | `meeg_analysis` (FieldTrip) | Brainstorm |

- **AEC (amplitude envelope correlation):** the Pearson correlation of band-limited Hilbert envelopes $|\mathcal H x_i(t)|$. It captures slow co-modulation of power rather than phase. The leakage-robust variant orthogonalizes signals before taking envelopes *(background)*.
- Result: under a fixed FHNN, PLV graphs were more predictable (higher link-prediction AUC) and more discriminative for PD than AEC graphs.
- The **Yeo-7 labels** in Schaefer-100 give the functional-network grouping for free. VCI's AAL → 8-subnetwork mapping is unspecified. Re-parcellating VCI into Schaefer-100 would align the two datasets *(proposal)*.
- The 8 subnetwork names come from [[baker-2024-hyperbolic-meg-scd]]. Baker's subnetworks can share regions. They contain **52 distinct AAL ROIs** (68 memberships in the main text), and **38 ROIs are "No Network"**. Full map from Baker's Supplementary Material: [[functional-subnetwork-definitions]].

## Pipelines in the prior MEG papers

| | [[xu-2021-mg2g-meg-ad]] | [[baker-2024-hyperbolic-meg-scd]] | [[ramirez-2025-fhnn-aging]] |
|---|---|---|---|
| Cohort | Madrid, 53 NC + 76 MCI | Madrid, 41 HC + 49 SCD, 2 scans each | Cam-CAN, 587 healthy, 18–89 y |
| Inverse | dSPM, cortical | LCMV, 1 cm volume grid | MNE, cortical surface |
| Atlas | Desikan–Killiany 68 | AAL 90 | HCP-MMP1 360 |
| Epochs | 2 s | 4 s | 2 s |
| Band | Alpha 8–12 Hz | Alpha 8–12 Hz | Alpha 8–12/13 Hz |
| Edge measure | Normalized mutual information | PLV, mean over source pairs | PLV of sign-flipped ROI series |
| Graph | Weighted, no threshold | Global PLV > 0.329 (about 20%) | Global PLV > 0.360 (top 5%) |

All three use alpha. The VCI project uses theta. Ramirez names theta as future work.

## Notes for a deep-learning model
- 5 bands × 90 × 90 can be stacked as **channels**, like RGB in a convnet. See [[convolutional-layer]].
- Node order is fixed by the atlas, so a model may use **node identity** (one-hot or learned node embeddings). Plain CNNs treat the matrix as an image and assume a meaningless spatial adjacency between rows.
- Each subject has many 4-s epochs. Epoch-level resampling could yield several PLV matrices per subject for **augmentation**, but splits must stay **by subject** *(background idea)*. See [[small-sample-evaluation]].

## Related
[[brain-network-graph-metrics]] · [[graph-neural-networks]] · [[hyperbolic-neural-networks]] · [[final-project]] · [[regularization]]

## Sources
[[vci-meg-report-draft]] · [[vci-aazhang-talk-slides]] · [[vci-aazhang-talk-outline]] · [[net-sci-pd-eeg-fhnn]] · [[baker-2024-hyperbolic-meg-scd]] · [[ramirez-2025-fhnn-aging]] · [[xu-2021-mg2g-meg-ad]]
