---
title: "VCI talk slides: Aazhang group meeting"
type: source
raw: "raw/VCI Aazhang lab.pptx"
lecturer: Yash Shashank Vakilna (with Nastaran Lotfi, John C. Mosher; McGovern Medical School, UTHealth Houston)
date: 2026 (file dated Aug 24)
tags: [final-project, meg, connectivity, graph-theory, talk]
updated: 2026-11-11
---

# Network and Geometric Signatures of Vascular Cognitive Impairment after Minor Stroke (slides)

**Venue:** Aazhang Group Meeting · **Raw:** `raw/VCI Aazhang lab.pptx` → `raw/md/VCI Aazhang lab.md` (31 slides, with speaker notes)

## Summary

A 60-minute group-meeting talk built from [[vci-meg-report-draft]] and planned in [[vci-aazhang-talk-outline]]. It covers motivation, cohort, the preprocessing pipeline, PLV graph construction, the classical graph analysis, and its results. **The geometric-ML section (Section 6 in the outline) is missing from this deck.** The outline slide skips it, the section numbers jump from 5 to 7, and Aim 2 appears only on "Next steps" ("create a classifier that predicts the prognosis"). The deck is the most detailed description of **preprocessing** among the three project sources.

## Key points

- **Why MEG:** direct neuronal currents, ms resolution, fields pass the skull largely undistorted (unlike EEG volume conduction), oscillatory phase coupling rather than a hemodynamic proxy, and rest needs no task compliance. See [[meg-functional-connectivity]].
- **Cohort:** 53 of 90, **5-min eyes-closed rest** one month post-infarct. Group-size table as in the report.
- **Preprocessing:** Ricardo Bruña's `meeg_analysis` (UCM Madrid, GPL-3.0, FieldTrip-based; tested on FieldTrip-20200130 and MATLAB R2019b), described as an established lab standard.
  - **Stage 0:** visual bad-channel marking (60 s windows, 30 s overlap, 2–45 Hz) *before* tSSS, because one bad channel propagates into every reconstructed channel. MaxFilter runs outside MATLAB, on KIT after SQD → FIF.
  - **Stage 1:** component analysis per sensor type (mag / grad / EEG). Components are labelled clean, EOG, EKG or noisy, with cleaned epochs at 1000 Hz. A speaker note says the repo stores `compinfo.SOBI`, i.e. second-order blind identification rather than Infomax/FastICA. **Unconfirmed; it contradicts "ICA" in the report.**
  - **Stage 2:** MRI segmentation → three-layer BEM (OpenMEEG) → leadfield → **LCMV beamformer**. Site harmonization happens here: each system gets its own forward model onto a shared grid (called "CTB grid" here and "1 cm MNI grid" in the report).
- **PLV:** 0 (uniform phase difference) to 1 (constant offset), amplitude-invariant. A note says to raise source leakage before the audience does.
- **Six anatomical networks** (slide 19). Membership is abbreviated relative to the report's Table 2, e.g. parietal omits supramarginal/angular. The report table is authoritative.
- **Eight descriptors** with one-line intuitions (slide 21). The key contrast: strength asks *how much* a region couples, std asks *whether it couples selectively*, and only std separates groups. See [[brain-network-graph-metrics]].
- Slide 22 says "Brain **Control** Toolbox". This is a typo for Brain Connectivity Toolbox.
- **Results:** descriptor dissociation, Figures 1–2 (nine marked cells), and relocation from temporal/parietal to limbic. A note warns that the Clustering and Efficiency columns are numerically identical, a **known export bug**.
- **Limits slide:** 4 of 34 and 3 of 22; unstable effect sizes; 48 uncorrected comparisons per panel.

## Concepts touched

[[meg-functional-connectivity]] · [[brain-network-graph-metrics]] · [[small-sample-evaluation]] · [[final-project]]
