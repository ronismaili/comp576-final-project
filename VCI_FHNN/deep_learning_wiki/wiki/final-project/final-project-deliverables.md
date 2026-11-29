---
title: "Final Project Deliverables: Scope, Format and Plan"
type: project
sources: [fp-rubric-timeline-2026, fp-example-projects, project-readme, fhnn-vci-code, baker-2024-hyperbolic-meg-scd, ramirez-2025-fhnn-aging]
tags: [final-project, poster, report, rubric, scope, planning]
updated: 2026-11-25
---

# Final Project Deliverables: Scope, Format and Plan

What the [[final-project]] must produce and how big it needs to be. This page combines the official rubric ([[fp-rubric-timeline-2026]]), seven past projects ([[fp-example-projects]]) and the current plan ([[project-readme]]). In short, the plan already exceeds the scope of past projects. The grade risk lies in **format and rigor**: the Code Availability link, the Roles section, at least 3 figures, documented failures and honest baselines. It does not lie in ambition.

## Deadlines (2026)
Poster availability form **Dec 2** → poster upload **Dec 8, 5 pm** → Gathertown presentation **Dec 9** (5 min + 5 min Q&A) → report **Dec 15, 11:59 pm**. Internal milestones from the proposal ([[final-project-proposal]]): **Aim 1 done Dec 1, Aim 2 done Dec 6**.

## Is the scope enough?

| Past projects | This project |
|---|---|
| Existing architectures on a new dataset | Existing encoders (FHNN, HGCN, GCN-GAE, node2vec) on a **new clinical MEG cohort** (post-stroke VCI) |
| 1 baseline + 2–4 alternatives | 4 embeddings × 2 aims. The team dropped the baselines in review; the permutation null is the reference ([[final-project-proposal]]) |
| 32 to about 3k samples, CPU/Colab | 257 graphs × 5 bands; 90-node graphs train on a CPU |
| Novelty = a small twist | Euclidean vs hyperbolic **at matched size** on post-stroke MEG; MCI augmentation for pretraining |

**Novelty claim to support with references (Background, 30/20 pts):** hyperbolic MEG embeddings exist for SCD ([[baker-2024-hyperbolic-meg-scd]]) and aging ([[ramirez-2025-fhnn-aging]]). No one has applied them to **post-stroke cognitive impairment**, compared them with Euclidean encoders **at matched size** (Katsman & Gilbert 2025), or tested whether they beat **degree and raw-connectivity baselines** (Han et al. 2025).

**Do not add more methods.** The closest past example (P5) won with a small factorial grid and error bars. Spend the remaining time on a clean, shared evaluation.

## Poster plan (36×24 in, 3 columns, about 6 visuals)

| Column | Sections (pts) | Visual |
|---|---|---|
| Left | Abstract (5), Background/Motivation (30), Data | **F1:** stroke → MEG → PLV matrix → brain graph, plus a sketch of flat vs hyperbolic space. Dataset card with counts per site/session and class sizes |
| Centre | Experimentation/Model (30) | **F2:** pipeline diagram (one encoder per member; Task 1 / Task 2). **T1:** what was tried, including failures (threshold choices, band, curvature fixed vs learned, dimension). Candidate: the Run 0 learning curves (`VCI_FHNN/figures/run0_saved_learning_curves.png`), showing the original pipeline's noisy validation and high loss before the fixes |
| Right | Results (20), Conclusion (10), References (5) | **F3:** Task 1 AUC/AP by method (± MCI augmentation). **F4:** Task 2 balanced accuracy with error bars vs the 4 baselines. **F5:** Poincaré disk beside a Euclidean PCA, coloured by subnetwork |

## Report plan (IEEE conference template, 4–6 pp + refs)
Abstract · I. Introduction/Background (**fig**) · II. Related work · III. Data (both cohorts, labels, site effect) · IV. Methods (encoders, matched size, splits, features, classifiers) · V. Experiments, **including failures in depth** (**fig**) · VI. Results (**fig**s, table) · VII. Discussion/Conclusion (expected vs observed, implications, future work) · **Code Availability (GitHub link: mandatory, otherwise 50 pts are lost)** · **Group Member Roles** (one paragraph per member, matching the participant split) · References.

## Rigor checklist (where past projects lost points)
- [ ] Shared splits, seeds and embedding dimension across members, fixed **before** anyone runs anything.
- [ ] Subject-level splits; MCI never in a VCI test fold; CV stratified by site.
- [ ] Balanced accuracy / macro-F1 with variance across folds or repeats; confusion matrix. Never raw accuracy alone ([[small-sample-evaluation]]).
- [ ] Permutation null and chance line shown with every Aim 2 result. (The team decided against majority / raw-PLV / degree baselines; they are optional controls in [[final-project-study-design]].)
- [ ] Class counts reported. Fall back to normal vs impaired if "severe" is too small.
- [ ] Conclusions that follow the numbers. A null "hyperbolic ≈ Euclidean" result is acceptable if analysed.
- [ ] No subject-level data on the poster, in the report or on GitHub. Keep `PLV mats/` out of the repo; share code, not data.
- [ ] Disclose the reuse of the net-sci project and the Pantazis-group code ([[net-sci-pd-eeg-fhnn]], [[fhnn-vci-code]]).

## Fix before running experiments
1. ~~**Band bug:** `step1` loads alpha (`band[2]`), not theta.~~ → **Decision 2026-11-25: alpha is the primary band.** Theta is the first alternative. The final report must say alpha ([[final-project-proposal]]).
2. **Threshold:** replace the pooled 95th percentile with a per-subject top 5%.
3. ~~**Edge splits:** settle 5/10 or 10/10 for val/test.~~ → **5/10**, as in the proposal and the code.
4. **Target:** the proposal sets 3-class 1-month MoCA with a binary fallback. Check the class counts and decide before training.
5. **Margin:** set m < 1 (code default 2.0). The protocol uses 0.5 ([[final-project-study-design]]).

## Related
[[final-project]] · [[final-project-proposal]] · [[final-project-study-design]] · [[project-readme]] · [[fp-rubric-timeline-2026]] · [[fp-example-projects]] · [[small-sample-evaluation]] · [[fhnn-vci-code]]

## Sources
[[fp-rubric-timeline-2026]] · [[fp-example-projects]] · [[project-readme]] · [[fhnn-vci-code]] · [[baker-2024-hyperbolic-meg-scd]] · [[ramirez-2025-fhnn-aging]]
