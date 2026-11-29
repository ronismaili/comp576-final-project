---
title: "Final Project: Deep Learning on VCI MEG Brain Networks"
type: project
sources: [vci-meg-report-draft, vci-aazhang-talk-slides, vci-aazhang-talk-outline, net-sci-pd-eeg-fhnn, project-readme, fhnn-vci-code, baker-2024-hyperbolic-meg-scd, ramirez-2025-fhnn-aging, fp-rubric-timeline-2026, fp-example-projects]
tags: [final-project, meg, gnn, hyperbolic, small-data]
updated: 2026-11-27
---

# Final Project: Deep Learning on VCI MEG Brain Networks

The ELEC/COMP 576 final project uses the **Vascular Cognitive Impairment (VCI) minor-stroke MEG cohort**. The existing research pipeline ([[vci-meg-report-draft]]) has two stages: an unsupervised hyperbolic GNN embedding, then hand-averaged radii fed to shallow classifiers. Its best accuracies roughly equal the majority-class baseline. The deep-learning opportunity is to test whether **learned graph representations**, trained with the course's tools (self-supervision, regularization, transfer, careful evaluation), beat **hand-crafted features** on a very small, imbalanced dataset. The project should also test whether hyperbolic geometry actually matters. The author's earlier network-science project ([[net-sci-pd-eeg-fhnn]]) built the same FHNN pipeline on an open Parkinson's EEG dataset with a stronger evaluation protocol, and its future work proposes exactly this next step: VCI, plus an end-to-end supervised hyperbolic model. This page is the hub; it links the dataset to course concepts.

**Working plan and deliverables:** the binding scope is the submitted 4-page proposal, [[final-project-proposal]]: Aim 1 = link prediction with matched hyperbolic vs Euclidean encoders (FHNN, HGCN, GCN-GAE, node2vec) on unseen subjects; Aim 2 = RF/SVM on frozen embeddings for 3-class 1-month MoCA (binary fallback); **no baselines and no dimension claim** (team decision in review). The earlier plan it grew from is [[project-readme]]. The code is [[fhnn-vci-code]]. Rubric, deadlines (poster Dec 8–9, report Dec 15), scope and format are on [[final-project-deliverables]]. Ideas with verified public code (Nov 2026 search) are on [[final-project-literature-search]]. The runnable protocol (hypotheses, shared folds, baselines, statistics, schedule) is [[final-project-study-design]]; the FHNN code plan is [[final-project-implementation-plan]], and the code documentation is in `wiki/implementation/` ([[impl-overview]]). Code runs in the conda env **`vci-fhnn`** (`fhnn_vci_public/environment_576.yml`; details in [[fhnn-vci-code]] § Environment).

## Code and data locations

| What | Windows path | WSL path |
|---|---|---|
| **Code base** (`fhnn_vci_public`, see [[fhnn-vci-code]]) | `H:\My Drive\Courses\deep_learning\comp576-final-project\VCI_FHNN\fhnn_vci_public` | `/mnt/h/My Drive/Courses/deep_learning/comp576-final-project/VCI_FHNN/fhnn_vci_public` |
| **Data** (PLV matrices, all cohorts) | `H:\My Drive\Courses\deep_learning\comp576-final-project\VCI_FHNN\data\PLV mats` | `/mnt/h/My Drive/Courses/deep_learning/comp576-final-project/VCI_FHNN/data/PLV mats` |
| **Analysis workspace** `VCI_FHNN` (FHNN-arm scripts, config, results; see [[final-project-implementation-plan]]) | `H:\My Drive\Courses\deep_learning\comp576-final-project\VCI_FHNN` | `/mnt/h/My Drive/Courses/deep_learning/comp576-final-project/VCI_FHNN` |

Both paths contain spaces, so quote them. Since 2026-11-27 the code, the data, `fhnn_vci_public` and this wiki all live in `VCI_FHNN/` inside the team repository `comp576-final-project`; `VCI_FHNN/run_all.py` runs the whole pipeline.

**Data folder layout** (format-only listing, 2026-11-25; 257 `.mat` files + 1 CSV):
```
PLV mats/
├── VCI/                         minor-stroke cohort (Aim 1 + Aim 2)
│   ├── JHU/ses-01 … ses-04/     KIT MEG; VCxxx_EyesClosedses-0N_MEG_wScaling_r5p_AAL.mat
│   │                            (ses-01 also has older VCxxx_1EyesClosed01_… names)
│   ├── UTH/ses-01 … ses-03/     Elekta MEG; vcixxx_EyesClosed{run-01|ses-0N|ses-mNN}_MEGMAG_wScaling_r5p_AAL.mat
│   │                            (ses-m01/m06/m12 = month labels for the same visits)
│   └── JHU VCI REDCap deID.csv  clinical labels; do NOT read into the wiki
└── MCI/                         augmentation cohort (Aim 1 pretraining/testing only)
    ├── UTH/                     mcixxxx_eyesclosedrun-0N_MEGMAG_wScaling_r5p_AAL.mat
    └── UTSW/                    same pattern (some files use "EyesClosed")
```
- Every file is one eyes-closed resting recording: a MATLAB struct `band` (5 × 1: Delta, Theta, Alpha, Beta, Gamma), each with a 90 × 90 AAL `plv_rms` and ROI `label`s. **Theta = MATLAB `band(2)` = Python `band[1]`.**
- File names are inconsistent across sites and sessions (`EyesClosed` vs `eyesclosed`, `run-` vs `ses-` vs `ses-mNN`, `MEG` vs `MEGMAG`). A loader should parse subject ID and visit from the folder plus a regex, not from one fixed pattern.
- The code does **not** read this folder. `step1` reads `fhnn_vci_public/data_matlab/phaseconnectivity_rois/` (29 JHU visit-1 files only), relative to the current working directory. To use the full data, point `file_dir` in `step1_ import_plv_matrices.py` at `PLV mats/` (recursive glob) and fix the band index; see [[fhnn-vci-code]].
- Keep `PLV mats/` out of any public repo ([[final-project-deliverables]]).

## Dataset card

| Item | Value |
|---|---|
| Subjects | 90 recruited; earlier analysis used 53. **MEG data now: 79 VCI subjects; 71 have a visit-1 recording and a 1-month MoCA** (JHU 38, UTH 33; checked 2026-11-25 via `make_labels.py`) |
| Recording | 5-min resting state, eyes closed, **1 month post-infarct** (session 01) |
| Input per subject | 5 bands × symmetric **90×90 PLV** (AAL v1). 4005 unique edges + 90 diagonal |
| Analysed so far | Alpha (8–12 Hz; the original pipeline loaded `band[2]`). **Primary band = alpha** (decision 2026-11-25); theta is the first alternative |
| Labels | MoCA at 1/6/12/24 m. Cross-sectional `moca_mild_*` (1 = impaired) and trajectory `moca_*_*` (**1 = stable/improved**, opposite polarity) |
| Hardest labels | Trajectory 1→6 m: 4 vs 30; 6→12 m: 3 vs 19; 12→24 m: 1 vs 8 |
| Most balanced | mild_1m 34/19 (n = 53, earlier subset). **Current 1-month classes (n = 71): normal 42, mild 25, severe 4 → binary 42 vs 29** |
| PLV files (`VCI_FHNN/data/PLV mats/`) | VCI: UTH + JHU; `ses-01`…`ses-04` = 1/6/12/24 m (73/41/28/9 files). MCI augmentation set: UTH 60 + UTSW 46. Adjacency = `band(k).plv_rms` (theta k = 2); diagonal is meaningless and has NaNs |

Details: [[meg-functional-connectivity]].

## What exists already
- **Approach 1:** BCT descriptors → univariate tests. Std of weights, intra-regional connectivity and eigenvector centrality carry the signal. See [[brain-network-graph-metrics]].
- **Approach 2:** global 95th-percentile threshold → FHNN trained on [[link-prediction]] → per-node hyperbolic radius → mean over 8 functional subnetworks → LR / SVM / RF. See [[hyperbolic-neural-networks]] and [[hyperbolic-geometry]]. The subnetwork readout was re-run on the corrected pipeline on 2026-11-27 (held-out encoders, permutation tests): at chance, except alpha 6-month M4 on the 52 subnetwork ROIs, which is weak evidence ([[results-aim2-subnetworks]]).
- **Known problems** (from ingest and the outline's Q&A prep):
  1. Accuracies are at the majority baseline. See the table in [[small-sample-evaluation]].
  2. Radius may just be degree. Untested.
  3. Approach 1 and 2 use different graphs (weighted dense vs binarized 5%).
  4. The global threshold makes density vary per subject.
  5. The headline p ≈ 8.3×10⁻⁶ is impossible for a 3-vs-19 subject-level Mann–Whitney test, and nothing is corrected for 48 tests.
  6. The embedding is never trained on the outcome.
  7. FHNN details are unspecified (shared vs per-subject model, node features, dimension).
  8. ICA vs SOBI is unresolved, and the PLV formula has a typo.
  9. **Band bug (found 2026-11-16):** `step1_ import_plv_matrices.py` reads `band[2]`, which is **alpha**, not theta. The "theta" FHNN results may be alpha. See [[fhnn-vci-code]]. **Resolved 2026-11-25:** the team keeps alpha as the primary band and tests theta next.
  10. **Link-prediction metrics are not held-out (found 2026-11-25):** the code hides 15% of each graph's edges from the encoder input but scores all edges. The logged val/test ROC (≈ 0.95) and early stopping therefore include edges the encoder saw. Fix: [[final-project-implementation-plan]] (`aim1_eval.py`).

## Borrowing from the net-sci project
What to reuse from [[net-sci-pd-eeg-fhnn]] and where it fixes a known VCI problem:

| Borrow | Fixes / adds |
|---|---|
| FHNN code and config (HyboNet: 2 × `LorentzGraphConvolution`, 100→24→d, `LorentzAgg`, one-hot node IDs, shared encoder, RiemannianAdam lr 0.05, wd 1e-3, clip 0.1, early stopping) | Problem 7 (unspecified FHNN details), and a tested starting point. Change the input width from 100 (Schaefer) to 90 (AAL). |
| **Per-subject proportional threshold** (top 5%) | Problem 4 (global threshold makes density vary per subject) |
| **Subject-level split** for link prediction; test on unseen subjects | Makes the encoder inductive, so it can embed new patients |
| Three feature sets: **raw edges / embeddings / raw + embeddings** | A built-in raw-connectivity baseline (Problem 1). The combination tests complementarity, as in Baker et al. |
| Concatenated node coordinates ($N d_H$) as features | An alternative to VCI's 8 averaged radii, which may discard signal |
| **LOSO + balanced accuracy + AUC-PR + stratified subject bootstrap** | Problem 1 (accuracy at baseline, support-weighted F1) |
| Commented-out **graph-level bootstrap** for link-prediction CIs | Edges are not independent; use this rather than the published Clopper–Pearson/Hanley–McNeil |
| Connectivity benchmark via link prediction (PLV vs AEC) | Add AEC and ciPLV to VCI; doubles as the leakage control the outline promised |
| The open PD dataset (ds004584, 149 subjects) | Extra pretraining graphs, or a second test cohort *(proposal)* |

**Do not carry over:**
- the equation typos (curvature sign, centroid denominator);
- claims of improvement based on overlapping CIs (add paired DeLong or paired bootstrap tests);
- qualitative radius claims from two example disks.

**Course-policy note:** reusing work from another course's project usually has to be disclosed, and sometimes approved by the instructor. State clearly what is new for 576 (below).

## What is new for the DL course
**Scope note (2026-11-25):** the submitted proposal ([[final-project-proposal]]) keeps the **frozen encoder + shallow classifier** design. Its novelty is the matched hyperbolic-vs-Euclidean comparison on post-stroke MEG, with self-supervised pretraining on all 257 recordings. The items below are ideas beyond that scope (future work or report discussion).

The net-sci project and the VCI report both stop at a **frozen, self-supervised encoder plus a shallow classifier**. The deep-learning contribution is what they list as future work:
1. **End-to-end / multi-task training:** $\mathcal L = \mathcal L_{\text{margin}} + \alpha\,\mathcal L_{\text{CE}}$ with a hyperbolic (or attention) readout over nodes. Compare against the frozen-encoder probe under the same LOSO protocol ([[transfer-learning]], [[regularization]]).
2. **Pretrain broadly, fine-tune narrowly:** link-prediction pretraining on VCI (all 90 subjects × 5 bands) plus, optionally, PD hdEEG, then fine-tuning on the 53 labelled subjects. Cross-dataset pooling needs a shared parcellation; re-parcellating VCI to Schaefer-100 is one route, but MEG vs EEG and different bands make this exploratory.
3. **Ablations both projects lack:** a Euclidean GCN/GAE at matched size, degree/strength features, and curvature fixed vs learned.
4. **Interpretability:** gradient attributions per ROI ([[visualizing-convnets]]) and subject-level radius statistics instead of example disks.

## How the course maps onto the project

| Course idea | Use in this project |
|---|---|
| [[convolutional-layer]] → [[graph-neural-networks]] | Weight sharing over a graph instead of a grid; the 5 bands as input channels |
| [[autoencoders]], [[word-embeddings]] | Self-supervised edge reconstruction / negative sampling = [[link-prediction]] |
| [[transfer-learning]] | Pretrain the encoder on all 90 subjects × 5 bands (labels not needed), then linear-probe or fine-tune on 53 |
| [[regularization]], [[training-practice]] | Weight decay, dropout, early stopping, tiny heads, overfit-a-few sanity check, shuffled-label check |
| [[attention-and-transformers]] | Attention readout over nodes; attention weights as interpretable ROI importance |
| [[visualizing-convnets]] | Saliency / gradient attribution over ROIs and edges, compared with the BCT findings (limbic, temporal, parietal) |
| [[implicit-regularization]] | Why a big net *might* still generalize, and why n = 53 is outside that regime |
| [[siamese-networks-and-face-recognition]] | Margin/triplet losses and distance-based embeddings |

## Candidate project directions *(proposals, not from the sources; see also "What is new for the DL course")*
1. **Ablation of the existing pipeline (core, low risk).** At matched dimension and the same CV, compare: (a) degree / strength features; (b) Euclidean GCN-GAE radius or norm; (c) HGCN; (d) FHNN radius; (e) LR on the vectorized upper triangle. This answers "is it degree?" and "does curvature matter?" directly.
2. **Self-supervised pretraining + probe.** Pretrain a shared (hyperbolic or Euclidean) graph encoder with link prediction / masked-edge reconstruction on all subjects × bands. Freeze it and use a learned attention readout plus a logistic head. Test whether pooling bands and unlabeled subjects helps.
3. **End-to-end graph classifier with heavy regularization.** Fine-tune 2. on the label, with a link-prediction auxiliary loss to limit overfitting. Compare against 1. under nested CV and a permutation test.
4. **Interpretability.** Attribution maps over ROIs, checked against the BCT findings and the recurring regions (46, 50, 87).

**Suggested primary target:** `moca_mild_1m` (n = 53, 34/19). It is the only label with enough minority cases for a stable estimate. Treat the trajectory labels as exploratory and report balanced accuracy, AUC and permutation p.

## Status (2026-11-25)
- **Primary band = alpha** (team decision). It is the band the original pipeline used. Theta is the first alternative. The final report must say alpha, because the proposal text says theta.
- **Step 0 is built** for alpha and theta in `VCI_FHNN/` (257 recordings, 185 subjects, 200 edges each, 5 subject-level folds). Alpha and theta graphs share a median of 90% of their edges.
- **Run 0 is done.** It is the original code with no changes, run first as a reference. The exact reproduction matches the June 2025 split, with test ROC 0.940 vs 0.951. The original split depends on file order: a new step1 on Google Drive changes the test recordings, and test ROC becomes 0.973. These metrics are not held-out results.
- **Learning curves** for Run 0: `VCI_FHNN/figures/run0_{saved,rerun}_learning_curves.png`. The validation metric is noisy, and the loss stays near 1.65 because the margin is 2.0.
- **Code fixes done** (in new code; `fhnn_vci_public` unchanged): `aim1_train_fold.py`, `run_sweep.py`, `plot_curves.py`, `aim1_reference_auc.py`. Fold-1 dry run: held-out validation ROC-AUC 0.972, about 1.7 s per epoch.
- **Reference AUCs:** the group template (edge frequency in the training subjects) scores 0.992, above FHNN's 0.972. FHNN does not yet beat the group-average connectome; the report must say so.
- **Labels done:** `labels.csv` made from the REDCap export (MoCA at 1/6/12/24 m). REDCap 98 → with MEG 79 → Aim 2 **71** (6 lack a visit-1 recording, 2 lack a 1-month score; 19 REDCap subjects have no MEG file). Aim 2 n = 71; target binary normal (42) vs impaired (29). Step 0 rerun with class-stratified folds.
- **Next:** the Aim 1 sweep (`run_sweep.py run`, about 1–2.5 h), freeze, then Stage A (alpha). Details: [[final-project-implementation-plan]].

## Deliverables
- `deliverables/VCI Aazhang lab v2.pptx`: the Aazhang group-meeting deck, restyled (49 slides). It keeps all the cohort and label data (full Table 1, group sizes, majority baselines), restores the missing geometric-ML section, and adds a Section 9 proposal built from this page: pipeline fixes, borrowing from [[net-sci-pd-eeg-fhnn]], an end-to-end hyperbolic model, ablations, an evaluation protocol and a roadmap.
- **Project proposal, final 4-page version** (2026-11-19): `vci_meg_proposal_4page_final.tex` (IEEE conference format, 3 authors, 19 citations from a 35-entry `references.bib`). Summary, review decisions and open points: [[final-project-proposal]]. It also serves as the base text for the final report.
- **Earlier long proposal** (2026-11-16, now in `older/`): `vci_meg_proposal.tex` + `references.bib` live in the **Overleaf project** `C:/Users/yvakilna/Dropbox/Apps/Overleaf/deep_learning_proposal/` (Dropbox-synced; shortcut `deliverables/deep_learning_proposal (Overleaf).lnk`). Edit there directly. It is: course project proposal in the net-sci layout (NeurIPS 2023 style, with a fallback). Background/Motivation is the main section, framed with the stability-vs-plasticity / network-geometry argument from the user's HHMI research-overview work. 33 references; journal entries were checked against PubMed. See [[final-project-deliverables]].
  - **WSL access (verified 2026-11-18):** `/mnt/c/Users/yvakilna/Dropbox/Apps/Overleaf/deep_learning_proposal/`. The `.lnk` is a Windows shortcut; WSL tools should use this directory directly. Convert Windows paths with `wslpath -u 'C:\Users\yvakilna\Dropbox\Apps\Overleaf\deep_learning_proposal'`.
  - Files (checked 2026-11-25): top level has `vci_meg_proposal_4page_final.tex`, `references.bib` and `IEEEtran.cls`; `older/` has `vci_meg_proposal.tex`, `vci_meg_proposal_4page_revised.tex` and `neurips_2023.sty`. Work from the Dropbox-synced originals rather than creating a separate local copy.
- `raw/project/README.md`: a plain-language project summary. It covers PLV adjacency matrices, Euclidean vs hyperbolic embeddings, the two per-participant tasks (link prediction, then RF/SVM on embeddings) and the 3-class MoCA target (normal ≥ 26, mild 19–25, severe ≤ 18).

## Open questions to settle
- ~~Course rubric, deadline and expected scope~~ → resolved: [[fp-rubric-timeline-2026]], [[final-project-deliverables]].
- ~~Primary target~~ → set by the proposal: 3-class 1-month MoCA, falling back to normal vs impaired if "severe" is too small, decided from class counts before training ([[final-project-proposal]]). The counts still need checking.
- Three members, four encoders: who owns which (suggestion in [[final-project-study-design]]).
- Which data you can share or use for the course (IRB/DUA). Keep subject-level data out of this wiki.
- **19 REDCap subjects have no MEG file** (2026-11-25). All 19 have a 1-month MoCA. Ask the person who makes the PLV files whether they were recorded, are still to be processed, or failed quality control. Processing them could raise Aim 2 from 71 toward 90 subjects.
- ~~Access to all 5 bands~~ → all 5 bands (PLV and ciPLV) are in every MAT file (checked 2026-11-25). Still open: the 37 not-yet-processed subjects; the per-epoch time series (for augmentation).
- Whether the VCI FHNN used the net-sci configuration (likely, since it is the same author; unconfirmed). [[ramirez-2025-fhnn-aging]] is the reference for the original design; [[baker-2024-hyperbolic-meg-scd]] for the radius feature and the HGCN variant.
- Whether the 576 course allows building on the net-sci project, and how to cite it.

## Related
[[meg-functional-connectivity]] · [[brain-network-graph-metrics]] · [[hyperbolic-geometry]] · [[hyperbolic-neural-networks]] · [[graph-neural-networks]] · [[link-prediction]] · [[small-sample-evaluation]] · [[final-project-deliverables]] · [[final-project-literature-search]] · [[final-project-proposal]] · [[final-project-study-design]] · [[overview]]

## Sources
[[vci-meg-report-draft]] · [[vci-aazhang-talk-slides]] · [[vci-aazhang-talk-outline]] · [[net-sci-pd-eeg-fhnn]] · [[project-readme]] · [[fhnn-vci-code]] · [[baker-2024-hyperbolic-meg-scd]] · [[ramirez-2025-fhnn-aging]] · [[fp-rubric-timeline-2026]] · [[fp-example-projects]]
