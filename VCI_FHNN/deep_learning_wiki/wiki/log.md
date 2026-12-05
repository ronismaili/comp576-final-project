---
title: Log
type: overview
updated: 2026-11-16
---

# Log

Append-only. Each entry starts with `## [YYYY-MM-DD] <op> | <title>` so it can be grepped (e.g. `grep "^## \[" log.md`).

## [2026-10-19] setup | Wiki initialized
- Created `CLAUDE.md` (schema), `wiki/index.md`, `wiki/log.md`, `wiki/overview.md`, `wiki/timeline.md`, `wiki/people.md`.
- Converted 12 PDFs from `raw/` to `raw/md/` with MarkItDown. Skipped `raw/Lec-03_f20 (1).pdf` (same MD5 as `Lec-03_f20.pdf`).
- Note: most slides are figure-heavy, so the extracted text is often just slide titles. Formulas and details that only appear in figures are marked *(background)* on concept pages.

## [2026-10-19] ingest | Lec 1: Introduction to Deep Machine Learning
- Source: [[lec01-intro-deep-learning]]
- Touched: [[nuisance-variation-and-disentangling]], [[neural-network-basics]], [[cnn-architectures]], [[visualizing-convnets]], [[generative-adversarial-networks]], [[language-models]], [[implicit-regularization]], [[siamese-networks-and-face-recognition]]

## [2026-10-19] ingest | Lec 2: A Brief History of Neural Networks
- Source: [[lec02-history-of-neural-networks]]
- Touched: [[early-neuron-models]], [[universal-approximation]], [[hopfield-networks]], [[backpropagation]], [[convolutional-layer]], [[lstm-and-gru]]

## [2026-10-19] ingest | Lec 3: Neural Networks & Backpropagation
- Source: [[lec03-neural-networks-and-backprop]]
- Touched: [[neural-network-basics]], [[universal-approximation]], [[gradient-descent-and-optimizers]], [[backpropagation]], [[early-neuron-models]]

## [2026-10-19] ingest | Lec 5: Building and Training ConvNets
- Source: [[lec05-intro-to-convnets]]
- Touched: [[convolutional-layer]], [[activation-functions]], [[weight-initialization]], [[gradient-descent-and-optimizers]], [[regularization]], [[normalization]], [[transfer-learning]], [[training-practice]]

## [2026-10-19] ingest | Lec 6: Species of ConvNets
- Source: [[lec06-species-of-convnets]]
- Touched: [[cnn-architectures]], [[siamese-networks-and-face-recognition]], [[segmentation-and-dense-prediction]], [[wavenet-and-dilated-convolution]], [[autoencoders]], [[variational-autoencoder]], [[generative-adversarial-networks]]

## [2026-10-19] ingest | Lec 7: Introduction to Transformers
- Source: [[lec07-intro-to-transformers]]
- Touched: [[attention-and-transformers]], [[positional-encoding]], [[vision-transformer]], [[normalization]], [[autoencoders]], [[segmentation-and-dense-prediction]]

## [2026-10-19] ingest | Lec 7 (Patel): Visualizing ConvNets & Intro to RNNs
- Source: [[lec07-1-visualizing-convnets-and-rnns]]
- Touched: [[visualizing-convnets]], [[recurrent-neural-networks]], [[lstm-and-gru]], [[normalization]], [[language-models]], [[hopfield-networks]]

## [2026-10-19] ingest | Lec 8: Gated RNN Architectures & Applications
- Source: [[lec08-gated-rnns]]
- Touched: [[lstm-and-gru]], [[recurrent-neural-networks]], [[normalization]]
- Note: mostly overlaps Lec 7-1. New material: streamlined normalization, notes on each application.

## [2026-10-19] ingest | Lec 10: RNN Language Models
- Source: [[lec10-rnn-language-models]]
- Touched: [[language-models]], [[word-embeddings]], [[tokenization]]

## [2026-10-19] ingest | Lec 11: Deep Reinforcement Learning
- Source: [[lec11-deep-reinforcement-learning]]
- Touched: [[reinforcement-learning-basics]], [[deep-q-networks]], [[policy-gradients-and-actor-critic]], [[deep-rl-applications]]

## [2026-10-19] ingest | Guest talk: Neural Nets as Splines
- Source: [[nn-as-splines]]
- Touched: [[neural-nets-as-splines]], [[implicit-regularization]], [[weight-initialization]], [[universal-approximation]], [[generative-adversarial-networks]], [[activation-functions]]

## [2026-10-19] ingest | Guest lecture: Large Language Models (Dec 2025)
- Source: [[llm-lecture]]
- Touched: [[large-language-models]], [[tokenization]], [[positional-encoding]], [[llm-training-pipeline]], [[llm-inference-and-applications]], [[llm-limitations-and-safety]], [[diffusion-and-flow-models]], [[attention-and-transformers]], [[vision-transformer]], [[variational-autoencoder]]
- Flagged discrepancies between slides and standard citations (Llama-2 token count, Neural ODE year, GPT-2 year). They are noted inline.

## [2026-10-19] lint | Initial pass
- 58 pages (12 sources, 41 concepts, 5 hub). 0 broken wikilinks, 0 orphans.
- Known gaps: no Lec 4 or Lec 9 source. Candidates for future pages: mixture-of-experts, contrastive-learning, neural-turing-machines, model-based-rl (each is currently a section inside another page).

## [2026-11-11] ingest | Final-project sources: VCI MEG cohort (report draft, talk deck, talk outline)
- Raw: `raw/VCI_MEG_Hyperbolic_Report first draft.docx`, `raw/VCI Aazhang lab.pptx` (both converted to `raw/md/`), `raw/Aazhang PPT outline.md` (already Markdown).
- Sources: [[vci-meg-report-draft]], [[vci-aazhang-talk-slides]], [[vci-aazhang-talk-outline]]
- New hub: [[final-project]] (type `project`).
- New concepts: [[meg-functional-connectivity]], [[brain-network-graph-metrics]], [[graph-neural-networks]], [[hyperbolic-geometry]], [[hyperbolic-neural-networks]], [[link-prediction]], [[small-sample-evaluation]]
- Cross-linked: [[word-embeddings]], [[autoencoders]], [[transfer-learning]], [[convolutional-layer]], [[siamese-networks-and-face-recognition]], [[training-practice]], [[regularization]], [[attention-and-transformers]]
- Updated: [[index]], [[overview]], [[timeline]], [[people]]; CLAUDE.md (project type, raw notes).
- Flagged:
  - The 6→12 m p ≈ 8.3×10⁻⁶ is below the exact Mann–Whitney floor for 3 vs 19 (1.3×10⁻³; verified with scipy).
  - Reported accuracies sit at the majority-class baselines.
  - The deck omits the geometric-ML section.
  - ICA vs SOBI conflict; PLV formula typo; abstract/§3.2 and abstract/conclusion inconsistencies; "Brain Control Toolbox" typo.
- No lecture covers GNNs, so [[graph-neural-networks]] is mostly *(background)*.

## [2026-11-11] ingest | Net-sci project: Benchmarking EEG Connectivity and Detecting PD with FHNNs
- Raw: `raw/net-sci project final.tex` (primary; clean equations) and `raw/net_sci_project_final.pdf` (figures; MarkItDown text in `raw/md/` is space-stripped). Pages 2, 3 and 9 were rendered to check equations and figures.
- Source: [[net-sci-pd-eeg-fhnn]], the predecessor of the DL final project. The user intends to borrow from it.
- Updated: [[final-project]] (new sections "Borrowing from the net-sci project" and "What is new for the DL course"), [[hyperbolic-neural-networks]] (sourced formulas + working config), [[link-prediction]], [[meg-functional-connectivity]] (EEG/AEC + VCI-vs-PD pipeline table), [[small-sample-evaluation]], [[graph-neural-networks]], [[hyperbolic-geometry]], [[index]], [[overview]], [[timeline]], [[people]]; CLAUDE.md.
- Flagged:
  - Curvature sign typo ($-1/K$, $-K$) and centroid denominator typo in the write-up.
  - "Embeddings improved both pipelines" is false for PLV AUC-ROC (0.776 vs 0.786); all CIs overlap and no paired test was run.
  - AUC-PR chance is 0.58, not 0.5.
  - Link-prediction CIs treat edges as independent; the commented-out graph-level bootstrap in the .tex is the better version.
  - Aim 2 says SVM but the methods use RF; one sentence is truncated.

## [2026-11-11] deliverable | Restyled Aazhang group-meeting deck
- Output: `deliverables/VCI Aazhang lab v2.pptx` (49 slides, 16:9, speaker notes on every slide). `raw/VCI Aazhang lab.pptx` is left untouched.
- Content:
  - Every slide from the original deck is carried over, with its notes.
  - Full label table (all 11 MoCA variables) plus majority baselines and an imbalance chart.
  - The data-structure slide shows that ciPLV is already stored for every band.
  - Section 6 (geometric ML), which was missing from the original deck, is restored from [[vci-aazhang-talk-outline]] and [[vci-meg-report-draft]].
  - Regional-convergence slide and a classification-vs-baseline chart.
  - Section 9 proposal drawn from [[final-project]] and [[net-sci-pd-eeg-fhnn]].
  - Backup slides: the four hard questions and the classification/region figures.
- The limbic p-value is flagged "to re-verify" on the slides and in the notes (see [[small-sample-evaluation]]).

## [2026-11-11] deliverable | Project README
- Wrote `H:/My Drive/Courses/deep_learning/project/README.md`, a simplified project summary: adjacency matrices, Euclidean vs hyperbolic embeddings (FHNN), Task 1 link prediction, Task 2 RF/SVM on embeddings for 3-class MoCA, and what MoCA is (background).
- Updated: [[final-project]] (Deliverables).

## [2026-11-11] deliverable | Project README: datasets and MAT format
- Added the VCI (main) and MCI (link-prediction augmentation) datasets, sites, session-to-month mapping, and the MAT struct layout (`band(k).plv_rms`) to `project/README.md`. The format was checked on all 257 files: 90×90, symmetric, NaN on two diagonal entries.
- Updated: [[final-project]] (dataset card row).

## [2026-11-11] query | Graph-embedding papers with code, sized to our data
- Web search for graph-embedding papers (hyperbolic, Euclidean, brain-network GNNs, pretraining and augmentation), filtered to those with public code and a data scale close to ours (257 graphs of 90 AAL nodes; about 53–73 labels).
- Added `project/README.md` Section 7: 20 full citations with links, in three tiers: most promising (BrainGB, IBGNN, PTGB, HGCN, HyboNet, GAE, node2vec, PyG, Baker 2024, Ramirez 2025), usable with care, and background without code. Also a per-participant method split.
- Finding: `fhnn_vci_public/config.py` already provides Shallow, MLP, GCN, GAT, HNN, HGCN and HyboNet encoders, so a matched Euclidean-vs-hyperbolic comparison needs only config changes.

## [2026-11-16] ingest | Project folder: README, FHNN code, Baker 2024, Ramirez 2025, rubric, example projects
- Linked `../project/` into `raw/` as `raw/project.lnk`, a Windows shortcut. A symlink was not possible: symlinks need admin rights, and the Google Drive H: drive rejects junctions and WSL symlinks.
- Converted to `raw/md/`: `baker-2024-hyperbolic-meg-scd`, `ramirez-2025-fhnn-aging`, `fp-rubric-timeline-2026`, `fp-example-report-{yuan,tang}`, `fp-example-poster-{results,576,transfer,panakkal,bl44}`. All poster and report pages were also rendered and inspected, because their text is thin.
- New sources: [[project-readme]], [[fhnn-vci-code]], [[baker-2024-hyperbolic-meg-scd]], [[ramirez-2025-fhnn-aging]], [[fp-rubric-timeline-2026]], [[fp-example-projects]].
- New project page: [[final-project-deliverables]] (deadlines, scope vs past projects, poster and report plans, rigor checklist).
- Updated: [[final-project]] (pointer to the plan and deliverables, Problem 9, open questions), [[hyperbolic-neural-networks]], [[hyperbolic-geometry]], [[link-prediction]], [[people]], [[timeline]], [[index]]; CLAUDE.md (raw/project.lnk, data-handling rules).
- Flagged:
  - **`step1_ import_plv_matrices.py` loads alpha (`band[2]`), not theta.** Verified on files in both `data_matlab/` and `PLV mats/`.
  - The code thresholds globally at the 95th percentile, while the README asks for a per-subject top 5%.
  - Edge splits: 5/10 in the code vs 10/10 in the README.
  - Ramirez reports AUC 0.895 but "≈70%" in the grid-search text; its threshold is 0.360 in the text and 5% in the caption.
  - The rubric has date errors (a 2025 date, Dec 11/12 vs Dec 9). It asks for IEEE format, but the example reports use CVPR. Code Availability gates 50 points.
- Not ingested on purpose: `PLV mats/VCI/JHU VCI REDCap deID.csv` (clinical data) and per-subject matrices.

## [2026-11-16] deliverable | Project proposal (LaTeX)
- Output: `deliverables/proposal/vci_meg_proposal.tex` and `references.bib`.
- Layout follows `raw/net-sci project final.tex` (NeurIPS 2023 `[final]`; falls back to a 1-inch layout if `neurips_2023.sty` is missing).
- Sections: Abstract; **Background and Motivation** (main section: PSCI burden, minor stroke as a network disorder, MEG/PLV/ciPLV and fingerprints, stability vs plasticity and homeostasis, hierarchy and hyperbolic embeddings, Baker 2024 / Ramirez 2025, three gaps); TikZ pipeline figure; Aims 1–2; Methods (data table, graph construction, Lorentz/FD/margin equations, Task 1 and Task 2 protocols, baselines, statistics, code fixes); roles and timeline; risks; disclosure.
- Background draws on the HHMI wiki (`F:/yash/hhmi/wiki/answers/2026-10-24-research-direction-geometric-set-point.md`, `2026-10-26-aims-from-available-data.md`) and its PubMed-verified reference list. Aggregate preliminary results only: fingerprint r ≈ 0.34 vs −0.03, 18–21 of 35 re-identified; global synchrony does not track MoCA within site.
- References: 33 BibTeX entries. Journal metadata was fetched from PubMed esummary (PMIDs in `note`); conference papers and preprints come from [[project-readme]].
- Not compiled: no TeX on this machine, and running a downloaded Tectonic binary was blocked. The source passed a static check (braces, environments, citation keys, labels).

## [2026-11-16] deliverable | Proposal moved to Overleaf
- The proposal now lives only in the Overleaf project synced through Dropbox: `C:/Users/yvakilna/Dropbox/Apps/Overleaf/deep_learning_proposal/` (`vci_meg_proposal.tex`, `references.bib`, `neurips_2023.sty`). The shortcut is `deliverables/deep_learning_proposal (Overleaf).lnk`. The identical local copies in `deliverables/proposal/` were removed so the two cannot drift apart.
- Edited in place: the preamble now loads `neurips_2023` directly (the 1-inch fallback is removed, since the style file is in the project). The local style already has the conference notice box disabled, so no NeurIPS footer prints.
- Updated: [[final-project]] (Deliverables), CLAUDE.md.

## [2026-11-16] deliverable | Proposal: co-authors added
- Added Ron Ismaili and Daniel Richards (Department of Computer Science, Rice University) to the author block of the Overleaf `vci_meg_proposal.tex`, separated with `\And`. The disclosure now says "the first author's earlier ... project".
- Open: the roles table still lists 4 member slots, while the team now has 3 people.
- Yash S. Vakilna's affiliation is now "Department of Electrical and Computer Engineering, Rice University and UTHealth Houston". The course line was removed from the author block.

## [2026-11-18] query | Literature and code search for the final project
- Four parallel search agents: Hugging Face (Papers/Models/Datasets), PubMed (E-utilities + PMC), Papers with Code (site now redirects to HF; used the `pwc-archive` HF org + GitHub), NeurIPS/ICLR/ICML/MICCAI. Every repo checked via the GitHub API (stars, last push, license, framework).
- New page: [[final-project-literature-search]] (recommended stack mapped to the plan, deduplicated verified-code table, 3 feasible ideas, avoid list, PubMed background citations).
- Updated: [[final-project]] (pointer + Related), [[index]].
- Key findings: no EEG/MEG foundation model accepts PLV matrices (only BrainGFM, fMRI-pretrained, takes FC); no hyperbolic repo does graph classification out of the box; RethinkingBCA and Katsman & Gilbert (TMLR 2025) predict classical/Euclidean baselines may match GNN/HGNN at small n; PLV∘PLV is PSD, so PLV² + εI is a valid SPD input for tangent-space/SPDNet.
- Flagged: PMID 41351547 (minor-stroke MEG, beta connectivity) may be the same cohort. Agents disagreed on HypLL; the verified check found no graph layers, so geoopt + FHNN layers is recommended.

## [2026-11-18] query | Implementation difficulty for the literature-search methods
- Added **How easy is each one to implement?** to [[final-project-literature-search]]. It has a difficulty table (★–★★★★, hours, install, concepts, gotchas) aimed at first-year CS master's students, leakage-safe starter code for the tangent-space/TabPFN baselines, a 3-person role split with milestones to the Dec 8 poster, and learning resources.
- Install facts were checked against the repos on 2026-11-18. TabPFN (Python ≥ 3.10, torch ≥ 2.5), spd_learn (Python ≥ 3.11, torch ≥ 2.3), julearn (Python ≥ 3.12), PyGCL (torch ≥ 2.0, PyG ≥ 2.5) and geoopt (torch ≥ 2.0.1) have clean pip installs. BNT pins torch 1.12, hard-codes `.cuda()`, logs to wandb and uses one 70/10/20 split, so lift its model classes instead of running its scripts. MaskGAE pins torch 1.12 plus compiled extensions, so reimplement it.

## [2026-11-18] maintenance | Overleaf Dropbox access from WSL
- Resolved `deliverables/deep_learning_proposal (Overleaf).lnk` to `C:\Users\yvakilna\Dropbox\Apps\Overleaf\deep_learning_proposal` and verified its WSL path: `/mnt/c/Users/yvakilna/Dropbox/Apps/Overleaf/deep_learning_proposal/`.
- Confirmed the directory is readable and contains `vci_meg_proposal.tex`, `vci_meg_proposal_4page.tex`, `references.bib`, `neurips_2023.sty`, and `IEEEtran.cls`.
- Updated [[final-project]] (Deliverables) with the WSL path, `wslpath` conversion command, and instruction to use the synced originals directly.

## [2026-11-25] query | Study design for the final project
- Read the submitted proposal (`vci_meg_proposal_4page_final.tex`, Overleaf folder) and turned it into a protocol: [[final-project-study-design]].
- Format-only count of `project/PLV mats/`: 185 subjects (79 VCI, 106 MCI), 257 recordings; VCI visits 73/41/28/9; 6 VCI subjects lack a visit-1 file. No clinical CSV read.
- Key design choices: one cross-fitted 5-fold subject split (stratified by cohort × site × class) serving both aims, so Aim 2 test subjects are never seen by their encoder; group-template baseline for link prediction; degree/strength/raw/site baselines for MoCA; permutations refit only the classifier (encoder is label-free); margin m = 0.5; dim = 3 primary; target decision rule (3 classes only if each has ≥ 10 subjects).
- Updated: [[final-project]] (pointer + Related), [[index]].

## [2026-11-25] ingest | Final 4-page proposal (Overleaf)
- Read `vci_meg_proposal_4page_final.tex` (last edited 2026-11-19; IEEE, 3 authors, 19 citations / 35 bib entries) and the team responses in `deliverables/proposal-review-4page-final.md`.
- New page: [[final-project-proposal]] (aims, methods, timeline, risks, review decisions, open points in the text).
- Team decisions now reflected across the wiki: **no baselines** (review 2.6), **no low-dimension claim** (2.5), 5/10 edge split (2.11), "Aim" not "Task", "subjects" not "patients".
- Revised [[final-project-study-design]] to match: removed the H1b/H3 baseline hypotheses, template/degree/raw/site rows and the dim = 16 sweep from the protocol; kept them as a labelled optional section (§8). The permutation null is now the only Aim 2 reference.
- Updated: [[final-project]] (scope, deliverables, Overleaf file list, open questions), [[final-project-deliverables]] (milestones, scope row, checklist, fix list), [[index]], CLAUDE.md (layout).
- Open points flagged: 3 members vs 4 encoders; UTSW named as a VCI site but appears only in the MCI files; Risks promises site-stratified CV and permutation p-values that the Aim 2 paragraph omits; review comment 2.7 unanswered.

## [2026-11-25] query | Outputs to compute for Aim 1 and Aim 2
- Listed the concrete outputs of each aim from the final proposal, tagged as promised in the proposal text [P] or recommended to support a proposal claim [R]. Filed as §11 "Outputs to compute" in [[final-project-study-design]].

## [2026-11-25] query | Conventional classifiers for hyperbolic (FHNN) embeddings
- The user works on **FHNN only**. Asked which conventional ML classifier suits hyperbolic embeddings.
- Web search (verified papers/repos): Feragen 2015 geodesic exponential kernels; Fang 2021 hyperbolic kernels; Cho 2019 HSVM (hyplinear) and Yang 2025 hsvm-relax; Doorenbos 2024 HoroRF; Chlenski 2025 product-space RF.
- New page: [[hyperbolic-embedding-classifiers]]. Recommendation: geodesic Laplacian-kernel SVM on the summed per-region distance (PD by CND of hyperbolic distance), with `logmap0` tangent features + LR as secondary and radii + RF as the proposal's primary. Single-point hyperbolic classifiers don't fit, because a subject is 90 points.
- Code check: `lmath.cdist` ignores `k` (exact only for k = 1); `dist0` omits the sqrt(k) factor.
- Updated: [[final-project-study-design]] (Aim 2 classifiers, roles, A2.1), [[final-project-proposal]] (open points), [[index]].

## [2026-11-25] maintenance | Code and data locations
- Recorded the canonical paths: code `H:\My Drive\Courses\deep_learning\project\fhnn_vci_public`, data `H:\My Drive\Courses\deep_learning\project\PLV mats` (plus WSL forms).
- [[final-project]]: new section **Code and data locations** (path table, `PLV mats/` tree with file-name patterns per site/session, band index note, how `step1` must be redirected). Format-only listing; the clinical CSV was not read.
- [[fhnn-vci-code]]: new section **Where it lives** (cwd-relative paths, inputs/intermediates/outputs, shipped data = 29-subject JHU visit-1 subset, `vci_labels.txt` = ROI names). No code changes since the 2026-11-16 ingest. Noted that the local git index shows every file as a staged deletion.
- Updated: [[index]].

## [2026-11-25] query | Do the hyperbolic classifiers need downloaded code?
- No for the recommended options. `fhnn_vci_public/environment.yml` already pins torch 2.5.1 (CPU), geoopt 0.5.0, scikit-learn 1.7.0 and numpy 1.26.4, and the repo's `manifolds/` has `cdist`, `dist0` and `logmap0`. Added a "What needs downloading" section to [[hyperbolic-embedding-classifiers]].

## [2026-11-25] query | FHNN implementation plan for Aims 1 and 2
- Audited `fhnn_vci_public` (step1, step2, `utils/data_utils.py`, `models/base_models.py`, `layers/hyp_layers.py`, `config.py`). New problems: the VCI graph split is a random 70/20/10 over recordings (seed 42), not over subjects; `TOTAL_SBJS_VCI = 29` is hard-coded; the batch-learning path skips gradient clipping and steps the LR scheduler per batch and per epoch; `model.pth` and the saved embeddings come from the last epoch, not the best; per-pair test scores are not saved. Confirmed OK: held-out edges are masked from the encoder input; the architecture is 90 -> 24 -> dim.
- Site-aware subject count: VCI UTH 34 + JHU 45 = 79; MCI UTH 60 + UTSW 46 = 106.
- New page: [[final-project-implementation-plan]] (Step 0 + Aim 1 + Aim 2, each with input / method / output; file layout; schedule).
- Updated: [[index]], [[final-project]], [[final-project-study-design]], [[fhnn-vci-code]].

## [2026-11-25] ingest | FHNN code base: full structure read
- Read the VCI execution path of `project/fhnn_vci_public` end to end: `config.py`, `step1`–`step3`, `models/base_models.py` (LPModel), `models/encoders.py` (HyboNet), `layers/hyp_layers.py` (LorentzLinear, LorentzAgg), `layers/layers.py` (Fermi–Dirac), `manifolds/lorentz.py`, `utils/data_utils.py` (VCI loaders, `mask_edges`, `process`), `utils/eval_utils.py` (MarginLoss), `environment.yml`, `.vscode/launch.json`, and the saved run `logs/lp/2025_6_16/12` (aggregate metrics only). Outlined (function lists) everything else; `old_code_unused/` not read.
- Rewrote [[fhnn-vci-code]]: repository map with line counts and roles, step-2 call graph, model internals, environment, saved-run summary, and new issues.
- New issues: the logged val/test/early-stopping metrics score **all** edges (most visible in the encoder input), because `mask_edges` overwrites `train_edges` with every edge, so the masked val/test edges are never scored; `--c` is ignored for Lorentz (k = 1); validation negatives are resampled each epoch; `step3` hard-codes an `F:\` path; one gradient step per epoch (20 graphs < batch 64).
- Contradiction fixed: [[final-project-implementation-plan]] said held-out edges were "never visible when they are scored"; added a correction (they are hidden but never scored). Updated [[link-prediction]] (line on code defaults) and [[index]].

## [2026-11-25] lint | Tables not rendering
- The user reported that tables in [[final-project-implementation-plan]] did not render in their Markdown viewer. Cause: each table started on the line right after a heading or a bold label, with no blank line, so the viewer read it as part of the paragraph above. One table (Aim 2 models M1–M4) was also indented inside a numbered list.
- Fix: moved the M1–M4 table out of the list; a script added a blank line before and after every table outside code blocks. 24 pages changed (formatting only). No indented table rows remain.

## [2026-11-25] maintenance | Propagate the code-structure findings
- [[final-project-implementation-plan]]: audit table extended from 10 to 13 rows (11 held-out edges never scored; 12 validation negatives resampled each epoch; 13 `--c` ignored for Lorentz, `step3` hard-coded path). Rewrote the "What already works" paragraph (input is 91 → 24 → dim, counting the time coordinate). Schedule now says fixes 1–9 and 11–13.
- [[final-project]]: Known problem 10 (link-prediction metrics include visible edges).
- [[hyperbolic-neural-networks]]: new list "How the code differs from the formulas" (K fixed at −1, squared Lorentzian distance in the decoder, fixed r/t, HL time-coordinate variant, aggregation, probability-space hinge, input lift). Open question on the VCI configuration partly answered by the code.
- Updated: [[index]].

## [2026-11-25] query | Alternatives to test for the FHNN pipeline
- Format check of the MAT files: 5 bands (delta 2–4, theta 4–8, alpha 8–12, beta 12–30, gamma 30–55 Hz), each with `plv_rms` and `ciplv_rms` (corrected imaginary PLV). Both are symmetric and non-negative, with no off-diagonal NaNs.
- Added § Alternatives to test to [[final-project-implementation-plan]]: graph construction (band, PLV vs ciPLV, density 5–20%), encoder (dim, curvature, pretraining set, lr/dropout chosen on validation edges), features F1–F6, classifiers C1–C10, MoCA regression. Selection protocol: the primary pipeline stays confirmatory; the best pipeline is chosen by nested CV (inner loop refits classifiers only, since encoders are label-free); the full grid is shown as an exploratory heatmap. Staged compute budget of about 100 FHNN runs.
- Updated: schedule in the plan, pointer in [[final-project-study-design]].

## [2026-11-25] maintenance | Analysis workspace created
- New folder `project/analysis/` (next to `fhnn_vci_public/` and `PLV mats/`): `README.md` (layout, paths, data rules, environment), `.gitignore` (data, logs, arrays, weights, local predictions), `config/study_config.yaml` (frozen choices from the plan: theta `band[1]`, per-recording top 200 edges, 5 subject folds, 5/10 edge split, HyboNet dim 3, margin 0.5, bootstrap/permutation settings; Aim 2 target TBD), and empty `scripts/`, `src/`, `notebooks/`, `data/{interim,labels}/`, `logs/`, `results/{aim1,aim2}/`, `figures/`. No scripts written yet; no data copied.
- Updated: [[final-project-implementation-plan]] (Repository layout now points to the workspace), [[final-project]] (locations table), CLAUDE.md (layout note).

## [2026-11-25] query | Site harmonization as an alternative
- Added § F "Site harmonization" to [[final-project-implementation-plan]]: H0 none (primary), H1 edge-wise z-score within site (requested; caveat: removes the shared hub architecture), H2 site standardisation rescaled to the pooled distribution, H3 ComBat via neuroHarmonize (learn on training recordings, apply to test; verified API), H4 feature-level z-score for Aim 2.
- Rules: fit on outer-training subjects only (per-fold adjacency files), one recording per subject for site statistics, no MoCA covariate, check class × site first. Diagnostics: site prediction before/after, plus Aim 1 / Aim 2 kept side by side. Stage E: 15 FHNN runs; total about 115.

## [2026-11-25] maintenance | Workspace renamed to yash_analysis
- Renamed `project/analysis/` to `project/yash_analysis/` (Yash's FHNN-arm workspace). Updated its `README.md` and `config/study_config.yaml` comments, [[final-project]] (locations table), [[final-project-implementation-plan]] (Repository layout) and CLAUDE.md. The entry above keeps the old name as history.

## [2026-11-25] maintenance | Conda env vci-fhnn
- Wrote `project/fhnn_vci_public/environment_576.yml` and created the env `vci-fhnn` (Python 3.10.22, torch 2.5.1+cpu, geoopt 0.5.0, numpy 1.26.4, scipy 1.10.1, scikit-learn 1.7.0, pandas 2.3.0, statsmodels 0.15.0, neuroHarmonize 2.5.2). Left out `gensim` and `apex`, which only unused modules import.
- Smoke test passed (imports, Lorentz manifold checks, neuroHarmonize learn/apply). TabPFN not installed. Recorded in [[final-project-implementation-plan]] § Environment.

## [2026-11-25] deliverable | step0_build_dataset.py implemented
- Wrote `project/yash_analysis/scripts/step0_build_dataset.py`. It reads `config/study_config.yaml`, resolves `../PLV mats` from the script's own location (`--plv-root` overrides), selects theta by band name, zeroes the NaN diagonal, keeps the top 200 edges per recording, writes `plv_theta.npy`, `adj_top5.npy`, `manifest.csv`, `splits.csv` (5 subject folds plus `val_for_fold_k`), `roi_labels.txt` and `step0_summary.json` (aggregate counts only) to `data/interim/`. It never opens the clinical CSV. Labels come only from an optional `data/labels/labels.csv`.
- Format check before writing: MAT `band` is 5×1 with a `name` field (Delta…Gamma), `edges` in Hz, `plv_rms` and `ciplv_rms` (90×90), and 90 `label`s. Filenames parse cleanly (no duplicate subject/session, no ID shared across sites).
- Ran it on the full data: 257 recordings, 185 subjects, all output checks passed (see [[final-project-implementation-plan]] Step 0 status). No labels file yet, so the folds are cohort × site only and the Aim 2 target is TBD.
- Updated: [[final-project-implementation-plan]] (Step 0 status), `yash_analysis/README.md`.

## [2026-11-25] maintenance | Environment recorded across the wiki
- [[fhnn-vci-code]] § Environment now leads with the `vci-fhnn` env (rebuild and run commands, versions, omitted packages, smoke test), followed by the original `vci_cpu` description. Merged into the existing section so there is only one.
- [[final-project]]: pointer to the env. CLAUDE.md (Final project): run code with `conda run -n vci-fhnn`. [[final-project-implementation-plan]] § Environment was already written.

## [2026-11-25] decision | Primary band = alpha
- User decision: the first run uses the pipeline's band, **alpha**, as the primary band. Theta is the first alternative, then delta, beta, gamma.
- Code (`project/yash_analysis`): `config/study_config.yaml` sets `band_index: 2` and `alternative_bands: [Theta, Delta, Beta, Gamma]`. `scripts/step0_build_dataset.py` gains `--band NAME` and writes band-specific files (`plv_<band>.npy`, `adj_top5_<band>.npy`, `thresholds_<band>.csv`, `step0_summary_<band>.json`). The band-specific `kth_weight` column moved out of `manifest.csv`. Ran Step 0 for theta and alpha: 257 recordings, 185 subjects, 200 edges each. `splits.csv` is byte-identical to before.
- Finding: alpha and theta top-5% graphs share a median of 90% of their edges (range 79–97%).
- Updated: [[final-project-implementation-plan]] (audit row 1, Step 0, primary pipeline, G1, stages A/A2/B/C, report wording), [[final-project-study-design]], [[final-project-deliverables]], [[final-project-proposal]], [[final-project]].

## [2026-11-25] query | Aim 1 hyperparameter sweep
- Added § "Aim 1 hyperparameter sweep" to [[final-project-implementation-plan]], written as a loop (objective, check, state, step, stop) that Claude can run with a self-paced `/loop`. Objective: maximise mean validation-edge ROC-AUC over each fold's early-stopping subjects; test edges are scored once, after the freeze.
- Search space (flags checked in `config.py`; decoder `r`/`t` are fixed floats, so tunable): lr, dropout, weight decay, margin (< 1), r, t, grad clip, StepLR frequency, `use-att`. Fixed: graph configuration, `dim = 3`, 2 layers, K = −1, splits. Random search: 24 settings + baseline `cfg00`, list frozen in `sweep_configs.csv` before the first run.
- Stages: S1 screen on fold 1 (short budget) → top 4 + baseline on folds 1–5 at full budget (S2) → freeze the winner in `study_config.yaml` (S3). About 50 runs. Prerequisite: audit fixes 7, 8, 11, 12 (without fix 11 the score is not held-out).
- Flagged: a FHNN-only sweep conflicts with study-design rule 6 (shared dropout / weight decay / clipping). Recommendation: same sweep protocol and budget for every encoder; report baseline and tuned rows. Team decision pending.
- Also updated: E4 row, compute budget (stage S, ≈ 160 runs total), schedule (Nov 27–30), repository layout (`aim1_sweep_configs.py`). [[index]] summary line.

## [2026-11-25] decision | Run 0: original reference first
- User decision: run the original pipeline with no changes first, then the alternatives.
- New script `project/yash_analysis/scripts/run0_original_reference.py`: copies `fhnn_vci_public` to `runs/run0_original/repo/` (the original is not modified), runs the original step1 (29 files, alpha, global 95th-percentile threshold) and step2 (the launch.json command), and writes `results/run0_original/summary.json`.
- `config/study_config.yaml` gains `run_order`: run0 → A (alpha) → A2 (theta) → B → C → D → E.
- Updated [[final-project-implementation-plan]] (§ Run 0, compute table, schedule).

## [2026-11-25] maintenance | STE rewrite of the Aim 1 sweep section
- Rewrote § "Aim 1 hyperparameter sweep" in [[final-project-implementation-plan]] in Simplified Technical English (Strict for the loop definition and the `/loop` prompt, STE-flavored for the rest). Linter: 13 hard findings → 0.
- Resolved two ambiguities: a NaN run now gets status `nan` (not `failed`), and a setting that fails on 2 folds is dropped without stopping the loop. Stage "S2 confirm" renamed "S2 full". The `/loop` prompt now gives the plan's absolute path.

## [2026-11-25] maintenance | Sweep added to the run order
- [[final-project-implementation-plan]] § Run 0 "Run order" and `study_config.yaml` → `run_order` now read: Run 0 → fold-1 dry run → S (Aim 1 sweep: S1 → S2 → S3 freeze) → A (with the sweep winner) → A2 → B → C → D → E. Stages A2–E reuse the sweep winner.

## [2026-11-25] run | Run 0: original reference results
- `run0_original_reference.py` now has two modes: `--step1 saved` (default; uses the original run's saved arrays, exact reproduction) and `--step1 rerun` (runs step1 again on this drive). Fixed the metric parser for the log format ("ROC 0.97", no colon).
- Saved mode: same split as `logs/lp/2025_6_16/12` (test recordings [0, 16, 9, 27], 1486 test edges). Val ROC/AP 0.955/0.914, test 0.940/0.875 (saved run: 0.957/0.916 and 0.951/0.895).
- Rerun mode: the same 29 matrices in a different order (28 of 29 move, because `os.listdir` order differs on Google Drive), so the seed-42 split picks other test recordings. Test ROC/AP 0.973/0.942.
- About 25 s per run for 29 graphs. Results in [[final-project-implementation-plan]] § Run 0.

## [2026-11-25] query | Learning curves for every run
- Added § "Learning curves (every run)" to [[final-project-implementation-plan]]: each run writes `curves.csv` and a 2 × 2 `curves.png` (loss, accuracy, precision, ROC-AUC vs epoch) for train, validation and test, with the best epoch marked. Accuracy and precision use probability 0.5 (= decoder distance r), so they compare only within one setting. AP is drawn next to precision at 0.5.
- Train metrics: evaluation mode on training edges plus non-edges sampled once. Test curves only after the S3 freeze: Stage A trains the winner again on folds 1–5 with `--log-test-curve` and must reproduce the S2 best epoch and validation AUC (tolerance 1e-4). Sweep runs never compute test curves (loop rules, check and `/loop` prompt updated).
- Also updated: Aim 1 step 4, S3 row, Stage A (0 → 5 runs; total ≈ 165), schedule (Nov 29–30), repository layout (`plot_curves.py`).

## [2026-11-25] run | Run 0 learning curves
- `run0_original_reference.py` adds one training-metric log line to its working copy (`--no-train-log` turns it off). The best validation and test metrics stayed identical with and without it, in both modes.
- New `scripts/plot_learning_curves.py`: 2 × 2 panels (accuracy, loss, average precision, ROC-AUC) vs epoch for train/validation/test, plus CSV of the values. Palette validated (reference slots 1–3); every line has a direct label.
- Findings: in saved mode, train accuracy is about 0.90 vs test 0.87 vs validation 0.85, and ROC-AUC is about 0.94 for all splits. In rerun mode the test graphs score above train. The selected epoch is a validation spike (negatives are resampled at each evaluation). The loss stays at about 1.65 because margin 2.0 keeps it ≥ 1. Recorded in [[final-project-implementation-plan]] § Run 0.

## [2026-11-25] maintenance | Wiki brought up to date with the band decision and Run 0
- [[final-project]]: new § Status (alpha primary, Step 0 built for alpha and theta, Run 0 results, learning curves, next steps); closed the "all 5 bands" open question.
- [[fhnn-vci-code]] § Saved run: Run 0 reproduction facts (same split with the saved arrays; split depends on `os.listdir` order; training metrics not logged; loss ≥ 1 with margin 2.0; about 25 s per run).
- [[final-project-deliverables]]: Run 0 learning curves listed as a candidate "what we tried" poster figure.
- [[index]]: plan entry mentions the alpha decision, Run 0 and the learning curves.

## [2026-11-25] query | FHNN architecture alternatives for link prediction
- Question: should the FHNN architecture change to raise link-prediction scores? Answer: keep the primary FHNN fixed (proposal comparison, Aim 2 radii, Dec 1 freeze). Add the alternatives as an exploratory arm selected by validation AUC.
- [[final-project-implementation-plan]]:
  - Code audit rows 14 (hidden width 24 hard-coded; `--num-layers 3` gives 91 → 3 → 24 → 3, checked in `layers/hyp_layers.py`) and 15 (margin loss only, one negative, fixed `r`/`t`).
  - Sweep: new flags `--loss {margin,bce}`, `--neg-ratio {1,5}`, `--learn-rt`, `--hidden-dim {24,64,128}`, `--act {None,relu}` (grid ≈ 1.3 million cells, still 24 random settings + `cfg00`). These also apply to GCN-GAE and HGCN.
  - New § "Reference AUCs (before the sweep)": group template, common neighbours, Adamic–Adar on the sweep's validation pairs. Template from the training subjects of each fold without the validation subjects.
  - New § G "FHNN architecture variants (FHNN+, Aim 1 only)": AR1–AR7, leakage rules, Aim 2 effect, decision rule from learning curves, Stage F protocol (6 + 10 runs). Not to do: raw PLV rows as features, mixed-curvature spaces.
  - Fold-1 dry run marked done (reported by the user). Its outputs are not in `yash_analysis/logs/`, so the plan has blank slots for its numbers.
  - Run order, compute budget (≈ 181 runs), schedule, repository layout (`aim1_reference_auc.py`).
- `study_config.yaml` → `run_order`: dry run marked done, `F_fhnn_plus_architecture` after A2. [[index]] summary line.

## [2026-11-25] deliverable | Code fixes, sweep runner and reference AUCs
- New code in `project/yash_analysis/` (the original `fhnn_vci_public` is not changed, so Run 0 stays a reference):
  - `src/fhnn_data.py`: config, Step 0 arrays, subject-level fold graphs with a leakage assertion, deterministic per-graph edge split.
  - `scripts/aim1_train_fold.py`: original `LPModel` + corrected loop. Fixes 4–8, 11, 12, 14 (`--hidden-dim` via a run-time replacement of `get_dim_act_curv`), 15 (`--loss bce`, `--neg-ratio`, `--learn-rt`). Writes `result.json`, `curves.csv`, `curves.png`, `best_model.pth`.
  - `scripts/run_sweep.py`: S1 → S2 → freeze (`fhnn_tuned:` block), resumable, drop and stop rules, `sweep_log.csv`, `sweep_summary.md`, `--smoke` logic test. `scripts/plot_curves.py`, `scripts/aim1_reference_auc.py`.
- Checks: overfit 5 graphs → training-edge AUC 0.986; fold-1 dry run → held-out val ROC-AUC 0.972, 2287 parameters, constraint error 9e-5, about 1.7 s per epoch; all new flags run; smoke test passed (resume, freeze, repeated freeze).
- Findings: `--use-att 1` crashes in the original code (removed from the sweep). The original `MarginLoss` adds a constant m/2; the Run 0 note "mean difference about 0.35" was wrong, it is about 0.7 (corrected in [[final-project-implementation-plan]]).
- Reference AUCs (alpha, validation pairs, 5 folds): group template 0.992, CN 0.913, AA 0.914. The template beats the FHNN dry run (0.972).
- `results/aim1/sweep/sweep_configs.csv` written (25 settings, seed 0, 13 swept keys). No sweep run started. Constraint tolerance set to 1e-3 (float32), a deviation from 1e-4.
- Model note for the loop: run the `/loop` on Sonnet 5.5 in a new session; the loop only calls `run_sweep.py`.
- Updated: [[final-project-implementation-plan]] (implementation status, prerequisites, reference AUC results, search space, S3, loop implementation and new `/loop` prompt), [[fhnn-vci-code]] (`use_att` bug, MarginLoss constant), [[final-project]] (status), `yash_analysis/README.md`, `config/study_config.yaml` (`sweep:` block).

## [2026-11-25] query | Ready to start the loop?
- Checked the plan and the disk. Blockers: `data/labels/labels.csv` is missing (Step 0 must run again with labels before the sweep, because the folds change); the loop could not tell whether a sweep was running; the "AUC near 0.95 means fix 11 is missing" check was obsolete and would stop the loop on correct results.
- `run_sweep.py`: lock file with heartbeat (`ALREADY RUNNING`, exit 3; `status` first line `SWEEP RUNNING` / `SWEEP NOT RUNNING`), and child processes get the conda DLL folders on PATH (a background start with python.exe directly crashed with 0xC06D007E before this fix). Both tested with concurrent smoke runs; the "3 failures in a row" stop also triggered correctly.
- [[final-project-implementation-plan]]: prerequisite 5 (labels before the sweep), lock notes, obsolete check marked, new `/loop` prompt.
- Answer on agents: one loop session only. `run_sweep.py` already runs 4 training processes in parallel (3 threads each); more agents add no speed and the lock refuses a second sweep.

## [2026-11-25] deliverable | labels.csv from the REDCap export
- User request: make `labels.csv` from `PLV mats/VCI/JHU VCI REDCap deID.csv`. Only column names and aggregate counts were inspected; no rows or IDs were printed.
- Findings: long format (one row per subject × visit; events 1m/6m/12m/24m); `moca` on each visit row is that visit's total (100% agreement with `moca_mild_*` = moca < 26 and `moca_severe_*` = moca < 19); `VC number` matches the MEG subject numbers of both sites, and the JHU and UTH number sets do not overlap. 98 REDCap subjects, 79 with MEG, 19 without MEG dropped.
- New `yash_analysis/scripts/make_labels.py` → `data/labels/labels.csv` (subject_key, site, moca_1m/6m/12m/24m; local, git-ignored).
- **Aim 2 set: 71 subjects** (not 53). 1-month classes normal 42, mild 25, severe 4 → target **binary** (written to the config by Step 0 `--write-target`). Step 0 rerun for alpha and theta; `splits.csv` changed (now class-stratified; 5–6 impaired, 7–9 normal per fold).
- Reference AUCs recomputed on the new folds: template 0.989, CN 0.916, AA 0.917.
- Updated: [[final-project-implementation-plan]], [[final-project]], [[final-project-study-design]], CLAUDE.md (REDCap exception for `make_labels.py`).

## [2026-11-25] query | Why labels.csv has fewer subjects than REDCap
- `labels.csv` keeps only VCI subjects with MEG data. Subject flow (aggregate): REDCap 98 → with MEG 79 → with 1-month MoCA 77 / with visit-1 MEG 73 → Aim 2 set 71.
- The 19 REDCap subjects without MEG all have a 1-month MoCA (5 with 6 m, 6 with 12 m). The reason for the missing MEG is unknown (open question for the person who makes the PLV files).
- Opened `labels.csv` in the default program at the user's request; its rows were not read into the conversation.
- Updated: [[final-project-implementation-plan]] (subject-flow table, adding subjects later, editing `labels.csv`), [[final-project]] (status line, new open question).

## [2026-11-25] maintenance | New folder wiki/implementation/
- User request (the sweep `/loop` is running in another session; nothing here touched the sweep): a folder of implementation-detail pages.
- New pages (type `implementation`): [[impl-overview]], [[impl-environment]], [[impl-run0-reference]], [[impl-step0-dataset]], [[impl-labels]], [[impl-aim1-training]], [[impl-reference-auc]], [[impl-aim1-sweep]], [[impl-learning-curves]], [[impl-pending]]. Each documents one script or component of `project/yash_analysis/`: inputs, method, outputs, checks and results (aggregate numbers only).
- Updated: [[index]] (new Implementation section), CLAUDE.md (layout and page type), [[final-project-implementation-plan]] and [[final-project]] (pointers).

## [2026-11-25] maintenance | Final-project pages moved to wiki/final-project/
- Moved [[final-project]], [[final-project-proposal]], [[final-project-study-design]], [[final-project-implementation-plan]], [[final-project-deliverables]] and [[final-project-literature-search]] into `wiki/final-project/`. Page names are unchanged, so every `[[wikilink]]` still resolves.
- Updated file paths in CLAUDE.md (layout, hub path), the memory files and `yash_analysis/README.md`.
- Not yet updated (the sweep is running and reads the config at each run): the comment paths in `yash_analysis/config/study_config.yaml`, `scripts/aim1_train_fold.py` and `scripts/run_sweep.py`. Update them after the sweep.

## [2026-11-25] deliverable | Test metrics by epoch, for each run
- New `project/yash_analysis/scripts/plot_test_metrics.py`: test accuracy, loss, AP and ROC-AUC vs epoch, one line per run, selected epoch marked. Accepts Run 0 CSVs and `aim1_train_fold.py` `curves.csv` (`--run "label=path"`). Refuses inputs with no test rows (sweep runs).
- Output: `figures/run0_test_metrics.png`, `results/run0_test_metrics.csv`. Run 0 only (saved vs rerun); not held-out. Selected-epoch test ROC-AUC 0.940 (saved, epoch 82) vs 0.973 (rerun, epoch 83); AP 0.875 vs 0.942.

## [2026-11-25] deliverable | Simplified report of the FHNN arm
- User request: a simplified report in simple technical English (ASD-STE100 style), one summary page, in the wiki. The old pages stay unchanged.
- New page: [[final-project-simplified-report]] (goal, data, code fixes, reference AUCs, validation vs test, the finished Aim 1 sweep, what remains, open decisions). Aggregate numbers only.
- Sweep facts recorded: 150 S1 settings (fold 1), top 8 + `cfg00` in S2 (45 runs), 195 runs in about 3 hours, 0 failed; S2 means 0.9657–0.9711, top settings tied within SE; proposed `cfg36` (0.9705), not frozen. No test edge scored.
- Updated: [[index]]. Not updated: [[impl-aim1-sweep]], [[impl-overview]], [[final-project-implementation-plan]] result sections (the plan has the new sweep settings; the sweep results are only on the new page).

## [2026-11-25] deliverable | Sweep freeze, Stage A and test comparison
- User decisions: freeze `cfg36` and start Stage A; test it against `cfg00`; show test metrics across epochs; compare train and validation metrics with both settings in one plot.
- Sweep finished (195 runs, 0 failed). Top 5 S2 means within 0.0021 (`cfg116` 0.9711, `cfg36` 0.9705, `cfg00` 0.9698). `freeze` wrote the `fhnn_tuned:` block (`cfg36`).
- Stage A (`cfg36` and `cfg00`, folds 1–5, `--with-test`): all 10 runs reproduce S2. Test ROC-AUC 0.9611 against 0.9569 (paired +0.0041 ± 0.0024 SE, 4 of 5 folds). Test AP 0.9590 against 0.9556 (+0.0034 ± 0.0025). Train–validation ROC-AUC gap +0.021 and +0.019.
- Problem: the first launch of folds 2–5 failed because 10 simultaneous `conda run` commands collided on conda temp files. Relaunched with the env `python.exe` and the DLL folders on `PATH`, 4 at a time.
- New scripts in `project/yash_analysis/scripts/`: `plot_sweep_cfg_curves.py`, `aim1_stageA_compare.py`, `aim1_stageA_train_val.py`. Extended `run_sweep.py` (statistics, CSV files).
- Updated: [[final-project-implementation-plan]] (sweep result, Stage A result), [[final-project-simplified-report]], [[impl-aim1-sweep]], [[impl-overview]], [[impl-pending]], [[impl-learning-curves]].
- Open: `aim1_eval.py` not written; early-stopping score (AUC alone or mean of AUC and AP); shared sweep protocol; baselines in the report.

## [2026-11-25] deliverable | aim1_eval.py: pooled test scores with bootstrap CIs
- New `project/yash_analysis/scripts/aim1_eval.py` (fix 9). It scores the stored test pairs of all 257 graphs with `cfg36`, `cfg00`, the group template, CN and AA. It gives mean-over-graph ROC-AUC and AP with 2000 graph-bootstrap and subject-bootstrap resamples, paired differences, and subsets all / VCI / MCI / cohort × site. The recomputed fold means match `result.json` exactly.
- Test ROC-AUC [95% CI]: `cfg36` 0.9609 [0.9569, 0.9648], `cfg00` 0.9568, template 0.9922, AA 0.9183, CN 0.9171. `cfg36` − `cfg00` +0.0041 [0.0008, 0.0073]. `cfg36` − template −0.0313. The FHNN beats CN and AA but not the group template.
- Output in `results/aim1/`: `aim1_fhnn_scores.csv` (team-wide format, no subject key), `aim1_other_scores.csv`, `aim1_fhnn_summary.csv`, `aim1_paired_differences.csv`, `aim1_eval_per_graph.csv`, `aim1_eval_per_fold.csv`, `aim1_eval_check.csv`.
- New page: [[impl-aim1-eval]]. Updated: [[final-project-implementation-plan]], [[final-project-simplified-report]], [[impl-overview]], [[impl-pending]], [[index]].
- Open: send `aim1_fhnn_scores.csv` to the team (Dec 1); early-stopping score; shared sweep protocol; baselines in the report; start FHNN+ (AR7, AR6) and Aim 2.

## [2026-11-25] decision | Aim 2 primary model changed to M3
- User decision, before any Aim 2 embedding or result: the FHNN primary model is **M3** (product-distance geodesic Laplacian-kernel SVM). Priority order M3 → M1 (radii + RF) → M4 (tangent + L2-LR) → M2 (radii + RBF-SVM). The IDs M1–M4 are unchanged.
- Deviation from [[final-project-study-design]] (H2 named radii + RF). Log it in the report. Holm over the 4 models does not depend on the order. Radii + RF stays in the team Table 2.
- Updated: `config/study_config.yaml` (`aim2.models`, `aim2.primary`), [[final-project-implementation-plan]], [[final-project-study-design]], [[impl-pending]].

## [2026-11-26] deliverable | Aim 2: embeddings and two classification tasks
- User decisions: task 1 = the 1-month class (current); task 2 = regression of the 6-month MoCA score, cut at 26, then accuracy. Rejected for the change target: "better against worse" (48% within ±1 point) and "crossed 26" (12 against 40).
- New `aim2_embed.py`: 71 full visit-1 graphs × 5 frozen `cfg36` encoders. Checks passed (constraint at most 3.1e-5, no test subject seen by its encoder, radius profiles correlate at 0.86 between encoders).
- New `aim2_classify.py` (M3, M1, M4, M2, inner CV, 1000 within-site permutations, Holm within a task). With 24 workers one run stopped (`TerminatedWorkerError`). 12 workers worked.
- Task `current` (71): no model beats chance (M3 0.560, p = 0.197).
- Task `moca6m` (52): M4 0.681 (p = 0.012, Holm 0.048), M1 0.653 (p = 0.035, Holm 0.105), M3 0.458, M2 0.517. Reference "1-month MoCA, linear regression" 0.806. R² ≤ 0.01 for all models. M3 and M2 shrink their predictions to the mean.
- New page: [[impl-aim2]]. Updated: [[final-project-implementation-plan]], [[final-project-simplified-report]], [[impl-overview]], [[impl-pending]], [[index]].
- Open: task 1 on the 52-subject subset; brain + 1-month MoCA; direct 6-month classification; Fig. B and C.

## [2026-11-26] maintenance | Aim 2 tables: sensitivity, specificity, accuracy, F1
- User request: add sensitivity, specificity, accuracy and F1 to the Aim 2 tables. Computed from the saved confusion matrices (no rerun). Impaired = positive class.
- `aim2_classify.py` now writes `sensitivity`, `specificity` and `f1_impaired`. The two existing summary CSVs got the same columns.
- Updated: [[impl-aim2]], [[final-project-simplified-report]], [[final-project-implementation-plan]].

## [2026-11-26] maintenance | Aim 1 threshold metrics
- User request: add sensitivity, specificity, accuracy and F1 for the Aim 1 link prediction.
- New `scripts/aim1_threshold_metrics.py`. It reads the saved pair scores and does not score the test edges again. Threshold 0.5 (FHNN probability; template fraction). CN and AA have no natural threshold, so they are not included. Mean over graphs, 2000 graph bootstraps.
- All graphs: `cfg36` sensitivity 0.744, specificity 0.966, accuracy 0.855, F1 0.832. `cfg00` 0.725, 0.961, 0.843, 0.817. Template 0.766, 0.996, 0.881, 0.862.
- Updated: [[impl-aim1-eval]], [[final-project-simplified-report]], [[final-project-implementation-plan]].

## [2026-11-26] maintenance | Aim 2 task moca6m: metrics with 95% CIs
- User request: sensitivity, specificity, accuracy and F1 for task 2 (6-month score prediction), as for Aim 1.
- New `scripts/aim2_threshold_metrics.py`: reads the saved out-of-fold predictions (no refit), adds precision and 95% CIs from 2000 class-stratified subject bootstraps. It reproduces the balanced-accuracy CIs of `aim2_classify.py` exactly.
- M4: sensitivity 0.50 [0.25, 0.75], specificity 0.86 [0.75, 0.97], accuracy 0.75 [0.64, 0.87], F1 0.55 [0.32, 0.76]. Reference 1-month MoCA regression: 0.75 [0.50, 0.94], 0.86, 0.83, 0.73. The CIs overlap on every metric.
- Updated: [[impl-aim2]], [[final-project-simplified-report]], [[final-project-implementation-plan]].

## [2026-11-26] maintenance | Aim 2 metric impairment_accuracy
- User definition: correct when the predicted and true 6-month MoCA are both ≥ 26 or both < 26 (a prediction of exactly 26 = normal). Task `moca6m` only. Added to `aim2_threshold_metrics.py` with a 95% CI.
- Results: M3 0.654, M1 0.692, M4 0.654 (0.750 with the 25.5 cut; 7 predictions lie in [25.5, 26)), M2 0.692. References 0.769. All-normal rule 0.692.
- Updated: [[impl-aim2]], [[final-project-simplified-report]], [[final-project-implementation-plan]].

## [2026-11-26] maintenance | Wiki check after the Aim 2 questions
- Added to [[impl-aim2]]: a "Cross-validation" section (nested 5 × 3 CV by subject, fold sizes for both tasks, limits), a "Reference rows" section (carry forward, linear regression on the 1-month MoCA), and the helper `aim2_threshold_metrics.py`.
- Added to [[final-project-simplified-report]]: "How the models are tested" and "Reference rows".
- Added to [[impl-overview]]: the scripts `aim1_threshold_metrics.py` and `aim2_threshold_metrics.py`.

## [2026-11-27] deliverable | Aim 2 exhaustive tuning, nested check, theta band
- User decision (2026-11-26): ignore the risk of overfitting; tune M4 → M1 → M2 → M3 exhaustively; 5-fold CV is enough. New `scripts/aim2_tune.py` (18,982 settings for both tasks, about 40 min with 12 workers).
- Optimistic best balanced accuracy: `current` M4 0.650, M2 0.650, M1 0.633, M3 0.616. `moca6m` M3 0.781 (AUC 0.83, but predicted scores −34 to 87), M2 0.729, M1 0.694, M4 0.684. Grid medians 0.50.
- Nested check (`--nested`, found on disk): `current` M4 0.475, M2 0.447, M3 0.506; `moca6m` M4 0.573, M2 0.635, M3 0.622. M1 nested not run for alpha. Most of the tuning gain is selection bias.
- Theta band run (found on disk, 2026-11-26 01:16–06:00, no earlier log entry): sweep winner `cfg97` (S2 0.9692), pooled test ROC-AUC 0.9661 against `cfg00` 0.9571 and template 0.9910. Aim 2 at chance, pre-specified and nested.
- New pages: [[impl-aim2-tune]], [[impl-theta-band]]. Updated: [[impl-aim2]], [[impl-overview]], [[impl-pending]], [[final-project-implementation-plan]], [[final-project-simplified-report]], [[index]].
- Open: nested M1 for alpha; valid scores for the tuned M3 (clip or limit C); the earlier Aim 2 checks; Fig. B and C.

## [2026-11-27] maintenance | Results moved to wiki/results/
- User request: move the results to a new folder `results/`, split by aim and band.
- New folder `wiki/results/` with [[results-overview]] (hub, headline numbers), [[results-aim1-alpha]], [[results-aim1-theta]], [[results-aim2-alpha]], [[results-aim2-theta]]. New page type `results`.
- The result sections were moved without change from [[impl-run0-reference]], [[impl-reference-auc]], [[impl-aim1-sweep]], [[impl-aim1-eval]], [[impl-aim2]], [[impl-aim2-tune]] and [[impl-theta-band]]. Each of those pages now has a link in place of the moved section. The Stage A results were copied from [[final-project-implementation-plan]].
- Not moved: the dataset facts in [[impl-step0-dataset]], the subject flow in [[impl-labels]], and the checks in [[impl-environment]] and [[impl-aim1-training]]. These are data and code checks, not aim results. The plan and [[final-project-simplified-report]] keep their short summaries, now with links to the results pages.
- Updated: `CLAUDE.md` (layout, page types), [[index]], [[impl-overview]].

## [2026-11-27] maintenance | Same analyses and same page structure for alpha and theta
- User requests: the same analyses for both bands, the union of the metrics, and the same structure for the result pages.
- New metrics in the code: ROC-AUC of a continuous score with a 95% CI, PPV and NPV, for every Aim 2 estimate (pre-specified, nested, grid best). `aim2_classify.py` and `aim2_tune.py` save `score_<model>`. `aim2_threshold_metrics.py` covers all three estimates. New `aim2_tune.py` options `--reuse-grid` and `--reuse-choices` refit the saved choices without a new search.
- Rerun of both bands, both tasks: every earlier metric and permutation p reproduced exactly. Only the alpha `current` AUC of grid best and nested moved, by at most 0.0008 (elastic net with the `saga` solver, no fixed seed).
- New theta analyses: Run 0 (`run0_original_reference.py --step1 rerun --band Theta`: the working copy's step1 reads `band[1]`; val ROC 0.964, test ROC 0.948, not held-out), Stage A test and train–validation figures, Aim 1 threshold metrics, `aim2_threshold_metrics` for `current`. New alpha items: `current` metric table, `sweep_cfg00_S2_curves.png`, the radius-profile agreement of the encoders (mean 0.86; theta 0.96). Alpha nested M1 is running.
- New AUC findings: Aim 2 `current` AUC 0.43–0.59 (alpha) and 0.39–0.53 (theta), every CI contains 0.50. `moca6m` alpha M4 AUC 0.69 [0.52, 0.85]; theta AUCs all contain 0.50. 1-month MoCA references 0.84–0.86.
- Rewrote [[results-aim2-alpha]] and [[results-aim2-theta]] with the same six sections and tables (tables generated from the result files). Rewrote [[results-aim1-theta]] in the section order of [[results-aim1-alpha]]. Updated [[results-aim1-alpha]] (site line), [[results-overview]], [[impl-aim2]], [[impl-aim2-tune]], [[impl-theta-band]], [[impl-run0-reference]], [[impl-learning-curves]], [[impl-aim1-eval]], [[impl-pending]].
- Open: add alpha nested M1 when the run finishes.

## [2026-11-27] ingest | Prior-work papers: Baker 2024 and Ramirez 2025 (deep re-read), Xu 2021 and Yu 2015 (new)
- User request: ingest the papers added to `raw/`, and read Ramirez 2025 and Baker 2024 with special care.
- `raw/` now holds byte-identical copies (MD5 checked) of the Baker and Ramirez PDFs from `project/`. Their conversions from 2026-11-16 were reused. New conversions: `raw/md/xu-2021-graph-gaussian-embedding-ad.md`, `raw/md/yu-2015-small-world-svci-meg.md` (the file name says "meg", but the paper is fMRI).
- Full text read. Tables and figures read from rendered pages (pypdfium2): Baker Tables I–II and Figs. 1, 4–6; Ramirez Tables I–II and Figs. 4–5; Xu Table I and Figs. 2–3 and Table II.
- Rewrote [[baker-2024-hyperbolic-meg-scd]]: full link-prediction table, classification values (radii AUC 0.77 vs PLV 0.68), ANCOVA table, correlations, internal inconsistencies. **Corrections:** the radii *do* beat PLV on AUC (the old page said no). Baker's 8 subnetworks cover only **68 of 90** AAL ROIs (22 "No Network"). New: both scans of one subject stay in one CV fold. The FDR p values do not follow the order of F.
- Rewrote [[ramirez-2025-fhnn-aging]]: Table I age decades, full model and training settings, slope results (18 of 22 significant), Table II MAE values. **Corrections:** the link-prediction split is 70/20/10 over the 587 graphs (the old page said 70/30). The age regression text says 70/30, so the paper conflicts with itself. 0.360 is stated as the top-5% cut, so it is not a conflict. Radius beats degree centrality by only 0.46–0.92 MAE, with no CIs.
- New [[xu-2021-mg2g-meg-ad]]: MG2G Gaussian embeddings, NC 53 / sMCI 48 / pMCI 28, mean accuracy over 10 classifiers (61/79/78/82%), node2vec baseline, GCI regions. Own check: the Table I t and p values do not match the means and SDs (age t ≈ 4.8, not 0.78).
- New [[yu-2015-svci-fmri-small-world]]: fMRI graph metrics in subcortical VCI, 23 vs 20, AAL-90. Controls' mean MoCA is 24.65, below the project's cut of 26.
- Updated: [[hyperbolic-neural-networks]] (lineage table), [[link-prediction]] (prior results, splits), [[brain-network-graph-metrics]] (new section on VCI and on radius vs graph measures), [[meg-functional-connectivity]] (Baker's 68-ROI map, new table comparing the three MEG pipelines), [[index]], [[timeline]], [[people]], `CLAUDE.md`.
- Open for the project: get Baker's AAL → subnetwork map from its Supplementary Material and decide how to treat the 22 unassigned ROIs before the subnetwork-radius features are used.

## [2026-11-27] maintenance | Alpha nested M1 added
- The background rerun finished with no failure. Alpha nested M1: `current` BA 0.519 [0.414, 0.622], AUC 0.568; `moca6m` BA 0.618 [0.497, 0.750], AUC 0.684 [0.509, 0.837], R² 0.07. The other nested rows did not change.
- Both bands now have the same models in every table. Rebuilt [[results-aim2-alpha]] (notes: drop ranges, nested AUC range, M1 regression). Updated [[results-overview]], [[impl-aim2]], [[impl-aim2-tune]], [[impl-pending]].

## [2026-11-27] ingest | Baker 2024 Supplementary Material: subnetwork definitions
- User request: read `raw/Baker et al. - 2024 - Supplementary.pdf` and make a page for the subnetwork definitions. Converted to `raw/md/baker-2024-supplementary.md`. The two columns mix in the text, so the page was read from a rendered image. Baker main-paper pp. 3, 4, 7, 8 were rendered again to check the main-text counts and the "No Network" label.
- New [[functional-subnetwork-definitions]]: assignment method (inclusion score, r = 1.5 cm, t = 0.3, overlap allowed), map by subnetwork and by AAL region, a Python dict, problems, other groupings in the wiki, options for the project readout.
- **Correction to the entry above:** the subnetworks can share regions. 68 is the sum of memberships. Distinct ROIs in a subnetwork: **52**. Unassigned: **38**, not 22. 8 regions per hemisphere are in two or more subnetworks (Angular in three). The supplement names 6 SN regions (12 ROIs), but the main text says 10.
- Updated: [[baker-2024-hyperbolic-meg-scd]] (subnetwork section, raw files, project notes), [[meg-functional-connectivity]], [[hyperbolic-neural-networks]], [[final-project-implementation-plan]] (feature F4), [[index]], `CLAUDE.md`.
- Open: check whether the VCI pipeline used Baker's map (`fhnn_vci_public/utils/constants_utils.py` not checked for an AAL map), settle the SN count, and check the AAL index order of the VCI matrices.

## [2026-11-27] maintenance | Aim 2 page generator moved into the project
- `scripts/aim2_wiki_tables.py` (tables from the result files), `scripts/aim2_wiki_build.py` (fills the template slots, writes the wiki page) and `scripts/wiki_templates/results-aim2-{alpha,theta}.md`. A rebuild with the moved scripts gave byte-identical pages.
- The notes of [[results-aim2-alpha]] and [[results-aim2-theta]] now live in the templates; edit them there. Updated [[impl-aim2]], [[impl-overview]].

## [2026-11-27] lint | Wiki check after the band alignment
- Both Aim 2 result pages match a fresh rebuild from the result files.
- Fixed stale text: alpha nested M1 "not run" and the nested ranges in [[final-project-simplified-report]] (also added AUC columns and the new theta analyses), [[final-project-implementation-plan]], [[impl-overview]]; updated the result-page entries in [[index]].
- Open (older, not from this work): the example link in this log, and three escaped table links on [[diffusion-and-flow-models]].

## [2026-11-27] lint | Code review of the FHNN arm, fixes and wiki update
- User request: check all the code, then fix every finding and update the wiki. Three reviewers read the 21 scripts of `project/yash_analysis/` (Aim 1 core, Aim 1 sweep and evaluation, Aim 2). They recomputed the reported numbers from the result files. **No bug changed a reported number, and no data leak was found.**
- Method notes, now in the wiki: (1) the sweep ranking puts the ROC-AUC in fixed 0.002 bins and sorts by AP inside a bin, in S1 too. The S1 top 8 differ from the plan's rule (alpha `cfg97` out, `cfg01` in; theta `cfg37` in, `cfg69` out), and the winners do not change. (2) The Aim 1 test ROC-AUC is the mean over 257 graphs, not one AUC over all pairs (all pairs: alpha 0.9610, theta 0.9642). The plan sentence about visits was wrong. (3) The M3 Gauss kernel is not positive semi-definite. The grid-best M3 uses it in 3 of 4 cases. (4) Seen and unseen subjects in the Aim 2 outer folds.
- Code fixes (no rerun of any model): `aim1_train_fold.py` takes its defaults from `fhnn_tuned_<band>` with `--band`; `fold_graphs()` stops on a subject with no fold; `step0_build_dataset.py` stops on a count mismatch; atomic sweep lock that deletes only its own file; `result.json` records the thread count; `aim1_stageA_run.py` threads default and its own check file `stageA_run_repro_check.csv`; `aim2_tune.py` keeps the other models in the `<task>_best*` files, saves `true_moca_6m`, and fixes `random_state` for `liblinear`/`saga`; `aim2_threshold_metrics.py` takes the 6-month score from `labels.csv`; `.gitignore` covers the Aim 1 score files and all prediction files; config comments and docstrings.
- Checks: the trainer defaults match `fhnn_tuned` and `fhnn_tuned_theta`; folds 1–5 load; the lock tests pass; `aim2_tune.py --reuse-grid --models M3` on a copy kept the other models with no value change; `aim2_threshold_metrics.py` rerun for both bands and tasks changed no value and filled the empty `impairment_accuracy` of the `nested` and `grid best` rows.
- Updated: [[results-overview]], [[results-aim1-alpha]], [[results-aim1-theta]], [[results-aim2-alpha]] and [[results-aim2-theta]] (rebuilt from the templates), [[impl-aim1-sweep]], [[impl-aim1-eval]], [[impl-aim1-training]], [[impl-step0-dataset]], [[impl-aim2]], [[impl-aim2-tune]], [[impl-theta-band]], [[impl-overview]], [[final-project-implementation-plan]], [[final-project-simplified-report]], [[index]].

## [2026-11-27] analysis | Aim 2 with subnetwork features only
- User request: predict the 1-month and 6-month MoCA from Baker's subnetworks only, for alpha and theta.
- Checked: the VCI `roi_labels.txt` is the AAL1 order (left/right alternating); all 26 region names match; 52 ROIs; the FHNN code has no AAL map of its own. SN uses the supplement's 12 ROIs (open discrepancy with the main text).
- New `src/subnetworks.py` and `aim2_classify.py --features {subnet_means, subnet_regions}` (default `all` unchanged). Pre-specified protocol, 1000 within-site permutations, both bands, both tasks.
- Results: alpha `moca6m` M4 on the 52 subnetwork ROIs BA 0.729 [0.59, 0.86], AUC 0.76, Holm p 0.016 (90 ROIs: 0.681, Holm 0.048); with all 24 alpha tests (Bonferroni) about 0.10. Alpha `current` and all of theta at chance. The 8 subnetwork means do not reproduce the 52-ROI result.
- New page [[results-aim2-subnetworks]] (built by `scripts/aim2_subnet_wiki_build.py` from `scripts/wiki_templates/results-aim2-subnetworks.md`). Updated [[results-overview]], [[impl-aim2]], [[functional-subnetwork-definitions]], [[index]].

## [2026-11-27] maintenance | Subnetwork results in the wiki
- [[results-aim2-subnetworks]]: added "How to read this page" (BA, sensitivity, specificity, AUC, permutation and Holm p, MAE, R²).
- [[results-aim2-alpha]] and [[results-aim2-theta]]: a pointer to the subnetwork results in "Meaning" and a Related link (edited in `scripts/wiki_templates/`, pages rebuilt).
- [[final-project-simplified-report]]: new section "Subnetwork features only". [[final-project-implementation-plan]]: subnetwork results after the theta block; feature F4 marked as run. [[final-project]]: Approach 2 points to the re-run.

## [2026-11-27] maintenance | Workspace moved into the team repository (VCI_FHNN)
- User request: make `comp576-final-project/VCI_FHNN/` the one working folder, with a one-click run.
- Moved: `project/yash_analysis/*` → `VCI_FHNN/`; `project/fhnn_vci_public/` → `VCI_FHNN/fhnn_vci_public/`; `project/PLV mats/` → `VCI_FHNN/data/PLV mats/`; the whole wiki → `VCI_FHNN/deep_learning_wiki/`; the other `project/` files (team README, Final Project Examples, paper PDFs) → `raw/project/` (replaces the shortcut `raw/project.lnk`).
- Code: `src/fhnn_data.py` and `run0_original_reference.py` find `fhnn_vci_public/` inside `VCI_FHNN/`; `config/study_config.yaml` `plv_root: "data/PLV mats"`; the Aim 2 wiki builders write to `VCI_FHNN/deep_learning_wiki/wiki/results/`; `make_labels.py` reads the REDCap export from `data/PLV mats/VCI/` by default; `aim1_stageA_run.py` now also runs the primary band.
- New: `run_all.py` + `run_all.bat` / `run_all.sh` (one-click, resumable pipeline, 60 steps for alpha and theta), `environment.yml`, new `README.md` and `.gitignore` (data, logs, runs, `fhnn_vci_public/`, `raw/`, subject-level files and large result files stay local).
- Checks in a copy of the workspace: Step 0, labels, reference AUCs, Aim 1 threshold metrics, `aim1_eval.py`, `aim2_embed.py`, `aim2_classify.py --task current`, `aim2_threshold_metrics.py`, the plots and the alpha wiki page all reproduce the saved files byte for byte (only run times and absolute paths differ). Run 0 (`--step1 saved`) reproduces its saved metrics. Stage A (alpha, 3-epoch budget) and `run_sweep.py run --smoke` run without errors. Not re-run: the full sweeps and `aim2_tune.py` (hours).
- Paths in the project pages, [[final-project]], [[fhnn-vci-code]], [[impl-overview]] and `CLAUDE.md` updated. Earlier log entries keep the old paths.

## [2026-11-27] query | Aim 2 exploratory models (PLV features, other classifiers)
- User request: try more types of machine learning analysis to improve the MoCA classification.
- New code: `scripts/aim2_explore.py` (26 models for `current` and `current_reg`, 30 for `moca6m`; within-site permutation with a max-T family-wise p), `scripts/aim2_explore_wiki_build.py`, template `scripts/wiki_templates/results-aim2-explore.md`. New task `current_reg` (regress the 1-month score, cut at 25.5).
- Results: task `current`: PLV summaries beat the FHNN embeddings (best `graph_alpha` + RF BA 0.634, AUC 0.680; FHNN anchors 0.47–0.51). Task `moca6m`: no brain-only model beats M4 (best 0.608). 1-month MoCA + brain (residual ridge): BA 0.79, AUC 0.85, against 0.806 / 0.843 for the 1-month MoCA alone. Max-T p values pending (200 shuffles for each task, running).
- Check: the pre-specified M4 `moca6m` result depends on the ridge grid. Fixed alpha 0.1–100: BA 0.66–0.68; grid with alpha 10³ and 10⁴: inner CV picks the large alpha and BA falls to 0.50.
- New pages [[results-aim2-explore]], [[impl-aim2-explore]]. Updated [[results-overview]], [[impl-overview]], [[final-project-simplified-report]], [[index]].

## [2026-11-28] query | Aim 2 exploratory models: families new and extra, final max-T
- User requests: try classifiers not used before; a `/loop` model search (at least 15 model types for `current_reg` and `moca6m`); update the wiki with all the results.
- New code: families `new` (`slda`, `pls`, `mdm`, `gp`, `et`, `hgb`, `l1`, `knn`, `gnb`) and `extra` (`enet`, `kridge`, `bayes`, `huber`, `mlp`, `quant`; regression only) in `scripts/aim2_explore.py`. `scripts/aim2_explore_wiki_build.py` now joins the null files of all families for one max-T p for each task, and adds a model-type table for each task. `/loop` outputs: `results/aim2/explore/loop_ledger.csv`, `loop_summary.md`.
- Totals: `current` 51 models (16 types), `current_reg` 59 (19 types), `moca6m` 63 (20 types), 200 within-site shuffles for each family.
- Results: no brain-only model passes max-T in any task. Lowest max-T p: `current_reg` `graph_alpha` + extra trees (BA 0.679, AUC 0.689, p 0.080); `current` `graph_alpha` + gradient boosting (BA 0.702, AUC 0.704, p 0.10); `moca6m` 0.29. R² ≤ 0.11 (1-month score) and ≤ 0.05 (6-month score). The best brain-only `moca6m` MAE is 2.62, against 2.12 for the 1-month MoCA alone. The max-T p values that were pending in the entry of 2026-11-27 are now in the pages.
- Rebuilt [[results-aim2-explore]]. Updated [[impl-aim2-explore]], [[results-overview]], [[impl-overview]], [[final-project-simplified-report]], [[index]].

## [2026-11-29] query | Aim 2 best models: all metrics and bar chart
- User requests: the best results for the 1-month and 6-month class with sensitivity, specificity, BA, F1 and ROC-AUC; a bar chart with a short description of each model.
- New code: `scripts/plot_aim2_best_bars.py` → `figures/aim2_best_results_bars.png` and `.pdf`. It reads the summary files only. Colors: a categorical palette that passed a color-blindness check.
- New section "Best models with all metrics" in [[results-aim2-explore]] (template `scripts/wiki_templates/results-aim2-explore.md`, page rebuilt): 7 models, aggregate values only. Best 1-month: `graph_alpha` + gradient boosting (BA 0.702, sens 0.690, spec 0.714, F1 0.656, AUC 0.704, max-T p 0.104). Best brain-only 6-month: M4 (BA 0.681, F1 0.552, AUC 0.691, Holm p 0.048) and `fhnn_tan` + Bayesian ridge (BA 0.674, F1 0.556, AUC 0.719, max-T p 0.289). 1-month MoCA alone: BA 0.806, F1 0.727, AUC 0.843.
- Updated [[impl-aim2-explore]] (§ Figure), [[impl-overview]], [[results-overview]], [[final-project-simplified-report]].

## [2026-11-29] query | Aim 2 `/loop` model search documented
- User request: add the details of the `/loop` model search to the wiki.
- New section "`/loop` model search (2026-11-27)" in [[impl-aim2-explore]]: goal (at least 15 model types for `current_reg` and `moca6m`), the rules given to the loop, the ledger columns, the steps of each run, a timeline from the session transcript, the result and notes.
- Correction to the earlier answer: the family `new` jobs were queued 8 minutes before the loop started. The loop waited for them and recorded them. It did not start them. The loop added and started family `extra`.
- [[results-aim2-explore]] (template, page rebuilt): the introduction says which families came from the loop and links to the new section.

## [2026-11-29] query | Aim 2 tabular foundation models (TFMs)
- User requests: a literature search for tabular foundation models; then one agent for each model to download the code and test it on the MoCA scores; one wiki page for each model, compared with the current results.
- Models (official code and weights only, local inference, no cloud API): TabPFN v2, TabICL v2, Mitra (AutoGluon), TabDPT 1.3, LimiX-16M, Google TabFM 1.0 (2 ensemble members instead of 32).
- New code: `scripts/aim2_tfm.py` (harness with the protocol of `aim2_explore.py`: same subjects, folds, cut, metrics, permutation seeds; feature sets `subnet_alpha`, `subnet_ab`, `graph_alpha`, `fhnn_tan`, `pca20_edges_alpha`), `scripts/tfm_models/<model>.py` (one adapter for each model), `scripts/aim2_tfm_wiki_build.py` (pages). A ridge check adapter on `fhnn_tan` gave the FHNN M4 values. One conda env for each model; detached runners so that a session restart does not stop them.
- New pages: [[results-aim2-tfm]] (hub with computed main findings) and one page for each model. Joint max-T over the explore families and all TFMs, and a brain-only version without the `resid` models.
- Result (aggregate): about the same MAE as the best classical models (best `current_reg` 2.69 TabICL vs 2.71; best `moca6m` 2.59 LimiX vs 2.62; no difference ≥ 0.15). No brain-only row passes max-T. `moca6m` stays far from the 1-month MoCA alone (MAE 2.12).
- All 12 runs (6 models × 2 tasks, 200 shuffles each) ended with no errors (last: TabFM `current_reg`, 6.7 h on 1 worker). The pages were rebuilt with the joint max-T over all six TFMs. TabFM used 2 ensemble members, so it is probably understated.
- Updated [[impl-aim2-explore]] (§ Tabular foundation models), [[index]], [[results-overview]].

## [2026-12-04] query | Final result pages: Aim 1 best models, Aim 2 models above chance
- User request: final pages with all statistics of the Aim 2 models that perform above chance (BA or AUC 95% CI does not include 0.5), and the best models only for Aim 1.
- Method: a scan of every BA/AUC CI in the Aim 2 result tables of the wiki (98 table hits), then the same rule on the full-precision summary CSVs of `results/aim2/` (pre-specified 90 ROIs and subnetwork variants, tune best and nested, explore families `base`/`new`/`extra`, 6 TFMs). The joint max-T p values were computed as in `aim2_explore_wiki_build.py` and `aim2_tfm_wiki_build.py` and match the wiki values. Scratch scripts only; no repo code changed.
- New page [[results-final-aim2-above-chance]]: 65 of 309 brain-only rows have a CI above 0.5 (23 by BA and AUC, 19 BA only, 23 AUC only); 14 of them are optimistic grid-best rows. Only alpha M4, 6-month task, passes a correction (Holm 0.048 on 90 ROIs, 0.016 on 52 subnetwork ROIs). No exploratory or TFM row passes max-T (lowest brain-only 0.100). 3 rows have a CI fully below 0.5. Models with the 1-month MoCA are listed apart.
- New page [[results-final-aim1-best]]: tuned FHNN and group template, both bands, with graph and subject CIs, AP, threshold metrics with CIs, paired differences and settings.
- Updated [[results-overview]], [[index]].

## [2026-12-05] query | Final model chosen and documented: M4, 52 subnetwork ROIs, 6-month MoCA
- User requests: (1) the brain-only 6-month models with the highest F1 and AUC, with 95% CIs; (2) finalise "Pre-specified alpha M4, 52 subnetwork ROIs", make a bar graph and a detailed report that an agent with no context can use to recreate the model, including the Aim 1 encoder; (3) put the report in a new wiki folder.
- (1) F1 and AUC with 2000 class-stratified bootstrap CIs for all 129 brain-only `moca6m` models, from the saved out-of-fold predictions (scratch script; BA and AUC equal the summary CSVs). The top model on both F1 and AUC is M4 on the 52 subnetwork ROIs. Of the 121 unbiased rows, 13 have an AUC CI above 0.5 and 4 have an F1 CI above the chance F1 for their number of impaired calls.
- (2) New code `scripts/aim2_final_model.py` (reads predictions and summaries, refits nothing): all test metrics with CIs (BA, AUC, F1, macro-F1, sensitivity, specificity, PPV, NPV, accuracy, MAE, R², Spearman), chance levels, per-site table, list of the 52 ROIs → `results/aim2/final_model/`; figure `figures/aim2_final_model_bars.png` / `.pdf` (A: final model vs the 1-month MoCA reference with chance lines; B: Aim 1 encoder `cfg36` vs the group template). It asserts that its BA and AUC CIs equal the summary file.
- New finding: all 16 impaired calls and all 10 true positives are at JHU (JHU BA 0.767, AUC 0.792; UTH BA 0.500, AUC 0.531, no impaired call).
- (3) New wiki folder `wiki/final-model/` with [[final-model-report]] and `final-model-bars.png` (the script writes this copy). The draft in `VCI_FHNN/reports/` was moved here (one copy only). Schema layout in `CLAUDE.md` updated.
- Updated [[index]] (new section "Final model"), [[results-overview]], [[results-final-aim2-above-chance]].

## [2026-12-05] query | Final model report: edits and concise copy
- User requests: Obsidian formatting, removal of the 1-month MoCA baseline, a description of the MoCA classifier (model and features), the testing frameworks of both aims written into the report, a concise copy with only the final pipeline, and a highlighted model and features box.
- [[final-model-report]]: Contents links in Obsidian form; inline formulas in LaTeX; the 1-month MoCA reference removed (§ 10.1 column, figure caption, old limitation 5); new section "The MoCA classifier: model and features"; § 9 is now "Testing framework for Aim 1 and Aim 2" (9.1 Aim 1, 9.2 Aim 2, 9.3–9.5 metrics, statistics, per-site); the "Wiki:" links of § 7–9 removed.
- New page [[final-model-report-concise]]: only the final pipeline and model (no sweep, comparison methods or other models), with an Obsidian callout that names the model (M4, ridge regression) and the features (104 FHNN tangent-space features).
- `scripts/aim2_final_model.py`: the 1-month MoCA reference is out of the metrics and of panel A. It also writes `figures/aim2_final_model_bars_concise.png` / `.pdf` and the wiki copy `final-model-bars-concise.png` (panel B without the group template). The metrics did not change.
- Updated [[index]].
