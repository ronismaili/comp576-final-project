---
title: "Final Project: Study Design (Experimental Protocol)"
type: project
sources: [project-readme, fhnn-vci-code, baker-2024-hyperbolic-meg-scd, ramirez-2025-fhnn-aging, fp-rubric-timeline-2026, fp-example-projects]
tags: [final-project, study-design, protocol, link-prediction, classification, small-data, evaluation]
updated: 2026-11-25
---

# Final Project: Study Design

This page turns the submitted proposal ([[final-project-proposal]]) into a protocol the three team members can run without making further decisions mid-experiment. It keeps the proposal's two aims, its four encoders and the team's review decisions: **no baselines** and **no dimension claim**. It adds what the proposal leaves open: **one shared fold structure** that serves both aims without leakage, pre-specified hypotheses and decision rules, and a prioritised schedule for the 6 days to Dec 1 and the 11 days to Dec 6. Anything not written in the proposal is a design choice made here *(proposal)* and can be changed, but **only before the freeze on Day 0**. Controls the team removed from the proposal are kept in §8 as optional, so the reasoning is not lost.

## 1. Questions and hypotheses (pre-specified)

| | Question | Hypothesis | Primary test |
|---|---|---|---|
| **H1** (Aim 1) | Which geometry reconstructs held-out edges best in **unseen subjects**? | FHNN/HGCN > matched GCN-GAE | Paired bootstrap over test graphs of ΔAUC (FHNN − GCN-GAE) |
| **H2** (Aim 2) | Do frozen embeddings carry information about 1-month MoCA? | FHNN radius features classify above chance | Permutation test on balanced accuracy |

Only **H2 for FHNN radii + random forest** is confirmatory. *(Changed 2026-11-25, before any Aim 2 result: the FHNN confirmatory model is now the geodesic Laplacian-kernel SVM on the product distance (M3). Radii + RF is second. See [[final-project-implementation-plan]] § Aim 2.)* Every other encoder × feature × classifier cell is exploratory and is reported with Holm-corrected permutation p-values. Without baselines, the **permutation null is the only reference point** for Aim 2, so it must be in every Aim 2 figure. This framing suits n ≈ 53: a 95% CI on balanced accuracy is about **±0.13** wide (binomial SE ≈ $\sqrt{0.6\cdot0.4/53}\approx0.067$), so **Aim 2 can detect signal but cannot rank encoders** unless they differ by more than about 0.15 ([[small-sample-evaluation]]).

## 2. Data units and accounting
Counts from a format-only listing of `VCI_FHNN/data/PLV mats/` (2026-11-25):

| Cohort | Site | Subjects | Recordings | Role |
|---|---|---|---|---|
| VCI | UTH (Elekta) + JHU (KIT) | 79 | 151 (visits 1/6/12/24 m: 73/41/28/9) | Pretraining (all visits); Aim 2 uses **visit 1 only** |
| MCI | UTH 60 + UTSW 46 | 106 | 106 | Pretraining and Aim 1 testing only; **never in Aim 2** |
| **Total** | 3 sites | **185** | **257** | |

- **Unit of splitting = subject.** All visits of one subject fall in the same fold.
- **Labelled set L** = VCI subjects with a visit-1 recording **and** a 1-month MoCA. **71 subjects** (2026-11-25, from the REDCap export via `make_labels.py`; normal 42, mild 25, severe 4, so the target is binary). The wiki's earlier count of 53 was an earlier processed subset. The proposal says "about 50–70". Six VCI subjects have no visit-1 file, so they are pretraining-only.
- **Day-0 task for the data owner (not done here; the clinical CSV stays out of the wiki):** tabulate class counts for the 3-class target (≥ 26 / 19–25 / ≤ 18) by site. Report only the counts.

## 3. Decision rules fixed before any model runs
1. **Target.** The proposal falls back to binary "if the severe class is too small". Rule proposed here: keep 3 classes if **every class has ≥ 10 subjects** (so that each of 5 test folds holds about 2 of the smallest class). Otherwise use **normal (≥ 26) vs impaired (< 26)**. Decide from the counts alone and write the decision in the config.
2. **Band:** **alpha** (Python index **2** of `band`), the band the original pipeline used. Decision 2026-11-25. Theta (index 1) is the first alternative ([[final-project-implementation-plan]] § Alternatives).
3. **Graph:** zero the diagonal (it holds NaNs), keep each subject's **top 5% of edges** (about 200 of 4005), binarise. This is per subject, so it leaks nothing across folds.
4. **Edge splits inside each graph:** 5% validation, 10% test, each paired with the same number of non-edges. The non-edges are **sampled once with a fixed seed and stored** so that every encoder is scored on the same pairs.
5. **Embedding size:** one value for all encoders. `dim = 3` matches the published FHNN command and gives a Poincaré-disk figure. In the HGCN/FHNN code the hyperbolic `dim` includes the time coordinate, so the intrinsic dimension is 2 *(background; check in `config.py`)*. Every encoder uses the same `dim` flag, and you report parameter counts (`sum(p.numel() …)`). The team dropped the dimension claim, so there is no dimension sweep.
6. **Architecture:** 2 layers, 90 → 24 → dim, one-hot node features, the same dropout, weight decay, gradient clipping and early-stopping patience for FHNN, HGCN and GCN-GAE. Curvature is fixed at $K=-1$ in the primary run. The proposal allows learned curvature for HGCN; that is Tier 3.
7. **Loss margin:** the code default `margin = 2.0` can never be met by a difference of two probabilities. Set **m = 0.5** (the proposal states m < 1).
8. **Seeds:** one seed list, `[0, 1, 2]`. The primary results use seed 0. Seeds 1–2 are the seed-consistency check the proposal's Risks section promises.

All of this goes in **`study_config.yaml` + `splits.csv`**, committed to the GitHub repo on Day 0 (the code, never the data). Anyone who changes a value after Day 0 logs it as a deviation in the report.

## 4. The shared fold structure (the core of the design)
The proposal asks for two things that conflict if done naively: Aim 1 needs **unseen subjects**, and Aim 2 needs every labelled subject classified by an encoder that **never saw it**. Pretraining one encoder on "training subjects" and then cross-validating Aim 2 over all labelled subjects would let the encoder see the graphs of most Aim-2 test subjects. One cross-fitted 5-fold split solves both:

```
185 subjects ──► 5 folds, stratified by cohort × site × MoCA class (labelled)
for k in 1..5:
    pretrain encoder_k on ALL recordings of subjects NOT in fold k   (VCI all visits + MCI)
    Aim 1: score held-out edges of every fold-k graph with encoder_k
    Aim 2: embed labelled subjects with encoder_k
           fit classifier on labelled subjects outside fold k
           predict labelled subjects in fold k
pool out-of-fold predictions → metrics, bootstrap CIs, permutation p
```

Properties:
- Every subject is a test subject exactly once, so Aim 1 is evaluated on all 257 graphs and Aim 2 on all of L.
- Within fold $k$, the training and test subjects are embedded by the **same** encoder, so coordinates are comparable. Across folds they are not, which is fine because the classifier is refit per fold.
- **The encoder never sees labels.** A permutation test therefore only refits the classifier, not the encoder, so 1000 permutations cost seconds.
- Cost: 5 pretrainings per encoder per seed. For 90-node graphs and about 200 training recordings, this runs on a CPU.
- Report Aim 1 separately for **VCI test graphs** and **MCI test graphs**.

**node2vec is the exception.** It learns a free vector per node per graph, so there is no shared encoder to pretrain. It is trained per graph (on the graph with its held-out edges removed), and held-out pairs are scored with the dot product. For Aim 2, use the node-vector norms. For the coordinate features, first rotate each subject's embedding onto the training-fold mean (orthogonal Procrustes) *(proposal)*. Describe it as the transductive, shallow reference.

## 5. Aim 1 protocol: link prediction
**Input:** each fold-$k$ test graph with its 15% held-out edges removed. **Output:** a score for each stored held-out edge and non-edge.

| Method | Type | Role |
|---|---|---|
| FHNN (HyboNet, Lorentz) | Hyperbolic GNN | Main model |
| HGCN (Hyperboloid) | Hyperbolic GNN | Tangent-space variant |
| GCN-GAE (`manifold=Euclidean`) | Euclidean GNN, matched size | **The matched comparison for H1** |
| node2vec | Shallow, per graph | Classical embedding reference |

- **Metrics:** ROC-AUC and average precision, pooled over test graphs. 95% CIs from **2000 bootstrap resamples of whole graphs** (edges within a graph are not independent), as the proposal states.
- **Comparison:** paired bootstrap of ΔAUC on the same graphs and pairs, FHNN vs GCN-GAE (H1). Other pairs are exploratory.
- **Tier 2 diagnostics:** Gromov δ-hyperbolicity of the graphs relative to their diameter (does the data favour hyperbolic space?); ±MCI in pretraining (does the extra cohort help VCI test graphs?).

## 6. Aim 2 protocol: MoCA classification
**Rows:** labelled VCI subjects, visit 1. **Folds:** the same 5 folds as Aim 1, restricted to L.

**Feature sets** (from the proposal; each built from encoder $k$ for fold $k$):

| ID | Features | Size |
|---|---|---|
| E-rad | Radius per region (hyperbolic geodesic radius; vector norm for Euclidean) | 90 |
| E-coord | Coordinates. Hyperbolic ones are first mapped to the tangent space at the origin (log map), then concatenated | 90 × (dim − 1 or dim) |

- **Classifiers for the hyperbolic (FHNN) embeddings** ([[hyperbolic-embedding-classifiers]]): radii → random forest (the confirmatory H2 model) and RBF-SVM, as in the proposal. Coordinates → a **geodesic Laplacian-kernel SVM** on the summed per-region hyperbolic distance, $k(s,t)=\exp(-\lambda\sum_i d_{\mathbb H}(z^{(s)}_i,z^{(t)}_i))$, which is provably positive definite and replaces the proposal's Euclidean RBF on raw Lorentz coordinates. Tangent-space features (`logmap0`) + L2 logistic regression are the secondary coordinate model. State this change in the final report.
- **Classifier settings:** random forest (500 trees, `class_weight="balanced"`, default depth) and RBF-SVM (standardised inside the fold, `class_weight="balanced"`, C ∈ {0.1, 1, 10} chosen by inner 3-fold CV, `gamma="scale"`). Everything that is fitted (scaler, Procrustes template, SVM grid) sits **inside the training fold**.
- **Metrics:** balanced accuracy (primary) and macro-F1 from pooled out-of-fold predictions; the summed confusion matrix; per-fold spread; 95% CI by bootstrapping subjects (stratified by class).
- **Significance:** 1000 label permutations, **shuffled within site**, refitting the classifier only. Chance is the mean of the permutation null (about 1/3 for 3 classes, 1/2 for binary). Holm correction across the exploratory cells.
- **Site** (proposal Risks): the folds are stratified by site, and results are reported per site. Show the class × site counts so readers can judge whether class and site are tangled.
- **Seed consistency** (proposal Risks; Tier 2): rerun seeds 1–2 for FHNN and GCN-GAE. Report the rank correlation of region radii between seeds and the spread in balanced accuracy.

## 7. Sanity checks before trusting any number
- **Overfit a few:** each encoder must reach link-prediction AUC near 1 on its training edges for 5 graphs.
- **Constraint check:** hyperbolic embeddings satisfy $\langle x,x\rangle_{\mathcal L}=1/K$ to within 1e-4. No NaNs (clamp `arcosh`, use float64 when unstable).
- **Shuffled-label run:** Aim 2 with permuted labels must give about chance.
- **Leakage audit:** an assertion in code that no subject ID appears in both the training and test sets of any fold, for both aims.
- **Learning curves** saved for every pretraining run; these become the "what we tried" evidence the rubric rewards.

## 8. Optional controls (removed from the proposal by team decision)
The team decided in review not to use baselines (review comment 2.6) and not to claim a dimension effect (2.5); see [[final-project-proposal]]. They are **not** part of the protocol. They are listed here because a poster reviewer may ask about them, and each costs little if time allows after Dec 6:
- **Group template (Aim 1):** score each edge by its frequency among the training-fold subjects. All graphs share the same 90 nodes, so high AUC could come from learning the average connectome rather than subject-specific structure.
- **Degree features (Aim 2):** the 90 node degrees with the same classifiers, plus the radius–degree correlation. This answers the standing question "is radius just degree?" ([[final-project]]).
- **Raw PLV / majority class / site only (Aim 2):** the usual small-n reference rows (RethinkingBCA, Katsman & Gilbert 2025; [[final-project-literature-search]]).
- **Dimension sweep:** `dim` ∈ {3, 16}, giving a geometry × dimension table.

**Exploratory alternatives (added 2026-11-25):** bands, ciPLV, edge density, encoder settings, more features and classifiers, and MoCA regression. They are chosen by nested selection so the primary result stays confirmatory. Details: [[final-project-implementation-plan]] § Alternatives to test.

## 9. Priorities

| Tier | Content | Needed for |
|---|---|---|
| **1 (must)** | Code fixes (band, threshold, margin, data path); config and splits; 4 encoders × 5 folds, `dim = 3`, seed 0; Aim 1 metrics with graph bootstrap; Aim 2 E-rad with RF and SVM; permutation tests; per-site results | Poster |
| **2 (should)** | E-coord; seeds 1–2; ±MCI pretraining; δ-hyperbolicity | Report |
| **3 (if time)** | Learned curvature (HGCN); other bands; graph augmentation (proposal Risks section); §8 optional controls | Discussion / future work |

## 10. Roles and schedule
The proposal says each member owns one encoder, but there are 3 members and 4 encoders. A suggested split *(adjust as needed)*:

| Member | Encoders | Shared duty |
|---|---|---|
| Yash (knows the data and FHNN code) | **FHNN only** (confirmed 2026-11-25). HGCN owner to be decided, or HGCN dropped | Data export (one array file kept **off GitHub**), code fixes, config freeze, class counts |
| Ron | GCN-GAE (same code base, `manifold=Euclidean`) | Aim 1 harness: stored edge splits, metrics, graph bootstrap |
| Daniel | node2vec (PyG) | Aim 2 harness: feature builders, classifiers, permutation and bootstrap, results table and figures |

| Date | Milestone |
|---|---|
| **Wed Nov 25 (Day 0)** | Fix the code; export data; class counts → target decision; commit `study_config.yaml` + `splits.csv`. **Freeze.** |
| Nov 26–27 | Thanksgiving. Launch fold pretraining in the background; overfit-a-few checks |
| Nov 28–30 | All 4 encoders × 5 folds done; Aim 1 harness scored |
| **Tue Dec 1** | **Aim 1 table and figure frozen** (proposal milestone) |
| Dec 2 | Poster availability form due; Aim 2 features built |
| Dec 3–5 | Aim 2 runs, permutations, per-site results; Tier 2 items as time allows |
| **Sat Dec 6** | **Aim 2 table and figure frozen** (proposal milestone) |
| Dec 7–8 | Poster (upload **Dec 8, 5 pm**) |
| Dec 9 | Gathertown presentation |
| Dec 10–15 | Tier 2/3, report, GitHub Code Availability link, roles paragraph (report due **Dec 15, 11:59 pm**) |

## 11. Outputs to compute
Tags: **[P]** = promised in the proposal text; **[R]** = recommended here to support a proposal claim.

**Aim 1 (link prediction)**

| # | Output | Tag |
|---|---|---|
| A1.1 | Scores for every stored test pair (10% held-out edges + equal non-edges) in every test graph, per encoder | [P] |
| A1.2 | **Table 1:** encoder × {ROC-AUC [95% CI], AP [95% CI]}, CIs from a bootstrap over whole graphs; 4 rows; parameter count per row | [P] |
| A1.3 | ΔAUC FHNN − GCN-GAE (and HGCN − GCN-GAE) with paired-bootstrap CI: the number that tests "hyperbolic performs best" | [R] |
| A1.4 | **Fig. A:** AUC and AP by encoder with CI bars | [R] |
| A1.5 | Seed consistency: rank correlation of region radii across seeds 0–2 | [P] (Risks) |
| A1.6 | Hand-off to Aim 2: frozen encoder(s) and, per labelled subject (visit 1), the 90 × d embedding and 90 radii (norms for Euclidean) | [P] |
| A1.7 | Training and validation curves per run (report: "what we tried") | [R] |

**Aim 2 (MoCA classification)**

| # | Output | Tag |
|---|---|---|
| A2.0 | Class counts (≥ 26 / 19–25 / ≤ 18) by site, and the target decision (3-class or binary), **before any training** | [P] |
| A2.1 | **Table 2:** 4 encoders × 2 feature sets (radii, coordinates) × 2 classifiers (RF, RBF-SVM) = 16 rows → balanced accuracy and macro-F1, mean ± SD over folds/repeats. **FHNN rows (Yash):** radii + RF (primary), radii + RBF-SVM, coordinates + geodesic-kernel SVM, tangent features + L2-LR | [P] |
| A2.2 | Permutation p for each row (Holm across rows) | [P] (Risks) |
| A2.3 | Per-site balanced accuracy for each row | [P] (Risks) |
| A2.4 | **Fig. B:** balanced accuracy by encoder with error bars, chance line and permutation null | [R] |
| A2.5 | Confusion matrix (summed over folds) for the primary model, FHNN radii + RF. **Changed 2026-11-25 (Yash, before any Aim 2 result): the FHNN primary model is now the geodesic-kernel SVM (M3). Priority M3 → radii + RF → tangent + L2-LR → radii + RBF-SVM. Radii + RF stays in Table 2 for the cross-encoder comparison.** | [R] |

**Shared figure:** **Fig. C:** a Poincaré disk beside the Euclidean embedding, coloured by functional subnetwork (group-average, not a single subject). With Figs. A and B this meets the rubric's 3-figure minimum.
- **Interpreting a null result:** "hyperbolic ≈ Euclidean" or "embeddings ≈ chance" are valid findings if they come with CIs. They match Katsman & Gilbert 2025 and RethinkingBCA ([[final-project-literature-search]]).

## Differences from the proposal text
- The proposal pretrains "one encoder per method on graphs from the training subjects". This design pretrains **5 encoders per method (one per fold)**, so that Aim 2 test subjects are unseen too. The aims are the same, with less leakage.
- The proposal says "repeated stratified k-fold". Here there is a single 5-fold cross-fit with subject-bootstrap CIs, because repeating the folds means repeating the pretraining.
- The proposal stratifies "cross-validation by site". Here the folds are stratified by **cohort × site × class**, and permutations are made within site.
- The numeric rule for the binary fallback (≥ 10 per class) and m = 0.5 are choices made here; the proposal states only the principle.

## Related
[[final-project-implementation-plan]] · [[final-project-proposal]] · [[hyperbolic-embedding-classifiers]] · [[final-project]] · [[final-project-deliverables]] · [[final-project-literature-search]] · [[project-readme]] · [[fhnn-vci-code]] · [[link-prediction]] · [[small-sample-evaluation]] · [[hyperbolic-neural-networks]] · [[graph-neural-networks]] · [[transfer-learning]]

## Sources
[[project-readme]] · [[fhnn-vci-code]] · [[baker-2024-hyperbolic-meg-scd]] · [[ramirez-2025-fhnn-aging]] · [[fp-rubric-timeline-2026]] · [[fp-example-projects]]
