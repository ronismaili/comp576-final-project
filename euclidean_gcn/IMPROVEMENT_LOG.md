# Improvement log: Euclidean GCN

> **In plain English.** We tried to make the flat-space (Euclidean) AI better at two jobs: (1) guessing which brain regions are linked, and (2) telling which stroke patients are cognitively impaired.
> - **Job 1:** the one big gain (+2.5 points out of 100) came from giving the AI the "group average" network as a starting guess. But the result only matches the group average by itself, so the AI is adding nothing we can detect.
>   Several other tweaks (bigger map, dropout, other settings) either did nothing or only worked on one random start and were not confirmed.
> - **Job 2:** nothing predicted impairment better than chance after correcting for the number of things we tried. One alpha-band result looks promising (scores of 59-75 depending on the random start) but is not a finding: same patients each time, picked after the fact from 64 results.
> - Figures and the full explanation in everyday language: [`SUMMARY_PLAIN.md`](SUMMARY_PLAIN.md). Jargon below ("AUC", "Holm p", "BA", "prior", "seed", ...) is defined in its glossary.
>   Quick key: *AUC* = score out of 100 for ranking real links above fake ones; *BA* = balanced accuracy (50 = coin flip); *seed* = random start; *Holm p* = chance-of-luck after correcting for several tests; *prior* = the group average used as a starting guess.

Running record of attempts to improve the Euclidean GCN. Newest entries at the bottom.
Each entry says what was changed, why, how it was run, and what came out, including negative results.

## Ground rules

1. **Only files inside `euclidean_gcn/` are created or edited.** The shared code in `VCI_FHNN/` is imported read-only, exactly as the existing scripts do.
2. **Existing scripts and results are not modified** (`train_fold.py`, `run_gcn_matrix.py`, `RESULTS.md`, `results/*`). The main results stay reproducible.
   All new work goes in new files (prefixed `improve_`) and writes to `runs/improve/` (git-ignored) and `results/improve_*.csv`.
3. **Selection uses validation only.** Configurations are ranked by validation AUC (0.5 x (AUC + AP) is the early-stopping score).
   Test AUC is recorded for every run but is never used to choose a configuration. Same protocol, folds, edge splits, and fixed non-edges as the main results.
4. **Seeds.** Exploration uses seed 0 (one seed). Anything that ends up in a claim is re-run on seeds 0, 1, 2, because the seed SD is about 0.001-0.002 AUC and gains smaller than about 0.003 are not real.
5. **No leakage.** Anything computed from other graphs (for example a group template) uses training subjects only, and is leave-subject-out for the training graphs themselves.
6. **Fair framing.** Changes that give the GCN information the hyperbolic models do not have (for example a group template) are reported as a separate "improved" model,
   not as a replacement for the size-matched control.

## Baseline to beat (from `RESULTS.md`, 3-seed mean, test ROC-AUC)

| Model | Alpha | Theta |
|---|---|---|
| GCN small (hidden 24, dim 3) | 0.969 | 0.970 |
| GCN large (hidden 128, dim 3) | 0.968 | 0.968 |
| Hyperbolic tuned | 0.959 | 0.965 |
| Group template (not a learned model) | 0.992 | 0.991 |

Seed 0, VCI+MCI, hidden 24: test 0.9672 (alpha), 0.9673 (theta); validation 0.9762 (alpha), 0.9722 (theta).
Training AUC is about 0.993 while validation is about 0.975, so there is a generalisation gap, and a gap to the template of about 0.02.

## Plan

| # | Idea | Why | Cost |
|---|---|---|---|
| E0 | Reproduce the seed-0 baseline with the new script | Proves the new code path matches the old one before any change | small |
| E1 | Embedding dimension sweep (3, 8, 16, 32) | Dimension 3 is very tight for 90 nodes | no new code (`train_fold.py --dim`) |
| E2 | Template node features (replace or extend the identity input) | The template reaches 0.99, so cross-subject structure is the main missing information | new script |
| E3 | Hyper-parameter tuning (lr, dropout, weight decay, margin, learn r/t, loss) | The GCN was never tuned | no new code |
| E4 | Template as decoder prior (residual model) | Direct way to combine template and per-graph evidence | new code |
| E5 | Combinations of the plain tweaks found in E1-E3 | Check that the gains stack | no new code |
| E6 | Aim 2 features that suit Euclidean space (rotation-invariant, aligned, PCA) | M1/M4 features are weak in flat space | new script (not started, see "Suggested next steps") |

## Files added (all new, nothing existing edited)

| File | Purpose |
|---|---|
| `scripts/improve_train_fold.py` | `train_fold.py` plus `--feat identity/template/both`. Same protocol; identity mode is the baseline. |
| `scripts/improve_run.py` | Named experiments (`EXPERIMENTS` dict), 5 folds x bands in parallel, resumable. |
| `scripts/improve_summarize.py` | One row per experiment/seed/band into `results/improve_summary.csv`. Ranks by validation AUC. |
| `runs/improve/` | Per-run outputs (git-ignored). |

## Entries

### 2026-12-04, setup and E0 (reproduction check)

- Wrote the three scripts above. `improve_train_fold.py` imports `train_fold.parse_args`, so every existing option works.
- **Template features, leakage control.** Template = fraction of training-fold graphs containing each edge. Only training graphs enter it. A training graph gets a
  leave-subject-out template (its own subject's recordings removed) so the input does not contain its own edges. Validation and test graphs use the full training template.
  Reference: the template used directly as a link score reaches 0.992 on fold 1 alpha, matching `RESULTS.md` (0.992).
- **E0 check (fold 1, alpha, seed 0, hidden 24, VCI+MCI).** New script: val AUC 0.9816, AP 0.9825, test AUC 0.9683, best epoch 129/179.
  Stored main-results run: identical (val 0.9816 / AP 0.9825 / test 0.9683, best epoch 129/179). The new code path reproduces the baseline exactly.
- One run takes about 1.1 min on 4 threads.
- Started Round 1: E0_base, E1 (dim 8/16/32), E2 (template/both features at dim 3 and 16); seed 0, both bands, 5 folds (80 runs).

### Round 1 results (seed 0, 5 folds, VCI+MCI, hidden 24; ranked by validation AUC)

| Experiment | Alpha val | Alpha test | Theta val | Theta test | Note |
|---|---|---|---|---|---|
| E0_base (dim 3, identity) | 0.9762 | 0.9672 | 0.9720 | 0.9673 | reproduces `RESULTS.md` (0.967 / 0.967 at seed 0) |
| E1_dim8 | 0.9777 | 0.9724 | 0.9768 | 0.9721 | +0.005 test in both bands |
| E1_dim16 | 0.9774 | 0.9705 | 0.9767 | 0.9706 | train AUC 0.997 |
| E1_dim32 | 0.9745 | 0.9688 | 0.9734 | 0.9669 | overfits faster (best epoch about 30-50) |
| E2_tmpl_d3 (template only as input) | 0.9667 | 0.9515 | 0.9560 | 0.9512 | worse than baseline |
| E2_tmpl_d16 | 0.9638 | 0.9552 | 0.9571 | 0.9525 | worse than baseline |
| E2_both_d3 (identity + template) | 0.9768 | 0.9674 | 0.9728 | 0.9693 | about the baseline |
| E2_both_d16 | 0.9802 | 0.9745 | 0.9775 | 0.9719 | best alpha; +0.007 / +0.005 test |

Group template on the same pairs: 0.9923 (alpha), 0.9920 (theta).

What this says (seed 0 only, differences below about 0.003 not reliable):
- A larger embedding helps a little up to dimension 8-16, then overfits. Dimension 3 was too tight, which also means the "same dimension as hyperbolic" matching costs the Euclidean model a little.
- The template as the only input is worse: it throws away the per-region identity, and the distance decoder cannot turn smooth frequency rows into a good layout.
- Template features inside the encoder do not close the gap to the template (0.975 vs 0.992). The information is available but the embedding-plus-distance route is a poor way to use it.
- Decision: try the template as a prior in the decoder (E4), where the GCN only has to explain what the template misses. Also tune regularisation (E3), since train AUC (0.997) is far above validation (0.977).

### E4 smoke test (fold 1, alpha, dim 8, seed 0, default lr 0.05)

Decoder: p = sigmoid( logit(Fermi-Dirac(d)) + w * logit(template) + b ), w and b learned (start 1 and 0). Template logit is Laplace-smoothed.
Result: val 0.9937, test 0.9952 vs template alone 0.9920 on the same pairs, but the best epoch is 1 (3 gradient steps), after which validation falls.
So the residual helps immediately and then overfits. Next: lower learning rate and stronger weight decay (Round 2, 12 experiments).
Learned prior weight w = 0.85, bias b = 0.15.

### Round 2 results (seed 0, 5 folds, VCI+MCI; ranked by validation AUC within each group)

Plain GCN tuning around dim 8 (no template information), E1_dim8 as reference (alpha val 0.9777 / test 0.9724; theta 0.9768 / 0.9721):

| Experiment | Alpha val | Alpha test | Theta val | Theta test |
|---|---|---|---|---|
| E3_d8_do5 (dropout 0.5) | 0.9805 | 0.9746 | 0.9725 | 0.9736 |
| E3_d8_bce (BCE loss) | 0.9780 | 0.9756 | 0.9764 | 0.9743 |
| E3_d8_lr02 | 0.9774 | 0.9728 | 0.9763 | 0.9726 |
| E3_d8_wd1e2 | 0.9771 | 0.9719 | 0.9770 | 0.9728 |
| E3_d8_h64 (hidden 64) | 0.9762 | 0.9713 | 0.9759 | 0.9719 |
| E3_d8_learnrt | 0.9738 | 0.9683 | 0.9755 | 0.9694 |

Template as decoder prior (E4), template alone = 0.9923 alpha / 0.9920 theta:

| Experiment | Alpha val | Alpha test | Theta val | Theta test | Mean best epoch (a / t) |
|---|---|---|---|---|---|
| E4_prior_d8 (lr 0.05) | 0.9938 | 0.9931 | 0.9941 | 0.9921 | 1.2 / 1.4 |
| E4_prior_d8_lr01 | 0.9951 | 0.9953 | 0.9940 | 0.9923 | 4.4 / 6.8 |
| **E4_prior_d8_lr003** | **0.9952** | **0.9953** | 0.9953 | 0.9935 | 15 / 19 |
| E4_prior_d8_lr01_wd (wd 0.01) | 0.9951 | 0.9953 | 0.9940 | 0.9922 | 4.4 / 6.8 |
| E4_prior_d3_lr01 | 0.9946 | 0.9942 | 0.9926 | 0.9895 | 3.4 / 9.2 |
| E4_prior_both_d8_lr01 (+ template node features) | 0.9951 | 0.9940 | 0.9957 | 0.9921 | 6 / 6 |

Reading it (seed 0 only):
- The template prior is the biggest single step: +0.025 test AUC over the baseline GCN, and about +0.003 (alpha) / +0.0015 (theta) above the template alone.
  The gain over the template is small, about the size of the seed variation (0.001-0.002), so it must be checked on more seeds before it is claimed.
- A low learning rate (0.003-0.01) fixes the "best epoch 1" overfitting; weight decay 0.01 changes nothing at these short training lengths.
- Dimension 8 beats 3 inside the prior model too (alpha 0.9953 vs 0.9942, theta 0.9935 vs 0.9895).
- Extra template node features on top of the prior add nothing (validation equal, test lower).
- Plain tweaks (dropout 0.5, BCE) each add about +0.002 to +0.003 on top of dim 8; learned r/t and hidden 64 do not help.
- Selection: by validation the winner of the prior family is E4_prior_d8_lr003 (best alpha val; theta val 0.9953 is within 0.0004 of the top, 0.9957, which has twice the parameters),
  so the simpler model is carried forward.
- Caution on framing: the prior model is "template plus a small learned residual". It uses cross-subject information that the hyperbolic models and the
  original GCN do not use, so it is a separate "template-informed" model, not a better control for geometry.

### Round 3: combinations of plain tweaks (seed 0), and seeds 1 and 2 of the prior model and the baseline

Added `scripts/improve_compare.py` (paired per-graph bootstrap, same method as `aim1_compare.py`) and the per-graph template AUC to `test_per_graph.csv`
(seed-0 runs made before this change lack that column; the template does not depend on the seed, so it is read from the seed 1/2 runs).

**Combinations (seed 0).** Combining tweaks did not stack:

| Experiment | Alpha val | Alpha test | Theta val | Theta test |
|---|---|---|---|---|
| E5_both_d16_do5 (template node features, dim 16, dropout 0.5) | 0.9832 | 0.9755 | 0.9760 | 0.9752 |
| E5_both_d16_do5_bce | 0.9765 | 0.9711 | 0.9716 | 0.9733 |
| E5_d8_do5_bce (no template information) | 0.9738 | 0.9686 | 0.9683 | 0.9665 |

Dropout 0.5 and BCE each help alone, but together they under-fit (train AUC 0.986-0.989, validation lower than dim 8 alone). Dropping this direction.

**Prior model on three seeds (E4_prior_d8_lr003 vs E0_base, 257 test graphs, paired, 95% graph-bootstrap CI):**

| Comparison | Alpha | Theta |
|---|---|---|
| E4_prior_d8_lr003 test AUC (3-seed mean) | 0.9944 (seed SD 0.0008) | 0.9930 (0.0007) |
| E0_base test AUC (3-seed mean) | 0.9689 (0.0015) | 0.9698 (0.0024) |
| E4 - E0_base | **+0.0255 [+0.0225, +0.0286]** | **+0.0232 [+0.0203, +0.0263]** |
| E4 - group template (seeds 1, 2 only) | +0.0016 [-0.0001, +0.0041] | +0.0008 [-0.0013, +0.0035] |

## Where things stand (end of Round 3)

1. **Best learned model on Aim 1: template-prior GCN (E4_prior_d8_lr003).** 0.994 / 0.993 test AUC, +0.025 over the baseline GCN, interval far from zero, same on all 3 seeds.
2. **But it is not distinguishable from the group template alone.** The difference to the template is +0.001 to +0.002 with intervals that include 0 (2 seeds). The honest reading:
   the gain over the baseline comes from using cross-subject information, not from a better embedding. The GCN residual adds nothing we can detect.
   This matches the earlier finding that the template beats every learned model; the new model simply inherits it.
3. **[UPDATE, see "A2 log": dropout 0.5 was NOT confirmed on seeds 1 and 2 (about +0.001 alpha, -0.003 theta over 3 seeds). Treat this item as retracted for dropout; BCE and dim 8 alone were not re-run on other seeds.]**
   **Best model that does not use any group information: dimension 8 plus dropout 0.5 or BCE** (seed 0 test about 0.9745-0.9756 vs 0.9672 baseline, about +0.007 to +0.008 in alpha,
   +0.005 to +0.007 in theta). These are single-seed, selected on seed 0, so they need seeds 1 and 2 before any claim. Differences below about 0.003 are inside seed noise.
4. **The dimension-3 matching was costing the Euclidean model about 0.005.** If the project keeps "dimension 3 for both geometries" as a design choice, say so explicitly.
5. **Negative results (keep for the report):** template as the only node input (-0.015); dim 32; learned r/t; hidden 64; weight decay 0.01; combining dropout 0.5 with BCE.

## Suggested next steps

| # | Step | Why |
|---|---|---|
| N1 | Seeds 1 and 2 for the plain winners (E3_d8_do5, E3_d8_bce, E1_dim8) and a paired comparison with `improve_compare.py` | Turns the seed-0 plain gains into a claim, or drops them |
| N2 | Seed 0 for E4 against the template with more seeds (3 total) to tighten the E4 - template interval | Settles whether the residual adds anything |
| N3 | **Aim 2 from the E4 residual embeddings** | The prior removes what is common to all brains, so the embedding encodes only each subject's deviation from the group template. That is the part that could carry clinical signal, and it is the more promising use of this model. |
| N4 | Aim 2 features that suit Euclidean space (rotation-invariant distances, aligned coordinates, PCA before the classifier) | The M1 and M4 features are weak in flat space (norm from an arbitrary origin; coordinates that are only defined up to rotation) |
| N5 | Apply the same tuning (dimension, dropout) to the hyperbolic models, or report the improved GCN as a separate row | Otherwise the geometry comparison is unfair to the hyperbolic models |

Decision needed from the team before N5: whether to present "template-informed" and "tuned" models as separate rows next to the size-matched control.


---

# Aim 2 improvement track

## A2 pre-specification (written BEFORE any improved-encoder Aim 2 result was computed)

**Question.** Does a better Euclidean encoder, or features that suit Euclidean space, give clinical signal that the main-results GCN did not (all BA 0.43-0.62, none significant)?

**What is held fixed (imported unchanged from the hyperbolic pipeline via the existing Euclidean scripts).** Subjects (71 for the 1-month class, 52 for the 6-month score), 5 outer folds (fold k uses encoder k, which never saw a test subject),
inner 3-fold CV and grids, models M1-M4 (M3 distance kernel SVM/SVR, M1 radii random forest, M4 coordinates logistic/ridge, M2 radii RBF SVM/SVR), class-stratified bootstrap CIs,
within-site label permutations of the whole pipeline with the same shuffle seeds, Holm correction over the 4 models. The only things that change are the encoder and the feature arrays handed to that pipeline.

**Encoders (frozen, VCI+MCI-trained, 5 per band, seeds 0, 1, 2).**
- `P` = template-prior GCN (E4_prior_d8_lr003): the embedding is trained to explain only what the group template does not.
- `T` = tuned plain GCN (E3_d8_do5: dim 8, dropout 0.5, no group information): controls for "just a bigger, regularised embedding".
- Reference = the main-results GCN (hidden 128, dim 3), already in `results/aim2_gcn_summary_*`.

**Feature sets (each is written in the same `radii` / `tangent` / `D` format, so M1-M4 run unchanged).**
- `orig`: as in the main analysis. radii = norm of each region embedding; tangent = all coordinates, flattened (90 x dim); D = sum over regions of the Euclidean distance between two subjects' embeddings.
- `inv` (Euclidean-suited, rotation- and translation-invariant or reference-centred):
  - radii = distance of region i from its mean position over the classification-TRAINING subjects of that fold (fold != k; no labels, no test subjects). It measures "how far this subject's layout of region i is from the usual layout".
  - tangent = the 4005 pairwise distances between the subject's 90 region embeddings (invariant to rotation and translation of the embedding space).
  - D = Euclidean distance between two subjects' 4005-vectors of pairwise distances.

So there are 4 configurations per band and task: P-orig, P-inv, T-orig, T-inv (x 2 bands x 2 tasks = 16 Holm families of 4 models).

**Status and decision rule (exploratory, not confirmatory).** There are 16 families and no correction across them. The one hyperbolic hit (1 of many tests) did not replicate, so:
a result is called a *hint* only if (1) Holm p < 0.05 inside its family, and (2) the same model on seed-1 and seed-2 encoders has BA >= 0.55, and (3) it is not beaten by the 1-month-MoCA reference (BA 0.81, 6-month task).
Anything else is reported as no signal. Screening order: BA and AUC without permutations for all 16 families first (cheap), then permutation tests (reduced count if time is short, stated) for the families reported.
Power note carried over: with 52-71 subjects, BA differences below about 0.1 are not detectable.

**Correction to an earlier assumption.** It was suggested earlier that coordinates are "only defined up to rotation" in M4. That is true across different encoders, but within one fold all subjects go through the same encoder with the same one-hot node inputs, so region i sits in a shared frame for every subject.
The invariant features are therefore not fixing a bug; they test whether a frame-free description generalises better than the frame-dependent one.

## A2 steps

1. Retrain encoders P and T with weights saved (the earlier improvement runs did not save `best_model.pth`). Runs are deterministic, so the new seed-0 runs should reproduce the earlier numbers.
2. `scripts/improve_aim2_embed.py`: embed all Aim 2 subjects (full graph, no hidden edges) with encoder k and write the `orig` and `inv` feature files.
3. `scripts/improve_aim2_classify.py`: copy of `aim2_classify_gcn.py` with the embedding file chosen by name and output files under `improve_aim2_*` (existing file untouched).
4. Screen, then permute, then replicate.


## A2 log

### Encoders retrained with saved weights (60 runs: A2_P and A2_T, seeds 0-2, both bands)

- Seed 0 reproduces the earlier runs exactly (A2_P alpha test 0.9953 / theta 0.9935, A2_T alpha 0.9746 / theta 0.9736), so the new weights are the same models.
- **Correction to Aim 1 (this closes next step N1 for dropout).** The plain tuned encoder A2_T (dim 8, dropout 0.5) does not hold up on other seeds. Test AUC, seeds 0 / 1 / 2:
  alpha 0.9746 / 0.9679 / 0.9711, theta 0.9736 / 0.9647 / 0.9701, against the baseline GCN 0.9672 / 0.9700 / 0.9693 (alpha) and 0.9673 / 0.9721 / 0.9699 (theta).
  Its seed-0 gain (+0.007) was mostly luck of that seed; over three seeds it is about +0.001 (alpha) and -0.003 (theta), i.e. no gain. The plain dimension/dropout gains in the Aim 1 section above should be read as **not confirmed**.
  The template-prior model (A2_P) is stable across seeds (alpha 0.9953 / 0.9937 / 0.9942).

### Embeddings (12 encoder sets x 2 feature sets)

`scripts/improve_aim2_embed.py`: every encoder/band/seed embedded the 71 Aim 2 subjects (full graph); the leakage assertion (a fold-k test subject was never seen by encoder k) passed for all 60 encoders.
Shapes per feature file: radii (5, 71, 90), tangent (5, 71, 720) for orig and (5, 71, 4005) for inv, D (5, 71, 71).

### Screening (balanced accuracy only, no permutations, all 16 families, seeds 0 / 1 / 2)

Pipeline timing: one family without permutations takes 10 s. Balanced accuracy (BA), mean over 3 seeds, 4 models per family:

| Task | Band | Best cells (mean BA over seeds) | Everything else |
|---|---|---|---|
| 1-month class | alpha | A2_T orig M2 0.591, M1 0.587; inv M2 0.561 | 0.43-0.56 |
| 1-month class | theta | none above 0.51 | 0.43-0.51 |
| 6-month | theta | A2_P inv M4 0.569, M1 0.568; A2_T orig M1 0.556 | 0.48-0.54 |
| 6-month | alpha | **A2_P M4: inv 0.669 (0.611 / 0.750 / 0.646), orig 0.661 (0.594 / 0.715 / 0.674)** | A2_T M4 inv 0.595, orig 0.547; all other cells 0.45-0.57 |

Observations (not yet tested for significance):
- Only one cell stands clear of the rest: **alpha, 6-month, M4 on the template-prior encoder**, for both feature sets and on all three seeds (BA 0.59-0.75). Plain encoders give 0.55-0.60 in that cell; the old h128 GCN gave 0.490.
- It is the same cell as the single significant hyperbolic result (alpha, 6-month, M4, BA 0.681, Holm p = 0.048). The two models now agree there, which is notable, but it is also the cell that was picked for the hyperbolic result,
  and with 16 families x 4 models x 2 tasks a high BA somewhere is expected by chance (the 1-month and theta cells show 0.43-0.60 spread around 0.5).
- The 6-month M3 and M2 cells are exactly 0.500 in many runs: the regressor predicts the cohort mean for everyone (everyone "normal"), so BA = 0.5 means "no information", not a bug.
- Decision rule from the pre-specification: a hint needs Holm p < 0.05, BA >= 0.55 on seeds 1 and 2, and must not be beaten by the 1-month-MoCA reference (BA 0.81). The BA condition holds for this cell (seed 1: 0.750 / 0.715, seed 2: 0.646 / 0.674); the p-value condition is being tested next
  (1000 within-site permutations of the whole pipeline, same shuffle seeds as the main analysis, all 16 families at seed 0, so the candidate is not the only one tested).


### Permutation tests, pre-specified analysis (seed 0, all 16 families, 1000 within-site permutations, same shuffle seeds as the main analysis)

**Result: no signal.** 64 model tests (16 families x 4 models):
- Holm-corrected p < 0.05: **0 of 16 families**. Smallest Holm p = 0.080 (A2_T orig M1, alpha, 1-month).
- Raw p < 0.05: 3 of 64; chance alone predicts about 3.2.
- Largest BAs at seed 0: 0.624 (A2_T orig M1, alpha 1-month, raw p 0.020, Holm 0.080), 0.610 (A2_T orig M2, raw p 0.034), 0.585 (A2_T inv M1, raw p 0.038). None survives correction within its family, and with 16 families they would not survive a correction across families either.
- The candidate cell from screening (A2_P, alpha, 6-month, M4) at the primary seed: inv BA 0.611 [0.47, 0.75], raw p 0.096, Holm 0.384; orig BA 0.594 [0.45, 0.73], raw p 0.148, Holm 0.591.
- References (from the main results, same subjects): the 1-month MoCA alone gives BA 0.806 for the 6-month task, far above every brain-based cell.

By the decision rule written before the run (Holm p < 0.05 inside the family at the primary seed, plus BA >= 0.55 on seeds 1 and 2, plus not beaten by the MoCA reference), **nothing qualifies as a hint**.
The rule is not being changed after seeing the data.

### Post-hoc diagnostic (NOT pre-specified): the candidate cell on seeds 1 and 2

Run because the screening BAs on seeds 1 and 2 were high. A2_P, alpha, 6-month, M4, 1000 permutations each:

| Features | Seed | BA [95% CI] | AUC | Raw p | Holm p (its family of 4) |
|---|---|---|---|---|---|
| inv | 0 | 0.611 [0.47, 0.75] | 0.594 | 0.096 | 0.384 |
| inv | 1 | 0.750 [0.62, 0.87] | 0.734 | 0.001 | 0.004 |
| inv | 2 | 0.646 [0.50, 0.78] | 0.691 | 0.045 | 0.180 |
| orig | 0 | 0.594 [0.45, 0.73] | 0.625 | 0.148 | 0.591 |
| orig | 1 | 0.715 [0.58, 0.85] | 0.726 | 0.004 | 0.016 |
| orig | 2 | 0.674 [0.52, 0.81] | 0.719 | 0.025 | 0.100 |

How to read it:
- All six BAs are 0.59-0.75 and the AUCs 0.59-0.73, well above the 0.49 of the old h128 GCN in this cell, and in the range of the one hyperbolic hit (BA 0.681). That pattern is consistent, not a single lucky run.
- Against that: the three seeds use the same 52 subjects, so agreeing across seeds is **not independent replication**. It shows the encoder choice matters, not that the effect would appear in new patients.
- The BA changes by 0.14 between encoder seeds on the same subjects (0.61 to 0.75). A single run's BA, including the hyperbolic 0.681, carries about that much extra noise on top of the +/-0.10 sampling interval.
- The cell was chosen after looking at 64 BAs, and then the best seed was inspected. Seed 1's raw p of 0.001 times 64 screened cells is about 0.06, so it does not clear a correction for that selection. Seed 0 (the pre-specified one) does not clear raw 0.05.
- It is not specific to the template prior: the plain dim-8 encoder A2_T has BA 0.646 / 0.556 / 0.583 (inv M4) in the same cell, against 0.490 for the old dim-3 h128 GCN. A larger-dimension encoder may be what helped, rather than the prior.
- Supported claim: "In alpha, 6-month, ridge on embedding coordinates or pairwise distances gives BA about 0.6-0.7 for dim-8 encoders, which is suggestive and in line with the hyperbolic hit, but it is not significant at the pre-specified seed
  and not independent of the cell-selection step; it needs new data." Unsupported: "Euclidean embeddings predict 6-month impairment", or "the template prior improves clinical prediction".

### Other observations
- The raw-graph reference rows were not rerun (they do not depend on the encoder); see `RESULTS.md` section 3.3.
- The M3 and M2 regression cells often give BA = 0.500 exactly: the model predicts the cohort mean for everyone. That is "no information", not a failure of the code.
- `inv` features did not beat `orig` features overall (best seed-0 cells: inv 0.646, orig 0.624, both unadjusted). Rotation/translation invariance and reference-centring made no systematic difference.

## Status after A2

| Question | Answer |
|---|---|
| Does a better Euclidean encoder (dim 8, template prior) give significant clinical signal? | Not under the pre-specified protocol: 0 of 16 families (Holm), 3 of 64 raw p < 0.05 vs 3.2 expected |
| Do Euclidean-suited features (inv) help? | No systematic difference from orig |
| Is the hyperbolic alpha / 6-month / M4 hit reproduced? | Suggestively (BA 0.59-0.75 across 6 runs) but not significant at the pre-specified seed and not independent across seeds; the old h128 result (0.490) shrinks to a "depends on the encoder" statement |
| Best honest sentence for the report | "Euclidean embeddings show no clinical signal after correction; one alpha-band 6-month cell is suggestive for dim-8 encoders and needs new data" |

## Files added in the A2 track
| File | Purpose |
|---|---|
| `scripts/improve_aim2_embed.py` | Embeds the 71 Aim 2 subjects with encoder k; writes `orig` and `inv` feature files (runs/improve/aim2, git-ignored) |
| `scripts/improve_aim2_classify.py` | Copy of `aim2_classify_gcn.py` with embedding chosen by `--exp --feat`; outputs `results/improve_aim2_<exp>_<band>_s<seed>_<feat>_<task>.csv` (aggregate only) |
| `results/improve_aim2_*.csv` | 16 seed-0 families with 1000 permutations; seeds 1 and 2 screening (no permutations) for all families; seeds 1 and 2 with permutations for the A2_P / alpha / 6-month cell |
| `results/improve_aim2_embed_*.json` | Aggregate embedding checks |

## Suggested next steps (Aim 2)
1. Treat Aim 2 as a null for the Euclidean model in the write-up, and report the 6-month alpha M4 cell as suggestive with the seed table above.
2. If there is time: a dimension control (dim 3, 8, 16 with the same plain recipe) in that single cell, to see whether the dimension rather than the prior explains BA 0.6-0.7.
   Pre-specify it first (one cell, 3 seeds, 1000 permutations) so it is a test and not another search.
3. Compute BA across several encoder seeds for the hyperbolic model in that cell. Its single run of 0.681 sits inside the 0.61-0.75 spread seen here.
4. Report the seed spread of BA (about 0.14 here) next to every Aim 2 number; it is as large as the sampling uncertainty.
