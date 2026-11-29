---
title: "Final Project: FHNN Implementation Plan (Aims 1 and 2)"
type: project
sources: [fhnn-vci-code, project-readme, ramirez-2025-fhnn-aging]
tags: [final-project, implementation, fhnn, link-prediction, classification, code]
updated: 2026-11-27
---

# Final Project: FHNN Implementation Plan

> **Code documentation:** how each script works, its files and its results are in the `implementation/` folder, starting at [[impl-overview]]. This page is the plan (what and why).

The code-level plan for Yash's arm of the [[final-project]]: the **FHNN encoder** through both aims of the [[final-project-proposal]]. It follows the protocol in [[final-project-study-design]] (one cross-fitted 5-fold subject split) and the classifier choice in [[hyperbolic-embedding-classifiers]]. For each step it gives the **input data, methods and outputs**, and it names the files and functions in `fhnn_vci_public/` ([[fhnn-vci-code]]) that must change. The code audit below was done on 2026-11-25. The other encoders (GCN-GAE, node2vec, HGCN) can reuse Step 0 and the Aim 1 score format, so all four results merge into one table.

## Code audit: what must change first

| # | Problem in the current code | Where | Fix |
|---|---|---|---|
| 1 | Loads **alpha** (`band[2]`), while the proposal says theta | `step1_ import_plv_matrices.py` | **Decision 2026-11-25: keep alpha as the primary band.** Theta is the first alternative. Step 0 selects the band by name |
| 2 | Reads only the 29 files in `data_matlab/`; `TOTAL_SBJS_VCI = 29` is hard-coded | `step1`, `utils/data_utils.py:41` | Read all 257 files from `VCI_FHNN/data/PLV mats/`; take the count from the manifest |
| 3 | No subject IDs saved (file order from `os.listdir`) | `step1` | Write a manifest: row → coded subject ID, cohort, site, session |
| 4 | One **global** 95th-percentile threshold, so edge density varies per subject | `step1`, `get_adjacency_matrix_vci` | Per-subject top 5% = **200 of 4005 edges** |
| 5 | Graph split is a random **70/20/10 over recordings** (seed 42), so visits of one subject can fall in both train and test | `get_adj_mat_dataset_splits_with_features_and_subj_labels_and_indices_vci` | Read the fold and validation assignment from `splits.csv` |
| 6 | `margin = 2.0` can never be met by a difference of probabilities | `config.py` | `--margin 0.5` |
| 7 | The batch path (hard-coded `use_batch_learning = True`) **skips gradient clipping** and the curvature clamp. `lr_scheduler.step()` runs once per batch **and** once per epoch | `batch_learning_for_index_to_embeddings_dict` | Add `clip_grad_norm_` before `optimizer.step()`; step the scheduler once per epoch |
| 8 | `model.pth` and the saved embedding dicts come from the **last** epoch, not the early-stopping best epoch | end of `train()` | Save `best_state_dict` when validation improves; re-encode everything from it |
| 9 | Test metrics are logged as averages; **per-pair scores are not saved**, so no graph bootstrap is possible | `evaluate_graph_data_dicts_and_get_index_to_embeddings_dict` | New `aim1_eval.py` |
| 10 | `lmath.cdist` ignores `k`; `dist0` omits $\sqrt{k}$ | `manifolds/lmath.py` | Exact for `c = 1.0` (fixed curvature). Keep curvature fixed |
| 11 | **Held-out edges are never scored.** `mask_edges` sets `train_edges` = all edges, and val/test/early stopping score that full set, most of which is in `adj_train`. The logged ROC (≈ 0.95) is not held-out | `mask_edges`, `LPModel.get_edges` | Early stopping: score each validation graph's `val_edges` + `val_edges_false`. Test: `aim1_eval.py` scores `test_edges` + `test_edges_false` |
| 12 | Validation negatives are resampled with `np.random` at every evaluation, so the early-stopping metric moves even with fixed weights | `LPModel.get_edges` | Use the stored, fixed `val_edges_false` |
| 13 | `--c` has no effect for `Lorentz` (k = 1 built in); `step3` hard-codes an `F:\` log path | `manifolds/lorentz.py`, `step3_vci_visualization.py` | Report $K=-1$ as fixed; pass the log directory as an argument |
| 14 | The hidden width 24 is hard-coded, and only the **last** hidden size is replaced. `--num-layers 3` therefore gives 91 → **3** → 24 → 3, a 3-wide bottleneck after the first layer (checked 2026-11-25) | `layers/hyp_layers.py:get_dim_act_curv` (lines 24–28) | New flag `--hidden-dim`; build `dims = [feat_dim] + [hidden_dim] * (num_layers - 1) + [dim]`. Needed for the sweep (hidden width) and for AR1 (3 layers) |
| 15 | Only the margin loss exists, with one negative for each positive; `r` and `t` cannot be learned | `LPModel` (`models/base_models.py`), `utils/eval_utils.py:MarginLoss`, `layers/layers.py:FermiDiracDecoder` | New flags `--loss {margin,bce}`, `--neg-ratio`, `--learn-rt` (make `r` and `t` `nn.Parameter`s). Needed for the sweep |

**Implementation status (2026-11-25).** The fixes are in new code in `VCI_FHNN/`. The original `fhnn_vci_public/` is **not** changed, so Run 0 stays a true reference. `scripts/aim1_train_fold.py` imports the original `LPModel`, `RiemannianAdam` and `process`, and has its own training loop:

| Fix | Where it is applied |
|---|---|
| 4, 5 | Step 0 graphs (top 200 edges for each recording) and `splits.csv` subject folds (`src/fhnn_data.py: fold_graphs`) |
| 6 | `--margin` from the config; the script refuses a margin ≥ 1 |
| 7 | Gradient clipping in every batch (per parameter, as in the original non-batch path); the scheduler steps once per epoch |
| 8 | The best-epoch `state_dict` is kept and saved as `best_model.pth`; final metrics use it |
| 11, 12 | Each graph has a deterministic edge split (`src/fhnn_data.py: split_edges`, seed = edge-split seed + manifest row). Validation scores the stored `val_pos` and fixed `val_neg` of the validation subjects |
| 14 | `--hidden-dim`: the script replaces `layers.hyp_layers.get_dim_act_curv` at run time |
| 15 | `--loss {margin,bce}`, `--neg-ratio`, `--learn-rt` (a decoder with learned `r` and softplus `t`) |
| 9 | Done (2026-11-25): `scripts/aim1_eval.py` ([[impl-aim1-eval]]) |
| 10, 13 | Curvature is fixed at k = 1, where `cdist` and `dist0` are exact |

**Two findings during the work.** (1) `--use-att 1` crashes in the original code (`LorentzAgg` has no `att` module), so it is removed from the sweep and the script refuses it. (2) The original `MarginLoss` applies the hinge to both columns of [p(edge), p(non-edge)]. Column 0 always adds the margin, so the loss is $\tfrac12\,[m + \max(0, m - p_e + p_n)]$. The gradients are not affected.

**Checks (2026-11-25, env `vci-fhnn`).** Overfit check: training-edge AUC 0.986 on 5 graphs. Fold-1 dry run (baseline settings, 60 epochs, 3 threads): 191 training graphs and 20 validation graphs, 2287 parameters (the same as the original), **held-out validation ROC-AUC 0.972** at epoch 55, constraint error 9e-5, **about 1.7 s per epoch**. Folder: `logs/fhnn/checks/dryrun_fold1/`.

What already works: every graph's encoder input is `adj_train`, which has its 5% validation and 10% test edges removed (`mask_edges`), and the stored val/test non-edges match the positives in number. These sets are built but not yet used (row 11). The architecture is already 91 → 24 → `dim` (one-hot 90 plus the time coordinate; `HIDDEN_LAYER_DIM = 24` in `layers/hyp_layers.py`). Full structure and call graph: [[fhnn-vci-code]].

## Run 0: original reference (runs first)
User decision 2026-11-25: before the corrected pipeline, run the **original code with no changes** as a reference.

**Input:** the 29 MAT files in `fhnn_vci_public/data_matlab/phaseconnectivity_rois/`.

**Method:** `VCI_FHNN/scripts/run0_original_reference.py` (`--step1 saved`, the default, or `--step1 rerun`).
1. Copy `fhnn_vci_public/` to `VCI_FHNN/runs/run0_original/<mode>/repo/`, without `logs/`, `old_code_unused/` and `__pycache__/`. The original repository does not change.
2. Run the original `step1`: alpha (`band[2]`), one global threshold (the 95th percentile of all values pooled).
3. Run the original `step2` with the `.vscode/launch.json` command: HyboNet, Lorentz, `dim 3`, lr 0.05, dropout 0.25, weight decay 1e-3, grad clip 0.1, patience 50, seed 1234. The split is a random 70/20/10 over recordings.

**Output:** `VCI_FHNN/results/run0_original/<mode>/summary.json` (threshold value, graph counts, parameter count, best validation and test metrics, and the saved run's numbers for comparison), plus the stdout logs.

**Use the numbers only as a reference.** The original code scores all edges, and the encoder sees most of them as input, so these metrics are **not** held-out link prediction. Compare them with the saved run (`logs/lp/2025_6_16/12`: val ROC 0.957 / AP 0.916, test ROC 0.951 / AP 0.895) to check that the new environment reproduces the old result. Then compare them with Stage A to show the effect of the fixes.

**Run order** (`config/study_config.yaml` → `run_order`): Run 0 → fold-1 dry run → S (Aim 1 sweep: S1 → S2 → S3 freeze; [[#Aim 1 hyperparameter sweep]]) → A (alpha, primary, with the sweep winner) → A2 (theta) → F (FHNN+ architecture variants) → B → C → D → E. Stages A2–F reuse the sweep winner and do not tune again. The fold-1 dry run is done (2026-11-25).

**Results (2026-11-25, env `vci-fhnn`).** Both modes: 29 graphs (20 train / 5 validation / 4 test), global threshold 0.490, 2287 parameters, about 25 s per run on the CPU.

| Run | Split | Best epoch | Val ROC / AP | Test ROC / AP |
|---|---|---|---|---|
| Saved run (`logs/lp/2025_6_16/12`) | test recordings [0, 16, 9, 27] | 79 | 0.957 / 0.916 | 0.951 / 0.895 |
| Run 0, `--step1 saved` (exact reproduction) | same as the saved run | 82 | 0.955 / 0.914 | 0.940 / 0.875 |
| Run 0, `--step1 rerun` (step1 again on this drive) | different recordings | 83 | 0.972 / 0.942 | 0.973 / 0.942 |

- `--step1 saved` uses the arrays the original run saved. It has the same split and edge counts as the saved run, and its metrics are within 0.011 ROC. The small difference may come from package versions or from the validation negatives, which are sampled again at each evaluation. ("Precision" in the log is average precision.)
- `--step1 rerun` loads the same 29 matrices, but `os.listdir` gives a different file order on Google Drive (28 of 29 positions change). The seed-42 split assigns graphs by position, so the test recordings change, and test ROC changes by 0.03. **The original split depends on file order, not only on the seed.**
- All these metrics score edges that the encoder sees as input. They are a reference, not held-out results.
- Timing: about 25 s for 29 graphs. Stage A trains on about 190 graphs per fold, so a run may take about 3 minutes *(estimate, linear in the number of graphs)*.

**Learning curves** (`scripts/plot_learning_curves.py` → `VCI_FHNN/figures/run0_saved_learning_curves.png` and `run0_rerun_learning_curves.png`; values in `results/run0_original/<mode>/*_learning_curves.csv`). Each figure has four panels (accuracy, loss, average precision, ROC-AUC) with train, validation and test lines, and a dashed line at the selected epoch.
- **Training metrics:** the original code does not log them. `run0_original_reference.py` adds one log line to the working copy (on by default; `--no-train-log` turns it off). It only resets and reports `epoch_stats`. The best validation and test metrics stayed identical with and without the line, in both modes, so training is unchanged. Train values come from training mode (dropout on), averaged over batches.
- **Saved mode:** train accuracy reaches about 0.90, test about 0.87 and validation about 0.85. ROC-AUC is about 0.94 for all three splits from epoch 40 on.
- **Rerun mode:** the test graphs score *higher* than train (accuracy about 0.95). This shows again that the result depends on which 4 recordings are in the test set.
- **Validation is noisy.** The selected epoch (82 in saved mode) is a single spike in the validation curves. The validation negatives are sampled again at each evaluation, so early stopping partly selects noise.
- **The loss stays high, at about 1.65.** The original `MarginLoss` puts both columns of [p(edge), p(non-edge)] in the hinge, so the loss is ½·[m + max(0, m − p(edge) + p(non-edge))]. With m = 2.0 the loss is always at least 1, and a loss of 1.65 means the mean (p(edge) − p(non-edge)) is about 0.7. (Corrected 2026-11-25; an earlier version said 0.35.) This is code-audit item 6 (margin).


## Step 0: build the dataset (shared by both aims)
**Input**
- 257 MAT files in `VCI_FHNN/data/PLV mats/{VCI,MCI}/<site>/[ses-0x/]`, field `plv_rms` of the **alpha** band (MATLAB `band(3)`, Python `band[2]`; primary). Alternatives: `--band Theta` (next), Delta, Beta, Gamma.

**Band decision (2026-11-25):** the primary band is **alpha** (8–12 Hz, Python `band[2]`), the band the original pipeline used. Theta is the first alternative.
- For Aim 2 only: 1-month MoCA, merged by coded ID from the clinical file into a local `labels.csv`. The data owner makes this file; it never enters the repo or the wiki.

**Status (2026-11-25): implemented** in `VCI_FHNN/scripts/step0_build_dataset.py` and run on the full folder. It reads `config/study_config.yaml` and resolves `../PLV mats` from the script's location, so it runs from any directory; `--plv-root` overrides the path. It selects the band **by name** (`band(i).name == "Theta"`, edges 4–8 Hz) and fails if that disagrees with `band_index`. Checks passed: 257 recordings / 185 subjects (VCI JHU 45, UTH 34; MCI UTH 60, UTSW 46); VCI visits 73/41/28/9; 6 VCI subjects without visit 1; matrices already symmetric (zero asymmetry); only the diagonal has NaN; exactly 200 edges per recording; 5 folds of 37 subjects (46–57 recordings); 15 early-stopping subjects per fold. **Pending:** `data/labels/labels.csv` (`subject_key` = `VCI_<site>_<number>`, plus `moca_1m` or `moca_class`). Until it exists the folds are stratified by cohort × site only and the target is TBD. Rerun step 0 once the labels are in (`--write-target` fills `aim2.target`), before any training, because the folds will change.

**Method** (`step0_build_dataset.py`, replaces `step1`)
1. Load each file; set the NaN diagonal to 0; symmetrise; stack to `plv_<band>.npy` (257 × 90 × 90).
2. Per recording, keep the 200 strongest upper-triangle edges → `adj_top5.npy` (binary, symmetric). Assert exactly 200 edges each.
3. Build `manifest.csv`: row, subject key = `cohort_site_number` (prevents ID clashes between sites), cohort, site, session. Assert 185 unique subjects (VCI UTH 34, JHU 45; MCI UTH 60, UTSW 46) and 257 rows.
4. Build `splits.csv` with a fixed seed: each subject → `fold` 1–5, stratified by cohort × site × MoCA class (unlabelled subjects form their own stratum). For each fold $k$, mark about 10% of the **training** subjects as early-stopping validation subjects (column `val_for_fold_k`).
5. Count the MoCA classes by site and apply the target rule (3 classes only if each has ≥ 10 subjects; else normal vs impaired). Write the decision into `study_config.yaml`.

**Output** (in git-ignored `data/interim/`): `plv_<band>.npy`, `adj_top5_<band>.npy`, `thresholds_<band>.csv`, `step0_summary_<band>.json` (one set per band), plus the band-independent `manifest.csv`, `splits.csv` and `roi_labels.txt`. Labels: `data/labels/labels.csv`. **Built 2026-11-25:** alpha and theta. The splits are identical for every band. Alpha and theta graphs share a median of **90%** of their 200 edges (range 79–97%), so the band alternatives may give similar results. Committed: `step0_build_dataset.py` and `study_config.yaml` (band, threshold, seeds, `dim`, margin, target rule, edge-split seed). Anyone can regenerate the data files from these.

**Labels (2026-11-25).** `scripts/make_labels.py` builds `data/labels/labels.csv` from the REDCap export (MoCA totals at 1, 6, 12 and 24 months; every other column dropped; local only). The REDCap `VC number` is one study-wide number that matches the MEG subject numbers of both sites (the site number sets do not overlap). 98 REDCap subjects, 79 with MEG. **Aim 2 set: 71 subjects** with a visit-1 recording and a 1-month MoCA (JHU 38, UTH 33). 1-month classes: normal 42, mild 25, severe 4 → **target = binary, normal (42) vs impaired (29)**, written to the config by Step 0. Step 0 ran again with labels for alpha and theta: the folds are now stratified by cohort × site × class, with 5–6 impaired and 7–9 normal Aim 2 subjects in each fold.

**Subjects from REDCap to Aim 2** (aggregate counts, 2026-11-25):

| Step | Subjects | Reason for the drop |
|---|---|---|
| REDCap export | 98 | — |
| `labels.csv` (MEG VCI subjects) | 79 | 19 REDCap subjects have no PLV file in `PLV mats/VCI/` |
| … with a 1-month MoCA | 77 | 2 subjects with MEG have no 1-month score |
| … with a visit-1 MEG recording | 73 | 6 subjects have MEG only from later visits |
| **Aim 2 set (both)** | **71** | — |

All 19 REDCap subjects without MEG have a 1-month MoCA (5 also have 6 m, 6 have 12 m). The data does not say why their MEG is missing: no recording, not processed yet, or a failed quality check are possible. If their PLV files become available, add them to `PLV mats/`, then run `make_labels.py` and Step 0 again (the folds change; do it before the sweep or before Stage A, not between them).

**Editing `labels.csv`.** It opens in Excel. Save it as CSV, not `.xlsx`. Any change to it changes the folds, so run Step 0 again.

## Aim 1: link prediction
**Input**
- `adj_top5.npy` for all 257 recordings; `manifest.csv`; `splits.csv`.
- Node features: the 90 × 90 identity (one-hot region IDs), as in the code.
- Edge split per graph (`mask_edges`, `--split-seed 1234`): 5% validation edges, 10% test edges, the same number of non-edges each; the rest are training edges.

**Method** (modified `step2_train_graph_iteration.py` + new `aim1_eval.py`)
1. Add `--fold k` and `--splits-file`. For fold $k$: test graphs = all recordings of fold-$k$ subjects; validation graphs = the `val_for_fold_k` subjects; training graphs = everything else (VCI all visits + MCI).
2. Train FHNN once per fold, seed 0. Starting configuration (the README's published command, with the margin fixed):
   ```
   --task lp --dataset vci --model HyboNet --manifold Lorentz --c 1.0
   --dim 3 --num-layers 2 --act None --bias 1 --dropout 0.25
   --lr 0.05 --weight-decay 1e-3 --grad-clip 0.1 --margin 0.5
   --epochs 500 --patience 50 --min-epochs 100 --seed 0 --save 1 --fold k
   ```
   This is the sweep's baseline configuration (`cfg00`). The [[#Aim 1 hyperparameter sweep]] below replaces it with the winner, and the winner is frozen in `study_config.yaml`. Do not tune anything on test edges.
3. **Dry run on fold 1 first:** time per epoch; overfit-a-few (5 graphs → training AUC near 1); check the hyperboloid constraint ($\langle x,x\rangle_{\mathcal L}=-1$ to 1e-4) and that there are no NaNs.
   **Status: done** (reported by Yash, 2026-11-25). Its outputs are in `VCI_FHNN/logs/fhnn/checks/dryrun_fold1/` (60 epochs). The sweep budget and the FHNN+ decision rule ([[#G. FHNN architecture variants (FHNN+, Aim 1 only)]]) use these numbers: **1.69 min** per run; maximum constraint error **9.2e-5**; best epoch 55 with train AUC **0.986** and validation AUC **0.972** (AP 0.974; SD over graphs 0.028). Overfit-a-few training AUC: reported as 0.986 on 5 graphs, but `result.json` has `overfit: null`, so the output is not saved. Rerun it or confirm it. The dry run used the folds from before the labels (the folds changed on 2026-11-25 at 16:25).
4. Save the **best-epoch** model per fold: `logs/fhnn/fold{k}/best_model.pth`, plus `log.txt`, `config.json`, `curves.csv` and `curves.png` ([[#Learning curves (every run)]]).
5. `aim1_eval.py`: load each fold's best model; encode each test graph from its masked `adj_train`; score the stored test edges and non-edges with the Fermi–Dirac decoder; write one row per pair. Pool the graphs of the 5 folds. Compute ROC-AUC and AP for each graph and average over the 257 graphs (as in the sweep; not one AUC over all pairs), with **2000 bootstrap resamples of whole graphs** for 95% CIs. Report all graphs, VCI graphs only and MCI graphs only.
6. Tier 2: repeat with seeds 1 and 2; report the rank correlation of region radii between seeds.

**Output**

| File | Content |
|---|---|
| `results/aim1_fhnn_scores.csv` | fold, recording row, cohort, site, node i, node j, label (1 = edge, 0 = non-edge), score. **The team-wide format:** the other encoders write the same columns, so ΔAUC FHNN − GCN-GAE is a paired bootstrap on identical pairs |
| `results/aim1_fhnn_summary.csv` | rows all / VCI / MCI: n graphs, ROC-AUC [95% CI], AP [95% CI], parameter count |
| `logs/fhnn/fold{1..5}/` | `best_model.pth` (the frozen encoders for Aim 2), learning curves, config |
| Fig. A (input) | AUC and AP with CIs; one bar per encoder once the team's files are in |

## Aim 1 hyperparameter sweep
**Goal:** find the FHNN training settings that give the highest link-prediction score. Freeze these settings before you score any test edge. The sweep is a loop with five parts: objective, check, state, step and stop. Claude can run this loop unattended with `/loop`, and the loop stops itself. The `/loop` prompt is at the end of this section.

**Prerequisites**
1. Apply audit fixes **7, 8, 11, 12, 14 and 15** first. Fixes 14 and 15 add the new sweep flags. Without fix 11, the "validation AUC" scores edges that the encoder already saw. Every setting then gets about 0.95, and the sweep selects noise.
2. Make `aim1_train_fold.py` accept every swept flag on the command line. The script must write one JSON result for each run.
3. The fold-1 dry run (Aim 1 step 3) is done. Use its minutes per run for the budget below.
4. Compute the reference AUCs ([[#Reference AUCs (before the sweep)]]).
5. **Labels before the sweep.** Make `data/labels/labels.csv` and run Step 0 again, so the folds are stratified by MoCA class. Step 0 with labels changes the folds, and sweep results belong to the folds they ran on. (Alternative, a team decision: keep the folds stratified by cohort × site only, for the whole project.)

**Status (2026-11-25):** prerequisites 1–4 are done. Prerequisite 5 is done: `labels.csv` exists and Step 0 ran again (see Step 0). The fixes and flags are in `scripts/aim1_train_fold.py` (see Implementation status under the code audit). The dry run gives about 1.7 s per epoch. The reference AUCs are below.

**Sweep budget (user decision 2026-11-25): 150 settings in S1, top 8 in S2.** The first plan had 25 settings and the top 4. The sweep started at 16:39 on 2026-11-25. In the first 10 S1 runs, a run took 2.7 min on average, and `cfg00` had a fold-1 validation ROC-AUC of 0.969. Estimated total time: about 2.5–3.5 hours with 4 runs at a time ([[#Stages]]).

**Sweep result (finished 2026-11-25).** All 195 runs (150 S1 + 45 S2) worked in about 3 hours. No run failed. Aggregate numbers only:
- **S1** (150 settings, fold 1): mean validation ROC-AUC 0.963 (SD 0.007, min 0.931, max 0.976). `cfg00` ranked 24 of 150 (0.9695). No flag had a large effect (the largest spread was about 0.005).
- **S2** (9 settings × 5 folds): the means are 0.9657–0.9711. The top 5 are within 0.0021 of each other: `cfg116` 0.9711, `cfg36` 0.9705, `cfg00` 0.9698, `cfg136` 0.9692, `cfg18` 0.9690. Each difference to `cfg00` is smaller than its SE (about 0.002–0.003). The settings are **tied**.
- **Proposed winner by the pre-set rule: `cfg36`** (the tie rule picks the higher AP). The user agreed and ran `freeze` on 2026-11-25. `fhnn_tuned:` in `study_config.yaml` now holds `cfg36`: `lr 0.005`, `dropout 0.1`, `weight_decay 0.001`, `margin 0.25`, `r 1.0`, `t 0.5`, `grad_clip 1.0`, `loss margin`, `neg_ratio 5`, `learn_rt 1`, `hidden_dim 128`, `act relu`, 12169 parameters.
- **`cfg00` stays as the common baseline** for the other encoders. It has 2287 parameters.
- **Group template (0.989) is above all settings.** The best validation AUC is biased upward (the maximum over many settings).
- **Mismatch to decide.** The early-stopping score in the code is 0.5 × (validation ROC-AUC + AP). This section says validation AUC alone. A change would alter the S2 numbers.
- Details: [[impl-aim1-sweep]] and [[final-project-simplified-report]]. Statistics files: `results/aim1/sweep/` (`sweep_summary.md`, `s1_ranking.csv`, `s1_flag_effects.csv`, `s2_per_fold.csv`, `s2_summary_extended.csv`).

### Reference AUCs (before the sweep)
Three scores need no training and take minutes. They show how much room the sweep and FHNN+ have.

| Reference | Score for pair (i, j) | Computed from |
|---|---|---|
| Group template | The fraction of training subjects that have edge (i, j) | For fold $k$: the `adj_train` of the training subjects of fold $k$, **without** the validation subjects. Average the visits of one subject first, so each subject counts one time |
| Common neighbours (CN) | The number of shared neighbours of i and j | The graph's own `adj_train` |
| Adamic–Adar (AA) | $\sum_{z \in N(i)\cap N(j)} 1/\log \deg(z)$ | The graph's own `adj_train` |

- Score the same pairs as the sweep objective: the stored validation pairs of the validation subjects of each fold. Average the AUC and AP over graphs.
- Write `results/aim1/reference_auc.csv` (reference × fold: val ROC-AUC, val AP). Score the test pairs only after the S3 freeze, together with the encoders.
- **Interpretation.** If the template AUC is at or above the FHNN baseline (`cfg00`) validation AUC, FHNN does not yet beat the group-average connectome. Then AR7 and AR6 come first in FHNN+, and the report must say so.
- These are diagnostics. Whether they appear in the report as baselines is a team decision ([[final-project-study-design]] § 8).

**Results (2026-11-25, alpha, folds with labels, `scripts/aim1_reference_auc.py` → `results/aim1/reference_auc.csv`).** (Before the labels the folds differed; the values were 0.992 / 0.913 / 0.914.) Mean over the 5 folds of the validation pairs (17–20 graphs per fold):

| Reference | Val ROC-AUC | Val AP |
|---|---|---|
| Group template | **0.989** | **0.990** |
| Common neighbours | 0.916 | 0.911 |
| Adamic–Adar | 0.917 | 0.920 |
| FHNN `cfg00` (S1, fold 1 only, 200-epoch budget) | 0.969 | 0.973 |
| FHNN `cfg00` (fold-1 dry run, 60 epochs, old folds) | 0.972 | 0.97 |

On fold 1 alone, the template scores 0.990.

**The group template is above the FHNN baseline.** By the rule above, FHNN does not yet beat the group-average connectome. Thus AR7 and AR6 come first in FHNN+, and the report must say so. The top-5% graphs share most of their edges across subjects (alpha and theta graphs of one recording also share 90%), so an edge that most training subjects have is almost certainly an edge in a new subject. The sweep can still rank the settings, but a high validation AUC alone does not show that FHNN learns subject-specific structure.

### Objective
- **Maximise the mean validation-edge ROC-AUC** over the graphs of the early-stopping validation subjects (`val_for_fold_k`). For each graph, the best-epoch model scores the stored `val_edges` and `val_edges_false`. Average over graphs. Each graph counts once, so a subject with more visits counts more (correction 2026-11-27: the earlier text said the opposite).
- Tie-break **as implemented** (code review 2026-11-27): `run_sweep.py` puts each ROC-AUC in a fixed bin of width 0.002 (`floor(auc/0.002)`). A higher bin ranks first. Inside a bin: the higher AP, then the simpler setting (smaller hidden width, lower lr). The same rule chose the S1 top 8. This is not "within 0.002 of the leader": two values 0.0001 apart can fall in different bins. The leader rule gives the same frozen winners (alpha `cfg36`, theta `cfg97`), but a different S1 top 8 (alpha: `cfg97` in, `cfg01` out; theta: `cfg69` in, `cfg37` out). Kept as run; details on [[results-aim1-alpha]] and [[results-aim1-theta]] § Sweep.
- **The sweep never scores test edges.** `aim1_eval.py` runs one time, after the freeze. The validation AUC of the winner has an upward bias, because it is the maximum over many settings. Report the test AUC.

### Fixed (not swept)
The sweep does not change these items:
- graph configuration (alpha, PLV, top 5%), edge split and edge-split seed, folds
- one-hot features, 2 layers (91 → hidden width → `dim`; the sweep sets the hidden width), `dim = 3`, $K=-1$, the RAdam optimizer
- `epochs`, `min-epochs` and `patience` within each stage.

Study-design rules 2–6 set these items ([[final-project-study-design]]). A change to the graph or to `dim` changes the task or breaks the comparison between encoders. Thus these factors stay in the exploratory stages B–D.

### Search space (flags checked in `fhnn_vci_public/config.py`, 2026-11-25)

| Flag | Values | Baseline | Note |
|---|---|---|---|
| `--lr` | 0.005, 0.01, 0.025, **0.05** | 0.05 | Replaces E4 |
| `--dropout` | 0, 0.1, **0.25**, 0.5 | 0.25 | Replaces E4. The other encoders use the same flag (see "Fairness across encoders") |
| `--weight-decay` | 0, 1e-4, **1e-3**, 1e-2 | 1e-3 | The other encoders use the same flag |
| `--margin` | 0.1, 0.25, **0.5**, 0.9 | 0.5 | Must stay below 1 (rule 7) |
| `--r`, `--t` (Fermi–Dirac decoder) | r: 1, **2**, 3. t: 0.5, **1**, 2 | 2, 1 | The code keeps r and t as fixed floats and does not learn them (`layers/layers.py:FermiDiracDecoder`). They set the distance at which an edge becomes likely, and how sharp that change is |
| `--grad-clip` | 0.1, 1.0 | 0.1 | Has an effect only after fix 7 |
| `--lr-reduce-freq` (γ = 0.5) | None, 50, 100 | None | StepLR. After fix 7, the scheduler steps one time per epoch |
| ~~`--use-att`~~ | removed | 0 | **Removed 2026-11-25:** `--use-att 1` crashes in `fhnn_vci_public` (`LorentzAgg` has no `att` module). `aim1_train_fold.py` refuses it |
| `--loss` | **margin**, bce | margin | New (fix 15). bce = binary cross-entropy on the Fermi–Dirac probability, the original HGCN loss. With bce, the run ignores `--margin` |
| `--neg-ratio` | **1**, 5 | 1 | New (fix 15). Training non-edges for each training edge, sampled again at each epoch. The validation and test pairs stay 1 : 1 |
| `--learn-rt` | **0**, 1 | 0 | New (fix 15). With 1, `r` and `t` are learned, and the `--r` and `--t` values are their start values |
| `--hidden-dim` | **24**, 64, 128 | 24 | New (fix 14). Changes the parameter count. Report the count |
| `--act` | **None**, relu | None | Activation between the layers. HyboNet layers are nonlinear without it *(background)* |

The full grid has about 1.3 million cells (4 × 4 × 4 × 4 × 3 × 3 × 2 × 3 × 2 × 2 × 2 × 2 × 3 × 2). Thus, use **random search**:
1. Draw **149** settings from the grid with seed 0 (`sweep.n_random` in `study_config.yaml`; it was 24). Add the baseline `cfg00`. The total is **150 settings**.
2. Write the 150 settings to `results/aim1/sweep/sweep_configs.csv` **before** the first run.
3. Do not change this list after the first run.

The seed is the same, so `cfg01`–`cfg24` are the same settings as in the first 25-setting list. A fixed list makes the sweep reproducible. It also lets an interrupted loop continue from the last finished run.

### Stages

| Stage | Runs | Budget for each run | Selection |
|---|---|---|---|
| S1 screen | 150 settings × fold 1 = 150 | `epochs 200`, `patience 30`, `min-epochs 50` | Keep the top **8** by fold-1 validation AUC (`sweep.s1.keep_top`). Also keep `cfg00` if it is not in the top 8 |
| S2 full | 9 settings × folds 1–5 = 45. Fold 1 runs again with the full budget | `epochs 500`, `patience 50`, `min-epochs 100` | The winner has the highest **mean** validation AUC over the 5 folds. Also record the ranking in each fold, as a stability check |
| S3 freeze | 0 | — | `run_sweep.py freeze` writes the winner as an **`fhnn_tuned:`** block at the end of `study_config.yaml` (`tuned_by: aim1_sweep`, the date, the winner, its mean validation AUC, every swept value and the S2 budget). `aim1_train_fold.py` reads `fhnn:`, then overrides it with `fhnn_tuned:`, so the original block stays as the baseline. Freeze is a separate command, so a person can check `sweep_summary.md` first. Then start Stage A: it trains the winner again on folds 1–5 with test curves ([[#Learning curves (every run)]]) |

The sweep has **195 runs** (150 in S1 and 45 in S2), and Stage A adds 5. S1 runs take about 2.7 min each (measured on the first 10 runs; the dry run gave 1.7 min for 60 epochs). S2 runs have a longer budget, and may take 4–9 min each *(estimate)*. With 4 runs in parallel, S1 takes about 1.5 hours and S2 about 1–1.5 hours. The total is about 2.5–3.5 hours, or about 11 CPU hours. A selection from 150 settings has a larger upward bias than a selection from 25. Thus the S2 stage and the test AUC matter more, and the report must give the test AUC of the winner, not its validation AUC.

**Statistics in the final report (added 2026-11-25).** `sweep_summary.md` and four CSV files give what a person needs to choose the winner:
- S1: mean, SD, quartiles and best AUC over all settings; the number of settings within the tie tolerance of the best; the rank of `cfg00`; the train−validation gap (`s1_ranking.csv`); and the mean AUC for each value of each flag, sorted by spread (`s1_flag_effects.csv`).
- S2: the AUC of each fold, mean, SD, SE, minimum and a 95% interval; AP; the spread over validation graphs; train AUC and gap; best epoch; minutes; parameter count; constraint error; mean fold rank; folds won (`s2_per_fold.csv`, `s2_summary_extended.csv`).
- Paired differences against `cfg00` and against the top setting (mean difference, SE, folds better).
- The settings within 1 SE of the best, simplest first (advice only; the script does not use it).
- The S1 and S2 values on fold 1, to show whether S1 chose lucky settings.
- The reference AUCs (template, CN, AA) for each fold.

### Learning curves (every run)
Every training run writes one curve file and one figure. This includes the sweep runs, Stage A and stages A2–E. The run computes the metrics at every epoch (`--eval-freq 1`).

**Metrics**

| Metric    | Definition                                                                                                                                                 |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Loss      | The training loss (margin loss, `--margin`). For validation and test, the same loss on the stored edge and non-edge pairs                                  |
| Accuracy  | The fraction of correct pairs. A pair counts as an edge when its edge probability is ≥ 0.5. Each pair set has one non-edge for each edge, so chance is 0.5 |
| Precision | Two values: precision at probability 0.5, and average precision (AP). AP does not use a threshold, and it is the Aim 1 metric                              |
| ROC-AUC   | The area under the ROC curve. Validation ROC-AUC is the sweep objective                                                                                    |

Probability 0.5 is the same as distance $r$ in the Fermi–Dirac decoder. The sweep changes $r$, so compare accuracy and precision at 0.5 only within one setting. AP and ROC-AUC do not use a threshold, so they compare across settings.

**Pair sets.** Each metric is the mean over graphs, as in the sweep objective.
- **Train:** the training edges of all training graphs, plus an equal number of non-edges. Sample these non-edges one time, with the edge-split seed. Compute the train metrics in evaluation mode (no dropout), so that the train curve compares with the validation curve.
- **Validation** (evaluation): the stored `val_edges` and `val_edges_false` of the early-stopping validation subjects. These are the same numbers as the sweep objective.
- **Test:** the stored `test_edges` and `test_edges_false` of the fold-$k$ test graphs. **Only runs after the S3 freeze compute test curves** (Stage A and stages A2–E). Sweep runs never compute them.

**Stage A test curves.** Stage A trains the winner again on folds 1–5 with `--log-test-curve` (5 runs). The flags and the seed are the same as in S2, and the test metrics do not change the training. Thus Stage A must give the same model as S2:
1. Compare the best epoch and the best validation AUC of each Stage A run with its S2 run (tolerance 1e-4).
2. If they agree, use the Stage A models as `logs/fhnn/fold{k}/best_model.pth`.
3. If they do not agree, use the Stage A models and report the difference.

The validation AUC selects the best epoch. The test curve is for display only. It must not change the best epoch, the winner or any other choice.

**Stage A result (2026-11-25).** The flag in the code is `--with-test` (not `--log-test-curve`). Stage A ran for `cfg36` (`logs/fhnn/fold{k}/`) and for `cfg00` (`logs/fhnn/baseline_cfg00/fold{k}/`), folds 1–5, 3 threads for each run. `scripts/aim1_stageA_compare.py` made the tables and the figure.
- **Reproduction check:** all 10 runs match their S2 runs (same best epoch, same validation AUC, tolerance 1e-4). The Stage A models are the frozen encoders.
- **Test ROC-AUC at the best epoch** (mean of 5 folds): `cfg36` 0.9611, `cfg00` 0.9569. **Test AP:** 0.9590 and 0.9556.
- **Paired difference** (`cfg36` − `cfg00`): ROC-AUC +0.0041 ± 0.0024 SE (better in 4 of 5 folds), AP +0.0034 ± 0.0025 SE (3 of 5). This is about 1.7 and 1.4 SE. It is small and not conclusive.
- Test scores are lower than validation scores (0.961 against 0.9705 for `cfg36`). Part of the gap is the selection bias. The test set also has more pairs for each graph (10% of the edges instead of 5%).
- The curves: `cfg36` reaches its plateau by epoch 25–50. `cfg00` is slower and noisier. Compare only AP and ROC-AUC between the settings. Loss and accuracy depend on the loss type, margin and `r`, `t`.
- **Train against validation** (`scripts/aim1_stageA_train_val.py`, `figures/stageA_train_val_curves.png`): the train–validation ROC-AUC gap is +0.021 for `cfg36` (0.9915 against 0.9705) and +0.019 for `cfg00` (0.9886 against 0.9698). The tuned setting does not overfit more, although it has 5 times more parameters. The gap in accuracy at 0.5 is about 0.10 for both. Best epochs vary between folds (`cfg36` 26–115, `cfg00` 41–107).
- These are per-fold scores at the best epoch. The Aim 1 numbers over all folds come from `aim1_eval.py` (next block).
- **`aim1_eval.py` result (2026-11-25).** It scored the test pairs of all 257 graphs with `cfg36`, `cfg00`, the group template, CN and AA, with 2000 bootstrap resamples of whole graphs (details: [[impl-aim1-eval]]). The recomputed fold means match `result.json` exactly.
  - Test ROC-AUC, mean per graph [95% CI]: `cfg36` **0.9609** [0.9569, 0.9648], `cfg00` 0.9568 [0.9527, 0.9611], template **0.9922** [0.9892, 0.9946], AA 0.9183, CN 0.9171. VCI: 0.9563 for `cfg36`. MCI: 0.9674.
  - Paired differences: `cfg36` − `cfg00` +0.0041 [0.0008, 0.0073] (the CI includes 0 inside VCI alone and inside MCI alone). `cfg36` − template −0.0313 [−0.0355, −0.0272]. `cfg36` − AA +0.0426.
  - **The FHNN beats CN and AA. It does not beat the group template.** State this in the report.
  - Threshold metrics at 0.5 (`aim1_threshold_metrics.py`, from the saved scores): sensitivity / specificity / accuracy / F1 = `cfg36` 0.744 / 0.966 / 0.855 / 0.832, `cfg00` 0.725 / 0.961 / 0.843 / 0.817, template 0.766 / 0.996 / 0.881 / 0.862.
  - Files: `results/aim1/aim1_fhnn_scores.csv` (the team-wide pair file), `aim1_other_scores.csv`, `aim1_fhnn_summary.csv`, `aim1_paired_differences.csv`, `aim1_threshold_metrics.csv`.
- Files: `figures/stageA_test_curves_cfg36_vs_cfg00.png`, `results/aim1/stageA_test_compare.csv`, `results/aim1/stageA_repro_check.csv`, `results/aim1/stageA_train_val_gap.csv`.
- **Problem found and fixed.** The first launch of folds 2–5 failed in seconds. Ten simultaneous `conda run` commands collided on conda temp files. Run at most one `conda run` at a time, or start the env `python.exe` directly with the conda DLL folders on `PATH` (as `run_sweep.py` does).

**Files** (in the run folder)
- `curves.csv`: one row for each (epoch, pair set), with columns `epoch`, `split` (`train`, `val`, `test`), `loss`, `accuracy`, `precision_05`, `ap`, `roc_auc` and `lr`.
- `curves.png`: a 2 × 2 figure with the panels Loss, Accuracy, Precision and ROC-AUC. The x-axis is the epoch. Each panel has one line for each pair set (train, validation, and test when present). In the Precision panel, AP is a solid line and precision at 0.5 is a dashed line. A vertical dashed line marks the best epoch.
- `scripts/plot_curves.py <run_folder>` makes `curves.png` from `curves.csv`. `aim1_train_fold.py` calls it at the end of each run.

**Leakage note (put it in the report).** The selection uses only validation edges. Validation edges and test edges do not overlap. But the validation subjects of one fold are test subjects in another fold. Thus the selection saw *other edges* of some test graphs. This dependence is weak, because the sweep chooses one setting from 150 with a score that uses no labels. A stricter variant, if time permits:
1. For each fold, select the setting with only the validation subjects of that fold. S2 already has these numbers, so this variant needs no new runs.
2. Report whether the choices of the 5 folds agree.

**Fairness across encoders (needs a team decision).** Study-design rule 6 gives FHNN, HGCN and GCN-GAE the same dropout, weight decay and gradient clipping. A sweep on FHNN alone would give FHNN an advantage in the ΔAUC comparison. Recommendation: give every encoder the **same sweep protocol and the same budget**. Each encoder draws its 150 S1 settings from its own flags and keeps the top 8 for S2. For the shared flags, each encoder uses the values in the table above. The new flags `--loss`, `--neg-ratio`, `--hidden-dim` and `--act` also apply to GCN-GAE and HGCN. Report two Aim 1 rows for each encoder: *common baseline settings* and *tuned*. This recommendation deviates from rule 6. Log it as a deviation.

### Loop definition
**Implementation (2026-11-25): `scripts/run_sweep.py`.** The script does the state, step, check, stop and drop rules below in code. Thus the loop only starts the script and reports. Differences from the text below:
- Run folders: `logs/fhnn/sweep/<config>_<stage>_fold<k>/` with `result.json`, `curves.csv`, `curves.png`, `best_model.pth`, `stdout.txt` (no `log.txt`/`config.json`; `args.json` instead).
- `sweep_log.csv` is rebuilt from the run folders at each `status` (statuses `done`, `failed`, `nan`, `pending`).
- Constraint tolerance is **1e-3**, not 1e-4: float32 gives about 1e-4 for points at radius about 3 (dry run: 9e-5).
- S3 writes `fhnn_tuned:` only when you run `freeze` (not automatically).
- Commands: `run_sweep.py status`, `run_sweep.py run --workers 4 --max-hours 12` (resumable; `--until S1`, `--retry-failed`; the default for `--max-hours` is 8), `run_sweep.py freeze`. `--smoke` runs a 2-epoch logic test in separate folders. The smoke test passed: S1 → selection → S2 → freeze, resume and repeated freeze. It passed again on 2026-11-25 after the statistics were added.
- Estimated time: S1 150 runs × about 2.7 min, S2 45 runs × about 4–9 min *(estimate)*, 4 at a time: about 2.5–3.5 hours in total.
- The settings `sweep.n_random` (149) and `sweep.s1.keep_top` (8) are read when `run` starts. A running process does not see a later change to the config. To change them, stop the sweep, edit the config and start it again. Finished runs stay.
- **One sweep at a time.** `run` holds `results/aim1/sweep/run.lock` with a heartbeat every 30 s (stale after 5 min). A second `run` prints `ALREADY RUNNING` and exits with code 3; it does not start runs. `status` prints `SWEEP RUNNING` or `SWEEP NOT RUNNING` on its first line. Tested with two concurrent starts.
- Child processes get the conda env's DLL folders on `PATH`, so a sweep started with `python.exe` directly works the same as one started with `conda run` (without this, torch failed to load: exit 0xC06D007E).
- Torch threads per run = physical cores / workers (3 with 4 workers on this machine). Stage A must use the same thread count to reproduce the S2 models exactly.

- **State.** Two files hold the state:
  - `results/aim1/sweep/sweep_configs.csv` is the fixed list of settings.
  - `results/aim1/sweep/sweep_log.csv` has one row for each (config, stage, fold).
  - Each row has: all flags, val ROC-AUC, val AP, best epoch, minutes, maximum hyperboloid-constraint error and status.
  - The status is `done`, `failed` or `nan`.
  - Each run also keeps its `log.txt`, `config.json`, `curves.csv` and `curves.png` in `logs/fhnn/sweep/<config>_<stage>_fold<k>/`.
- **Step.**
  1. Start the next pending (config, stage, fold) runs in the background.
  2. Run at most 4 runs at the same time.
  3. When a run ends, append its row to `sweep_log.csv`.
  4. Set the status to `nan` if the run gives NaN values.
  5. Set the status to `failed` if the run crashes or breaks the constraint check (tolerance 1e-4).
  6. Make sure that the run folder has `curves.csv` and `curves.png`. If `curves.png` is missing, run `scripts/plot_curves.py` on the run folder.
- **Check.**
  - Each `done` row must have a finite val AUC in [0, 1], and its run folder must have `curves.csv` and `curves.png`.
  - `curves.csv` must have train and val rows, and no test rows.
  - ~~If every setting gives a validation AUC near 0.95, fix 11 is missing.~~ **Obsolete (2026-11-25):** fix 11 is in the code, and a held-out validation AUC near 0.97 is expected (the group template alone gives 0.989). Do not stop the loop for a high AUC.
- **Stop.** Stop the loop and report if one of these conditions occurs:
  1. S2 is complete, and the loop wrote S3.
  2. 3 runs in a row fail.
  3. 12 hours of wall-clock time pass (8 hours in the first version).
- **Drop rule.** Only settings with all 5 S2 folds done can win, so one failed fold already removes a setting from the selection. A setting that fails on 2 folds is also marked `dropped`. Then continue. Do not stop the loop. (Text aligned with the code on 2026-11-27; no run failed.)
- **Never.**
  - Do not score or open test edges.
  - Do not compute test curves.
  - Do not run `aim1_eval.py` before S3.
  - Do not edit `splits.csv`, the step 0 outputs or the fixed flags.
  - Do not change `sweep_configs.csv` after the first run.

**`/loop` prompt** (use Sonnet; see the model note in the log). Run it from `VCI_FHNN/`.
```
/loop Monitor the Aim 1 FHNN sweep (scripts/run_sweep.py, conda env vci-fhnn).
The sweep has 150 S1 settings and keeps the top 8 plus cfg00 for S2.
Each iteration:
1. Run: conda run -n vci-fhnn python scripts/run_sweep.py status
2. If the first line is "SWEEP NOT RUNNING" and status does not show "Proposed winner",
   start this command in the background:
   conda run -n vci-fhnn python scripts/run_sweep.py run --workers 4 --max-hours 12
   If it prints "ALREADY RUNNING", do nothing. This is not an error.
3. If a run failed or gave NaN, read logs/fhnn/sweep/<run>/stdout.txt and report the error.
4. Report one line: S1 done/total, S2 done/total, and the best validation ROC-AUC so far.
Stop the loop when one of these occurs:
- status shows "Proposed winner" (S2 is complete),
- run_sweep.py prints "STOPPED",
- 12 hours pass.
Do not run "freeze". Do not score test edges. Do not edit the scripts, the config or splits.csv.
Do not start a second sweep. Do not start training runs by hand.
When you stop, report the S1 statistics, S2 statistics, Paired differences and
Candidates sections of results/aim1/sweep/sweep_summary.md.
```

**Outputs:** `sweep_configs.csv`, `sweep_log.csv`, `sweep_summary.md`, `s1_ranking.csv`, `s1_flag_effects.csv`, `s2_per_fold.csv` and `s2_summary_extended.csv`. The summary has the S1 ranking and statistics, the S2 mean ± SD over folds, the winner of each fold, the paired differences, the one-SE candidates, and the winner compared with the baseline. **Fig. S1 (supplement):** validation AUC for each setting. S1 values show as dots. S2 values show as mean ± SD bars. These files hold only aggregate numbers. Thus they can go into the wiki and into the report as "what we tried".

## Aim 2: MoCA classification
**Input**
- Labelled set L: VCI subjects with a visit-1 recording and a 1-month MoCA: **71 subjects** (Step 0 with labels, 2026-11-25). Target: binary normal vs impaired (severe has only 4).
- Their **full** visit-1 graphs from `adj_top5.npy`. No edges are masked here, because Aim 2 embeds the whole graph.
- The 5 frozen fold encoders from Aim 1; `splits.csv`; `labels.csv`.

**Method**
1. `aim2_embed.py`: for each fold $k$, encode **all** subjects in L with encoder $k$ (train and test subjects share its frame) → $Z \in \mathbb R^{|L|\times 90\times 3}$ (Lorentz). Then derive:
   - radii `dist0(Z)` → 90 features;
   - tangent features `logmap0(Z)[..., 1:]` → 180 features;
   - the product distance $D(s,t)=\sum_i d_{\mathbb H}(z^{(s)}_i,z^{(t)}_i)$ via `cdist` → an $|L|\times|L|$ matrix.
2. `aim2_classify.py`: for each fold $k$, train on L outside fold $k$ and test on L inside it. It fits the four pre-specified models in the table below. Every fitted object (scaler, median, grid search) sees only the training part of the fold.
3. Pool the out-of-fold predictions. Compute:
   - balanced accuracy and macro-F1, with the per-fold SD;
   - a 95% CI from a class-stratified bootstrap over subjects;
   - the summed confusion matrix;
   - per-site balanced accuracy;
   - permutation p from 1000 label shuffles **within site**, refitting only the classifiers (the encoders are label-free), Holm-corrected over M1–M4.
4. Fig. C: map fold-1 embeddings to the Poincaré disk (`lorentz_to_poincare`). Plot the per-region mean over subjects, coloured by functional subnetwork. No single-subject plots.

**Aim 2 models** (step 2; tuning by inner 3-fold CV on the training part)

**Priority order (user decision 2026-11-25, before any Aim 2 result): M3 (primary) → M1 → M4 → M2.** The IDs stay the same. The earlier plan had M1 as primary. This is a deviation from [[final-project-study-design]] (H2 named radii + RF). Log it in the report. Holm over all 4 models does not depend on the order.

| Priority | Model | Features | Classifier | Tuning |
|---|---|---|---|---|
| 1 | **M3 (primary)** | product distance | SVM, `kernel="precomputed"`, $K=\exp(-\lambda D/\text{median}(D_{\text{train}}))$, balanced | λ ∈ {0.1, 0.3, 1, 3, 10}, C ∈ {0.1, 1, 10} |
| 2 | M1 | radii | random forest, 500 trees, `class_weight="balanced"` | none |
| 3 | M4 | tangent features | L2 logistic regression, standardised, balanced | C ∈ {0.01, 0.1, 1, 10} |
| 4 | M2 | radii | RBF-SVM, standardised, balanced | C ∈ {0.1, 1, 10} |

**Output**

| File | Content |
|---|---|
| `results/aim2_fhnn_predictions.csv` | **Local only** (coded IDs + labels): subject, fold, site, true class, predicted class, per model |
| `results/aim2_fhnn_summary.csv` | M1–M4: balanced accuracy [95% CI] ± fold SD, macro-F1, permutation p, Holm p, per-site balanced accuracy |
| Fig. B | Balanced accuracy for M1–M4 with CIs, chance line and the permutation null |
| Confusion matrix | M3 (primary), summed over folds. Also M1 for the team table |
| Fig. C | Group-average Poincaré disk |

**Implementation and results (2026-11-26).** Code: [[impl-aim2]]. Full results: [[results-aim2-alpha]].
- `aim2_embed.py` embedded the full visit-1 graphs of the 71 subjects with the 5 frozen `cfg36` encoders. All checks passed (constraint error at most 3.1e-5, no test subject seen by its encoder).
- `aim2_classify.py` has two tasks (user decision 2026-11-25/26):
  - `current`: the 1-month class, 71 subjects.
  - `moca6m`: regression of the 6-month MoCA score from the visit-1 graph, then a cut at 26 (a prediction ≥ 25.5 is normal). 52 subjects. The 1-month MoCA is only a reference, not an input.
- **`current`:** no model beats chance. M3 (primary) 0.560 [0.455, 0.663], p = 0.197. M1 0.486, M4 0.441, M2 0.466.
- **`moca6m`:** M3 (primary) 0.458 (its predictions shrink to the mean, so it calls almost everyone normal). M1 0.653 (p = 0.035, Holm 0.105). **M4 0.681 [0.545, 0.819], p = 0.012, Holm 0.048.** M2 0.517. R² is about 0 or negative for every model.
- Sensitivity / specificity (impaired = positive): `moca6m` M4 0.50 / 0.86, M1 0.50 / 0.81, M3 0.00 / 0.92. `current` M3 0.31 / 0.81. Full tables with accuracy and F1: [[impl-aim2]]. 95% CIs for `moca6m` (`aim2_threshold_metrics.py`): M4 sensitivity 0.50 [0.25, 0.75], specificity 0.86 [0.75, 0.97], F1 0.55 [0.32, 0.76]; the 1-month MoCA reference sensitivity 0.75 [0.50, 0.94], F1 0.73 [0.55, 0.88]. `impairment_accuracy` (predicted and true 6-month score on the same side of 26): M3 0.654, M1 0.692, M4 0.654, M2 0.692, references 0.769; all-normal rule 0.692.
- The reference "linear regression on the 1-month MoCA" gives 0.806, and "carry forward the 1-month class" gives 0.764. Both are above every brain model.
- Reading: weak evidence for a prognostic signal, and the primary model fails in both tasks. Across both tasks (8 tests), the M4 result would not survive Holm. The next checks are listed on [[impl-aim2]].

**Exhaustive tuning and nested check (2026-11-26).** Code: [[impl-aim2-tune]]. Full results: [[results-aim2-alpha]].
- User decision: ignore the risk of overfitting, search large grids (M4 → M1 → M2 → M3, 18,982 settings for both tasks) and keep the best pooled out-of-fold balanced accuracy over the 5 folds. No inner CV, no permutation test. The maxima are optimistic.
- Optimistic best: `current` M4 0.650, M2 0.650, M1 0.633, M3 0.616. `moca6m` M3 0.781 (AUC 0.83; predicted scores −34 to 87, so not valid MoCA values), M2 0.729, M1 0.694, M4 0.684. Grid medians 0.50, and 1–3 settings at each best value.
- Nested check (setting chosen inside each outer training fold): `current` M4 0.475, M2 0.447, M1 0.519, M3 0.506. `moca6m` M4 0.573, M2 0.635, M1 0.618 (added 2026-11-27), M3 0.622. Most of the gain is selection bias. Report the nested or pre-specified values as estimates.
- AUC with 95% CI, PPV and NPV for every estimate (added 2026-11-27): `current` pre-specified AUC 0.43–0.59 (every CI contains 0.50); `moca6m` M4 0.69 [0.52, 0.85], M1 0.69 [0.53, 0.84]; 1-month MoCA references 0.84–0.86. Full tables: [[results-aim2-alpha]].

**Theta band (G1, exploratory, 2026-11-26).** Code: [[impl-theta-band]]. Full results: [[results-aim1-theta]], [[results-aim2-theta]].
- Sweep → `cfg97` frozen (S2 mean 0.9692). Test ROC-AUC (mean per graph) 0.9661 [0.9624, 0.9697] against `cfg00` 0.9571 and the template 0.9910.
- **Decision (recorded 2026-11-27):** theta had its own sweep and its own winner (`cfg97`, `fhnn_tuned_theta`). The earlier plan said A2 reuses the alpha winner with no new tuning. The alpha winner `cfg36` ranked 24 of 150 in the theta S1.
- Aim 2: no model beats chance in either task, pre-specified (best `moca6m` M4 0.608, p = 0.096) or nested (0.42–0.58). Every AUC CI contains 0.50.
- Since 2026-11-27 theta has every alpha analysis (Run 0 with `--band Theta`, Stage A figures, Aim 1 threshold metrics, all Aim 2 metric tables), and the result pages of both bands have the same tables.

**Subnetwork features only (F4 and a 52-ROI variant, 2026-11-27).** Code: `src/subnetworks.py`, `aim2_classify.py --features` ([[impl-aim2]]). Full results: [[results-aim2-subnetworks]].
- Baker's 8 subnetworks (supplement map, SN = 12 ROIs; 52 ROIs, overlaps kept). The VCI ROI order is the AAL1 order (checked).
- Alpha `moca6m`: M4 on the 52 subnetwork ROIs BA 0.729 [0.59, 0.86], AUC 0.76, Holm p 0.016 (90 ROIs: 0.681, Holm 0.048). Same model and task as the earlier signal; with all 24 alpha tests about 0.10 (Bonferroni). Not yet checked with nested selection.
- Alpha `current` and all of theta: at chance. The 8 subnetwork means (F4) do not classify above chance in either band.

## Alternatives to test
The **primary pipeline** is alpha (decision 2026-11-25), PLV, top 5%, `dim = 3`, fixed curvature, M3 (product-distance kernel SVM; changed from M1 on 2026-11-25). It is the confirmatory result. Everything below is exploratory and searches for the best-performing pipeline. With 71 labelled subjects, that search has to be done carefully, or the "best" result will mostly be luck: see the selection protocol after the tables.

**What the data files contain** (format check, 2026-11-25): every MAT file has 5 bands, delta 2–4, theta 4–8, alpha 8–12, beta 12–30 and gamma 30–55 Hz, each with two 90 × 90 matrices. `plv_rms` is the PLV. `ciplv_rms` is the corrected imaginary PLV, which ignores zero-lag coupling and is therefore far less affected by source leakage *(background)* ([[meg-functional-connectivity]]). Both are symmetric and non-negative with no off-diagonal NaNs. ciPLV values are small (about 0.05–0.27), but top-k thresholding is rank-based, so the scale does not matter.

### A. Graph construction (each level needs new FHNN training)

| ID | Factor | Levels | Why |
|---|---|---|---|
| G1 | Band | **α** (primary), then θ (first alternative), δ, β, γ | The original pipeline used alpha. The proposal text says theta, so theta is tested next. Post-stroke slowing is often reported in the slower bands *(background)*. Treat gamma with caution: MEG gamma is prone to muscle artefact |
| G2 | Connectivity measure | **PLV** (primary), ciPLV | ciPLV removes spurious zero-lag coupling from source leakage, so its edges are more likely to be genuine |
| G3 | Edge density (top k% per subject) | **5%** (200 edges), 10% (400), 15% (601), 20% (801) | 5% may leave nodes isolated. One-hot features still embed them, but they receive no messages. Log the fraction of isolated nodes at each density |

### B. Encoder (label-free, so it can be tuned on validation edges)

| ID | Factor | Levels | Note |
|---|---|---|---|
| E1 | Embedding size `dim` | **3**, 8, 16 | Larger `dim` gives more coordinate features (bigger risk of overfitting at n = 71). Radii stay at 90 |
| E2 | Curvature | **fixed (c = 1)**, learned | If learned, replace `cdist`/`dist0` with the $k$-aware formulas ([[hyperbolic-embedding-classifiers]]) |
| E3 | Pretraining set | **VCI + MCI**, VCI only | Does the extra MCI cohort help? |
| E4 | Training settings (lr, dropout, weight decay, margin, decoder r/t, clipping, schedule, attention) | See [[#Aim 1 hyperparameter sweep]] | Chosen by validation-edge AUC on the validation subjects. Never by test results or labels. Done once on the primary configuration; the other configurations reuse the winner |

### C. Aim 2 features (cheap: no retraining)

| ID | Features | Size |
|---|---|---|
| F1 | **Radii** (primary) | 90 |
| F2 | Tangent vectors (`logmap0`) | 90 × `dim` |
| F3 | Product geodesic distance (for kernel and kNN models) | n × n |
| F4 | Mean radius per functional subnetwork (the original VCI feature) | 8; needs the AAL → subnetwork map: Baker's map is in [[functional-subnetwork-definitions]] (52 of 90 ROIs, overlapping). **Run 2026-11-27** (`--features subnet_means`): at chance in both bands ([[results-aim2-subnetworks]]) |
| F5 | Global hierarchy summary: mean, SD and skew of the radii | 3 |
| F6 | Multi-band: F1 concatenated over the bands of one measure (late fusion of separately trained encoders) | 90 × bands |

### D. Aim 2 classifiers (cheap)

| ID | Classifier | Why it is a reasonable candidate at n = 71 |
|---|---|---|
| C1 | **Random forest** (primary) | Robust, few settings, handles nonlinearity |
| C2 | RBF-SVM | The proposal's second classifier |
| C3 | Geodesic Laplacian-kernel SVM (F3) | Uses exact hyperbolic distances |
| C4 | L2 logistic regression | Strong linear reference |
| C5 | L1 / elastic-net logistic regression | Sparse: selects a few regions, so it is interpretable |
| C6 | Shrinkage LDA (Ledoit–Wolf) | Designed for more features than samples |
| C7 | kNN on geodesic distance (k = 3, 5, 7) | Purely geometric, almost no fitting |
| C8 | Extra-trees | A lower-variance random forest |
| C9 | Gradient boosting (`HistGradientBoostingClassifier`) | Included for completeness; expect overfitting at this n |
| C10 | TabPFN (optional) | Pretrained small-data classifier. Needs `pip install tabpfn` and a weight download; ≤ 500 features ([[final-project-literature-search]]) |

### E. Target

| ID | Target | Note |
|---|---|---|
| T1 | 3-class or binary, by the Step 0 rule | Primary |
| T2 | Continuous 1-month MoCA, regressed (ridge, SVR, RF regressor) | Uses the full score rather than a class. Report MAE and Spearman ρ, then threshold the predictions at 26 / 19 to get classes |

### F. Site harmonization
**Why:** there are three sites with different MEG systems, and site is tangled with cohort. UTH (Elekta) has VCI and MCI subjects, JHU (KIT) has only VCI, and UTSW has only MCI. Per-subject top-k thresholding already removes each recording's overall connectivity level. It does not remove site-specific *spatial* patterns, such as those caused by sensor layout or leakage geometry, and those patterns change which edges are strongest.

| ID | Method | How | Note |
|---|---|---|---|
| H0 | None (**primary**) | Per-subject top-k only | — |
| H1 | **Edge-wise z-score within site**, before thresholding | For every edge: $(x-\mu_{\text{site}})/\sigma_{\text{site}}$ | **Caveat:** this removes the group-average architecture. Top-k then keeps the edges that are unusually strong *for that site*, not the strongest connections. Hubs that everyone shares disappear, so the hierarchy FHNN is meant to capture may weaken |
| H2 | Edge-wise site standardisation, **rescaled to the pooled distribution** | $x' = \frac{x-\mu_{\text{site}}}{\sigma_{\text{site}}}\,\sigma_{\text{pool}}+\mu_{\text{pool}}$ | Removes site location and scale but keeps the shared architecture. Equivalent to ComBat without empirical Bayes or covariates |
| H3 | **ComBat** on the 4005 edge values | `neuroHarmonize`: `harmonizationLearn` on training recordings, `harmonizationApply` on test recordings | Empirical Bayes shrinks the per-site estimates, which helps with sites of about 35–60 subjects. Needs `pip install neuroHarmonize`. Do **not** add MoCA as a covariate: the test subjects' labels are unknown |
| H4 | Feature-level z-score within site (Aim 2 only) | z-score F1/F2 per site, using the outer-training VCI subjects of that site | No retraining. Can be combined with H0–H3 |

**Rules**
- **Fit on training subjects only.** Site means, SDs and ComBat parameters come from the training subjects of each outer fold and are then applied to that fold's test subjects. H1–H3 therefore produce one adjacency file per fold: `adj_{measure}_{band}_{density}_{harm}_fold{k}.npy`.
- **One recording per subject** when estimating site statistics (the earliest visit). Otherwise JHU subjects with four visits count four times.
- **Grouping key = site (scanner).** At JHU and UTSW, site equals cohort, so H1–H3 also remove the VCI-vs-MCI difference. That is harmless for label-free pretraining, but state it.
- **Check class × site first (Step 0 counts).** If the impaired proportion differs between UTH and JHU, within-site normalisation also removes that part of the label signal. A result that survives harmonization is then the more defensible one. Say which applies.

**Does it work? Two diagnostics** (not baselines; they test the harmonization itself)
1. **Site prediction:** with the same folds and classifier, predict site (UTH vs JHU, VCI visit 1) from the radii before and after harmonization. Harmonization should pull balanced accuracy toward 0.5.
2. **Signal kept:** Aim 1 AUC should not collapse, and Aim 2 balanced accuracy is reported for H0–H4 side by side.

### G. FHNN architecture variants (FHNN+, Aim 1 only)
**Why:** the sweep tunes training settings, not the model. These variants change the model to raise the link-prediction score. The primary FHNN stays unchanged, for three reasons:
1. The proposal compares FHNN with the other encoders, and a change to FHNN alone mixes better geometry with better engineering.
2. Some variants move information from the embedding into the decoder, so the radii that Aim 2 uses can lose meaning.
3. Aim 1 freezes on Dec 1.

| ID | Variant | What it adds | Leakage rule | Aim 2 effect |
|---|---|---|---|---|
| AR1 | 3 layers with a residual connection | Capacity and a wider receptive field | — | Embedding only, so radii keep their meaning |
| AR2 | `dim` 8, 16 | Capacity: 90 regions in a 2-D hyperbolic plane is tight | — | Same as Stage D (E1). Do not run it two times |
| AR3 | Weighted message passing | The PLV weights of the **training** edges, in place of 0/1 adjacency | Weights of `adj_train` edges only. Held-out pairs have weight 0 | Embedding only |
| AR4 | Structural node features | Degree and clustering coefficient, concatenated with the one-hot features | From `adj_train` only | Embedding only |
| AR5 | Node bias in the decoder | logit $= (r - d^2)/t + b_i + b_j$. Captures hub regions directly | — | $b_i$ can absorb hub strength that the radius would otherwise carry |
| AR6 | Common-neighbour decoder | A small MLP on [$d^2$, CN, AA] for each pair | CN and AA from the graph's own `adj_train` | Part of the score is outside the embedding |
| AR7 | Group-template prior | logit $+= w \cdot \mathrm{logit}(\text{template}_{ij})$, with $w$ learned | Template as in the sweep's reference AUCs: training subjects of fold $k$ without the validation subjects, recomputed for each fold | The encoder learns only the subject's difference from the template |

**Do not do**
- Raw PLV rows as node features. They contain the values of the held-out pairs, so they leak the answer. Even with these pairs masked, the task changes to "reconstruct the threshold".
- Mixed-curvature product spaces. They cost much and the gain is uncertain.

**Decision rule** (uses the dry-run and S2 learning curves)
- Train AUC − validation AUC ≤ 0.02, and both are below the template AUC: the model underfits. Do AR1 and AR2 first.
- Train AUC − validation AUC > 0.05: the model overfits. Do not add capacity. The sweep already tunes the regularisation. Do AR3–AR7.
- Between these values: do AR3–AR7, then AR1.

**Protocol (Stage F)**
1. Use the sweep winner's settings and the primary configuration. Keep the folds, pairs and objective of the sweep.
2. Screen AR1 and AR3–AR7 on fold 1 (6 runs). Keep the 2 best by validation AUC.
3. Run the 2 best on folds 1–5 (10 runs). Select the best by mean validation AUC. Score test pairs only after this choice.
4. Report each kept variant next to the primary FHNN and the matching reference: the template for AR7, CN and AA for AR6. The gain of AR5–AR7 counts only above its reference.
5. Apply AR3–AR7 to GCN-GAE too, if time permits. Otherwise label them "FHNN only".
6. Aim 2 uses the primary FHNN encoders. AR1, AR3 and AR4 keep the embedding as the whole model, so Aim 2 can add them to the nested selection as extra graph configurations, if time permits.

**Code:** AR1 needs fix 14. AR3 needs a weighted `adj_train` file from Step 0 (PLV values on the training edges). AR4–AR7 are new options in `aim1_train_fold.py` (`--node-feats`, `--decoder {fd,fd_bias,fd_cn,fd_template}`).

### Selection protocol: how to pick the best without fooling ourselves
With a balanced-accuracy SD of about 0.07, taking the best of 100 near-null pipelines would score around 0.5 + 2.5 × 0.07 ≈ 0.67 by luck alone *(background: the expected maximum of 100 independent normal draws is about 2.5 SD; correlated pipelines inflate less, but the effect remains)*. So:

1. **Aim 1, per graph configuration.** Train FHNN in the 5 outer folds for each graph configuration (G1 × G2 × G3 × H0–H3). Choose E1–E4 by **validation-edge AUC** on the validation subjects; this uses no labels. Report Aim 1 for every configuration. Compare bands and measures **at a fixed density**: AUC at different densities measures different tasks, so do not use Aim 1 to choose a density.
2. **Aim 2, nested selection.** Outer loop = the same 5 folds. Inside outer fold $k$, a stratified 4-fold inner CV on the outer-training subjects scores every (graph configuration × feature-level harmonization H4 on/off × feature × classifier × hyperparameters) combination. The best inner balanced accuracy wins; it is refit on all outer-training subjects and predicts the outer test fold. The fold-$k$ encoders never saw the outer test subjects and use no labels, so the inner loop only refits classifiers and is cheap.
3. **Report three things**, and keep them apart:
   - **(a) Confirmatory:** the primary pipeline, with its permutation p.
   - **(b) Best-pipeline estimate:** the nested-CV result. This is the honest answer to "what is the best we can do?" Get its p-value by rerunning the whole inner selection on shuffled labels (200 permutations is enough for p ≈ 0.005 resolution). Also report which configuration each outer fold selected, as a measure of stability.
   - **(c) Exploratory map:** a heatmap of balanced accuracy over band × density (one per measure), using the best feature/classifier in each cell. Label it exploratory. Its maximum cell is optimistic by construction and is **not** the result.

### Compute budget (staged)
Each graph configuration costs 5 FHNN runs (one per outer fold). Measure the time per run in the fold-1 dry run, then:

| Stage | Configurations | FHNN runs | When |
|---|---|---|---|
| S | Aim 1 hyperparameter sweep on the primary configuration (S1: 150 + S2: 45) | 195 | Started Nov 25 16:39; about 3 hours |
| 0 | Original reference: unchanged code, 29 files, α, global threshold | 1 | First, 2026-11-25 |
| A | Primary (α, PLV, 5%) with the sweep winner, trained again with test curves | 5 | By Dec 1 (Aim 1 milestone) |
| A2 | θ, PLV, 5% (first alternative); done with its own sweep (`cfg97`) | 5 | Right after Stage A |
| F | FHNN+ architecture variants (G: AR1, AR3–AR7) on the primary configuration | 16 | Dec 1–3, background |
| B | Remaining bands × 2 measures at 5% (8 new) | 40 | Dec 1–2, background |
| C | 10 / 15 / 20% for α with PLV and ciPLV | 30 | Dec 2–3, background |
| D | E1–E3 variants on the primary configuration (dim 8, 16; learned c; VCI only) | 20 | Dec 2–3, if time |
| E | H1–H3 site harmonization on the primary configuration (H4 needs no runs) | 15 | Dec 2–3, background |

About 326 runs in total (195 sweep + 5 Stage A + 16 FHNN+ + 110 alternatives). The sweep takes about 11 CPU hours. The other 131 runs, at ≤ 5 min each, take about 11 CPU hours *(estimate)*. The total is about 22 CPU hours, which fits in one or two days with 4 runs in parallel. If runs are slower, drop Stage D first, then the 15% level, then H1 (keep H2 and H3). The sweep runs only on the primary configuration; stages A2–E reuse its winner.

**Code changes:** `step0_build_dataset.py` takes `--band`, `--measure`, `--density` and `--harmonize {none,zsite,zpool,combat}`, and writes `adj_{measure}_{band}_{density}.npy` (or one file per fold when harmonizing). `step2` takes a `--graph-config` tag so that logs and results are keyed by configuration. `study_config.yaml` lists the grid. `aim2_classify.py` gains the nested loop, the C1–C10 / F1–F6 registry, the H4 option and the site-prediction diagnostic.

**Report wording:** the proposal states that the main analysis uses theta, but the team chose **alpha** as the primary band (2026-11-25). Change the band sentence in the final report to alpha, and give the reason: alpha is the band the original pipeline used. Present theta and the other bands as exploratory alternatives with nested selection.

## Environment
Conda env **`vci-fhnn`** (Windows, created 2026-11-25 from `fhnn_vci_public/environment_576.yml`): Python 3.10, torch 2.5.1 (CPU), geoopt 0.5.0, NumPy 1.26.4, SciPy 1.10.1, scikit-learn 1.7.0, pandas 2.3.0, matplotlib, seaborn, networkx, statsmodels, pyyaml, tqdm, ipykernel, neuroHarmonize 2.5.2 (with neuroCombat). The core versions match the older `fhnn` env. Smoke test passed: all imports work; the FHNN `Lorentz` manifold keeps points on the hyperboloid; `dist0` equals the tangent norm; `logmap0` inverts `expmap0`; and a neuroHarmonize learn/apply round trip removes a synthetic site shift. TabPFN (C10) is not installed. Run `pip install tabpfn --dry-run` first to make sure it would not change torch, NumPy or scikit-learn.

## Repository layout
The new work lives in its own workspace, `VCI_FHNN/` (created 2026-11-25 as `project/yash_analysis/`; moved 2026-11-27). The Pantazis repo sits inside it as `VCI_FHNN/fhnn_vci_public/` (git-ignored, never modified). The model code stays in `fhnn_vci_public/` and is imported via `sys.path`. Only `step2_train_graph_iteration.py` needs in-repo edits (`--fold`, `--splits-file`, best-model save, grad clip, scheduler, held-out validation edges), or a wrapper in `VCI_FHNN/scripts/aim1_train_fold.py`.
```
VCI_FHNN/
  README.md                      layout, paths, data rules, environment
  .gitignore                     data/, logs/, *.npy, *.mat, *.pth, local predictions
  config/study_config.yaml       every frozen choice (written; target = TBD until Step 0)
  scripts/                       step0_build_dataset.py, aim1_train_fold.py, aim1_sweep_configs.py, aim1_reference_auc.py, plot_curves.py, aim1_eval.py,
                                 aim2_embed.py, aim2_classify.py   (not written yet)
  src/                           shared helpers (I/O, splits, metrics, bootstrap)
  notebooks/                     exploration only
  data/interim/, data/labels/    local only: arrays, manifest, splits; labels.csv from the data owner
  logs/fhnn/fold{k}/             best_model.pth, log.txt, config.json
  results/aim1/, results/aim2/   score and summary CSVs (aim2 predictions local only)
  figures/                       Figs. A, B, C
```

## Schedule (to the proposal milestones)

| Date | Work |
|---|---|
| Nov 25 | **Run 0** (original reference) |
| Nov 25–26 | Code fixes 1–9 and 11–13; Step 0; class counts → target; freeze `study_config.yaml` |
| Nov 25 | Fold-1 dry run (**done**) |
| Nov 26–27 | Code fixes 14–15; reference AUCs (template, CN, AA); write `sweep_configs.csv` |
| Nov 25–26 | Aim 1 sweep S1 (150 settings) → S2 (top 8 + `cfg00`) via `/loop` (background; started Nov 25 16:39); read the summary statistics; S3 freeze |
| Nov 29–30 | Stage A: train the winner again on folds 1–5 with test curves; `aim1_eval.py` (test edges, once); bootstrap; Aim 1 summary |
| **Dec 1** | **Aim 1 frozen** (primary configuration); send `aim1_fhnn_scores.csv` to the team; launch Stages F (FHNN+) and B in the background |
| Dec 2–3 | `aim2_embed.py`, `aim2_classify.py` (M1–M4); Stages C–D in the background |
| Dec 4–5 | Permutations, per-site results; nested selection over the alternatives; Figs. B and C, exploratory heatmap; seeds 1–2 if time |
| **Dec 6** | **Aim 2 frozen** |

## Related
[[final-project-study-design]] · [[final-project-proposal]] · [[hyperbolic-embedding-classifiers]] · [[fhnn-vci-code]] · [[final-project]] · [[link-prediction]] · [[small-sample-evaluation]]

## Sources
[[fhnn-vci-code]] · [[project-readme]] · [[ramirez-2025-fhnn-aging]]
