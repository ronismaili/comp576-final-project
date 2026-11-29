---
title: "Implementation: Scripts Still to Write"
type: implementation
sources: [fhnn-vci-code, project-readme]
tags: [final-project, implementation, aim1, aim2, todo]
updated: 2026-11-27
---

# Implementation: Scripts Still to Write

These scripts are in the plan but not written yet (2026-11-25). The S3 freeze (`cfg36`), Stage A and `aim1_eval.py` are done. This page lists what each one must do and which existing interfaces it must reuse, so its numbers agree with the sweep. Specifications: [[final-project-implementation-plan]] (§ Aim 1, § Aim 2). Part of [[impl-overview]].

## Stage A (done 2026-11-25)
- `cfg36` (from `fhnn_tuned:`) and the baseline `cfg00` were trained on folds 1–5 with `aim1_train_fold.py --with-test` and 3 threads. Folders: `logs/fhnn/fold{k}/` and `logs/fhnn/baseline_cfg00/fold{k}/`.
- All 10 runs match their S2 runs (best epoch and validation AUC, tolerance 1e-4).
- `scripts/aim1_stageA_compare.py` (test curves, paired differences, reproduction check) and `scripts/aim1_stageA_train_val.py` (train against validation) made the figures and tables. Results: [[final-project-implementation-plan]] (§ Stage A result).
- Do not start more than one `conda run` at a time. Ten simultaneous commands collided on conda temp files, and the first launch of folds 2–5 failed.

## `aim1_eval.py` (fix 9): done 2026-11-25, see [[impl-aim1-eval]]
The text below is the original specification.
- Score the stored **test** pairs of each fold's test graphs with that fold's best model. Write one row per pair (`results/aim1/aim1_fhnn_scores.csv`: fold, row, cohort, site, i, j, label, score), then ROC-AUC and AP with 2000 bootstrap resamples of whole graphs; subsets all / VCI / MCI.
- **Reuse:** `fold_graphs()` and `build_graph()` from `src/fhnn_data.py`, so the pairs are identical to training (`split_edges` is seeded by the manifest row).
- **Loading a model:** build the same `LPModel` as in training. Read the settings from the run's `result.json` / `args.json`, call `patch_hidden_dim()` before `LPModel(args)`, and if `learn_rt = 1`, replace `model.dc` with `LearnedFermiDirac.build(...)` before `load_state_dict`. The simplest way is to import these functions from `aim1_train_fold.py`.
- Score the reference predictors on the same test pairs ([[impl-reference-auc]]).

## `aim2_embed.py`: done 2026-11-26, see [[impl-aim2]]
The text below is the original specification.
- For each fold k, encode the **full** visit-1 graph of every Aim 2 subject (71) with encoder k. Aim 2 embeds the whole graph: build the encoder input from all 200 edges, not from `build_graph()` (which hides 15%).
- Features: radii (`dist0`, 90), tangent vectors (`logmap0(Z)[..., 1:]`, 90 × dim), and the product geodesic distance matrix (`cdist` summed over regions) ([[hyperbolic-embedding-classifiers]]). Curvature is fixed at k = 1, where `cdist` and `dist0` are exact.

## `aim2_classify.py`: done 2026-11-26 (tasks `current` and `moca6m`), see [[impl-aim2]]
The text below is the original specification.
- Target: **binary normal vs impaired** (config `aim2.target`; 42 vs 29).
- Models in priority order (user decision 2026-11-25): **M3 (geodesic Laplacian-kernel SVM, primary)**, M1 (radii + RF), M4 (tangent + L2-LR), M2 (radii + RBF-SVM). The config holds this order (`aim2.models`, `aim2.primary`). Fit every scaler and grid inside the training part of each fold.
- Metrics: balanced accuracy, macro-F1, fold SD, subject bootstrap CI, summed confusion matrix, per-site results; 1000 label permutations within site (classifier refit only), Holm over M1–M4.
- Predictions with subject keys stay local (`results/aim2/aim2_fhnn_predictions.csv`, git-ignored).

## `aim2_tune.py`: done 2026-11-26, see [[impl-aim2-tune]]
- Exhaustive grid search (optimistic) and the `--nested` check. Nested M1 for alpha: done 2026-11-27.

## Theta band: done 2026-11-26, see [[impl-theta-band]]
- `--band Theta` for every step, and `aim1_stageA_run.py` for Stage A. Since 2026-11-27 theta also has every alpha analysis (Run 0, Stage A figures, threshold metrics). Other bands (delta, beta, gamma) and ciPLV are not run.

## Related
[[impl-overview]] · [[impl-aim1-training]] · [[impl-aim1-sweep]] · [[hyperbolic-embedding-classifiers]] · [[final-project-implementation-plan]]

## Sources
[[fhnn-vci-code]] · [[project-readme]]
