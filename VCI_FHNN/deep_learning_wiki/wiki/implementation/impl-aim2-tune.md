---
title: "Implementation: Aim 2 Exhaustive Tuning and Nested Check (aim2_tune.py)"
type: implementation
sources: [fhnn-vci-code]
tags: [final-project, implementation, aim2, hyperparameter-search, nested-cv, selection-bias]
updated: 2026-11-27
---

# Implementation: Aim 2 Exhaustive Tuning and Nested Check

`scripts/aim2_tune.py` searches a large grid of settings for each Aim 2 model (M4, M1, M2, M3) on the same embeddings, folds and tasks as [[impl-aim2]]. The default mode picks the setting with the best pooled out-of-fold balanced accuracy over the 5 outer folds. That value is **optimistic**, because it is the maximum over hundreds or thousands of settings. The `--nested` mode picks the setting inside each outer training fold only, so its value is not biased by the selection. The nested values are near chance. All numbers are aggregate. Part of [[impl-overview]].

## Decision (user, 2026-11-26)
- "Disregard the risk of overfitting. Get the best possible classifier. 5-fold cross-validation is strong enough. Tune M4 → M1 → M2 → M3 exhaustively."
- So the default mode has **no inner CV and no permutation test**. The best value of each model is a maximum over its grid, not an estimate of performance on new subjects. Report it as optimistic.
- The nested mode was added later (2026-11-26) as a check on the size of this bias.

## Tasks and data
- Same as [[impl-aim2]]: `current` (1-month class, 71 subjects, 29 impaired) and `moca6m` (regress the 6-month score, impaired if the prediction is < 25.5, 52 subjects, 16 impaired).
- Fold k uses the features of encoder k. Each scaler, PCA and kernel median is fitted on the training part of the fold only.

## Grids

| Model | Features | `current` grid | `moca6m` grid | Settings (`current` / `moca6m`) |
|---|---|---|---|---|
| M4 | tangent (180) | scaler × PCA {none, 5, 10, 20, 40} × logistic L2 / L1 / elastic net (l1_ratio 0.1–0.9) × C 10⁻⁴–10³ (15) × class weight | ridge, lasso, elastic net × α 10⁻³–10⁴ (15) | 2100 / 1050 |
| M1 | radii (90) | {RF, extra trees} × trees {300, 1000} × max_features (6) × min_samples_leaf (5) × max_depth {none, 3, 5, 8} × class weight (3) × criterion {gini, entropy} | the same forests, criterion {squared_error, friedman_mse} | 2880 / 960 |
| M2 | radii (90) | scaler × PCA {none, 5, 10, 20} × C 10⁻³–10³ (13) × γ {scale, auto, 10⁻⁵–10¹} × class weight | the same, with SVR ε {0.01, 0.1, 0.3, 0.5} | 3120 / 6240 |
| M3 | product distance D | kernel {Laplace exp(−λD/m), Gauss exp(−λ(D/m)²)}, m = median train distance × λ 10⁻²–10² (17) × C 10⁻³–10³ (13) × class weight | the same, with SVR ε (4) | 884 / 1768 |

- **The Gauss kernel is not a valid kernel here** (code review, 2026-11-27). exp(−λ(D/m)²) on the summed hyperbolic distance is not positive semi-definite: smallest eigenvalue about −0.04 on the training blocks of folds 1 and 3. libsvm still fits it, but the fit is not a proper SVM. The Laplace kernel exp(−λD/m) is PSD in every check (hyperbolic distance is conditionally negative definite). The grid-best M3 uses the Gauss kernel in 3 of the 4 band × task cases, and the nested M3 picks it in most folds. The grid was kept, so the saved results stay valid as a record; see [[results-aim2-alpha]] § 4.
- Ranking: balanced accuracy, then AUC of the decision score, then macro-F1.
- Commands:
  ```
  conda run -n vci-fhnn python scripts/aim2_tune.py --task current --jobs 12
  conda run -n vci-fhnn python scripts/aim2_tune.py --task moca6m --jobs 12
  conda run -n vci-fhnn python scripts/aim2_tune.py --task moca6m --nested --models M4 M2 M3 --jobs 12
  ```
  Options: `--models` (a subset), `--band Theta` (an alternative band, see [[impl-theta-band]]).
- **A run with `--models` replaces only those models** in `<task>_best.csv`, `<task>_best_configs.json` and `<task>_best_predictions.csv`, as the nested mode always did. Fixed 2026-11-27: before, a default-mode run with `--models M1` deleted the other models from these three files. All 4 models were present in every saved file, so no result was lost. Test: a `--reuse-grid --models M3` run on a copy kept M1, M2 and M4 and changed no value.
- **Reuse options (2026-11-27)**, to recompute the metrics without a new search:
  - `--reuse-grid` (default mode): reads the saved `<task>_best_configs.json` for the parameters and the saved `<task>_<model>_grid.csv` for the grid statistics, then refits only the best setting of each model. The grid CSV is not used for the parameters, because it stores mixed columns (for example γ = `scale` or 0.001) as text.
  - `--reuse-choices` (with `--nested`): reads `<task>_nested_choices.json` and refits the saved choice of each outer fold, with no inner search.
  - Both take seconds. On 2026-11-27 they reproduced every earlier class metric exactly. The AUC of alpha `current` changed by at most 0.0008, probably because the elastic-net logistic regression (`saga` solver) has no fixed random seed. Since 2026-11-27 the `liblinear` and `saga` models have `random_state=0`. A new search can therefore give M4 AUCs that differ slightly from the saved files.
- Run time (alpha, 12 workers): about 40 min for both tasks. M1 takes most of it (29 min for `current`). The nested M1 run takes about 65 min for `current` (theta, 20 workers).
- With 24 workers, joblib stopped with `TerminatedWorkerError` (see [[impl-aim2]]). 12 workers worked.

## Nested mode (`--nested`)
- In outer fold k, the script scores every grid setting by a pooled inner CV on the training subjects of fold k only. The inner folds are the other 4 fixed outer folds.
- It picks the best inner balanced accuracy (then AUC, then macro-F1, then the first grid id). It refits that setting on all training subjects of fold k and predicts the fold-k test subjects.
- The pooled outer predictions give an estimate that the selection did not see.
- A run replaces only the models that it scores. The results of other models in the same file stay.
- Nested M1: done for both bands and both tasks (alpha on 2026-11-27: 73 min for `current`, 17 min for `moca6m`, 20 workers).

## Output (`results/aim2/tune/`, or `results/aim2/<band>/tune/`)

| File | Content |
|---|---|
| `<task>_<model>_grid.csv` | every setting: parameters, balanced accuracy, AUC, macro-F1, accuracy, fold BAs |
| `<task>_best.csv` | the best setting of each model: bootstrap CI, AUC with CI, sensitivity, specificity, PPV, NPV, per-site BA, confusion counts, grid median, number of settings tied at the best |
| `<task>_best_configs.json` | the best parameters of each model |
| `<task>_nested.csv`, `<task>_nested_choices.json` | nested results, and the setting chosen in each outer fold |
| `<task>_best_predictions.csv`, `<task>_nested_predictions.csv` | **local only** (subject keys); `pred_`, `pred_class_` and `score_<model>` columns; `true_moca_6m` for `moca6m` (runs after 2026-11-27) |

## Results
- Alpha: [[results-aim2-alpha]] § Exhaustive tuning.
- Theta: [[results-aim2-theta]].

## Related
[[impl-aim2]] · [[impl-theta-band]] · [[impl-overview]] · [[final-project-implementation-plan]] · [[small-sample-evaluation]] · [[hyperbolic-embedding-classifiers]]

## Sources
[[fhnn-vci-code]]
