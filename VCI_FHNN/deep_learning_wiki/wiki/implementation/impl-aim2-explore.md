---
title: "Implementation: Aim 2 Exploratory Models (aim2_explore.py)"
type: implementation
sources: [fhnn-vci-code]
tags: [final-project, implementation, aim2, exploratory, plv, cpm, riemannian, graph-metrics, permutation, maxT, tabular-foundation-models]
updated: 2026-11-29
---

# Implementation: Aim 2 Exploratory Models

`scripts/aim2_explore.py` (with `aim2_explore_wiki_build.py` and `plot_aim2_best_bars.py`) tests more feature types and classifiers for the Aim 2 MoCA tasks. The features come from the visit-1 PLV matrix directly (no FHNN), plus two FHNN anchors. It uses the same subjects, outer folds and metrics as [[impl-aim2]]. It was written after the Aim 2 results were known (user request, 2026-11-27), so it is exploratory. Results: [[results-aim2-explore]]. Part of [[impl-overview]].

## Questions
1. Does the PLV connectivity itself predict MoCA better than the FHNN embeddings?
2. Do other model types help (CPM, Riemannian tangent space, graph metrics, band fusion, ensemble)?
3. For `moca6m`: do the brain features add to the 1-month MoCA?

## Data
- Subjects: the 71 Aim 2 subjects of `aim2_embeddings_alpha.npz` (52 with a 6-month MoCA). The script checks that the theta file has the same subjects and folds.
- PLV: `data/interim/plv_alpha.npy` and `plv_theta.npy`, at the manifest row of each subject's visit-1 recording (one recording for each subject).
- Outer folds: the `fold` column of the embeddings (the same as `aim2_classify.py`). Fold k of the `fhnn_*` features uses encoder k.

## Tasks
| Task | Target | Cut | Scored against |
|---|---|---|---|
| `current` | 1-month class (classifier) | — | 1-month class |
| `current_reg` (new) | 1-month MoCA score (regressor) | prediction < 25.5 = impaired | 1-month class |
| `moca6m` | 6-month MoCA score (regressor) | prediction < 25.5 = impaired | 6-month class |

Regressors fit the score standardised with the training mean and SD (as `aim2_classify.py`).

## Features (label-free, computed once)
| Name | How |
|---|---|
| `edges_<b>` | upper triangle of the PLV matrix (4005) |
| `tangent_<b>` | PLV with unit diagonal, eigenvalues clipped at 10⁻³ × mean eigenvalue (SPD). The `TangentSpace` transformer is fitted in each training fold: reference = log-Euclidean mean of the training matrices; features = upper triangle of logm(ref^-1/2 P ref^-1/2), off-diagonal × √2 (4095) |
| `logm_<b>` | upper triangle of logm(P) of the SPD matrix, off-diagonal × √2 (4095). Input of `mdm` only |
| `strength_<b>` | mean PLV of each ROI (90) |
| `graph_<b>` | strength (90) + Onnela weighted clustering with weights scaled by the max (90) + mean PLV, PLV SD, mean clustering, global efficiency with distance 1/PLV (4) |
| `subnet_<b>` | mean PLV in each block of Baker's 8 subnetworks + the 38 other ROIs: 9 within-block + 36 between-block means (45). Within-block means skip the diagonal. Overlapping subnetworks are kept |
| `*_ab` | alpha and theta concatenated (`edges`, `strength`, `subnet`) |
| `fhnn_tan`, `fhnn_rad` | FHNN tangent (180) and radii (90) of the alpha encoder of the fold |

## Models
Grids are small and fixed. The choice is made by inner 3-fold CV inside each outer training fold (stratified for the classifier). Inner scoring: balanced accuracy (classifier) or MAE (regressor).

| Model | Classifier | Regressor |
|---|---|---|
| `lr` | standardise → L2 logistic, balanced, C ∈ {0.001, 0.01, 0.1, 1} | standardise → ridge, alpha ∈ {1, 10, 100, 10³, 10⁴} |
| `pca_lr` | standardise → PCA {5, 10, 20} → logistic, C ∈ {0.01, 0.1, 1} | → ridge, alpha ∈ {1, 10, 100, 10³} |
| `tan_lr` | `TangentSpace` → `lr` | `TangentSpace` → `lr` |
| `svm` | standardise → RBF SVC, balanced, C ∈ {0.1, 1, 10} | RBF SVR, same C |
| `rf` | random forest, 500 trees, min_samples_leaf 3, balanced | random forest regressor, same |
| `cpm` | CPM (Shen et al. 2017): Pearson r of each edge with the target on the training fold; keep edges with p < {0.001, 0.01, 0.05}; score = sum of positive edges − sum of negative edges; logistic regression on the score | linear regression on the score |
| `ens` | mean probability of `subnet_alpha\|lr`, `graph_alpha\|rf`, `subnet_theta\|lr`, `fhnn_tan\|lr`; impaired if ≥ 0.5 | mean prediction of the same 4 |
| `resid` | — | `moca6m` only: linear regression of the 6-month score on the 1-month MoCA, then standardise → ridge (alpha ∈ {10, 100, 10³, 10⁴}) on the brain features to predict the residual |

The list of family `base` (features, model) pairs is fixed in `model_specs()`: 26 for `current` and `current_reg`, 30 for `moca6m`. The 1-month MoCA linear-regression reference of `aim2_classify.py` is repeated for `moca6m` (family `base` only).

### Family `new` (`--family new`)
Model types not used before, chosen for small n and many features (user request, 2026-11-27). They were chosen after the `base` results were known.

| Model | Classifier | Regressor |
|---|---|---|
| `slda` | shrinkage LDA (lsqr, Ledoit-Wolf), equal priors | — |
| `pls` | standardise → PLS {1, 2, 3, 5} components → logistic (PLS-DA) | PLS regression, same components |
| `mdm` | Riemannian minimum distance to the class mean, on the log-Euclidean vectors `logm_<b>` | — |
| `gp` | standardise → Gaussian process, constant × RBF kernel, fitted by marginal likelihood | same, + white-noise kernel |
| `et` | extra trees, 1000 trees, min_samples_leaf 3, balanced | extra-trees regressor, same |
| `hgb` | histogram gradient boosting: depth 2, learning rate 0.05, 200 iterations, L2 1, min_samples_leaf 5 | same |
| `l1` | standardise → L1 linear SVM, balanced, C ∈ {0.01, 0.1, 1} | lasso, alpha ∈ {0.01, 0.03, 0.1, 0.3} |
| `knn` | standardise → k-NN, cosine distance, k ∈ {5, 9, 15} | same |
| `gnb` | SelectKBest (F test, k ∈ {10, 30, 100}) → Gaussian naive Bayes | — |

- Classifiers with no class weight (`gp`, `knn`, `gnb`) call a subject impaired when P(impaired) ≥ the training fraction of impaired subjects (`PriorThreshold`). Otherwise they would call almost every subject normal.
- `NEW_SPECS` has 25 pairs for `current`. The regression tasks drop `slda`, `mdm` and `gnb` (16 pairs).

### Family `extra` (`--family extra`)
Regression models not used before, for `current_reg` and `moca6m` only. The `/loop` model search added them on 2026-11-27, after the `base` and `new` results were known. They are exploratory.

| Model | Regressor (after standardisation) |
|---|---|
| `enet` | elastic net, alpha ∈ {0.03, 0.1, 0.3} × l1_ratio ∈ {0.2, 0.5, 0.8} |
| `kridge` | kernel ridge, RBF kernel (gamma = 1 / number of features), alpha ∈ {0.1, 1, 10} |
| `bayes` | Bayesian ridge (priors fitted by evidence maximisation, no grid) |
| `huber` | Huber regression (epsilon 1.35), L2 alpha ∈ {0.01, 0.1, 1, 10} |
| `mlp` | MLP, 1 hidden layer of 16 ReLU units, lbfgs, L2 alpha ∈ {0.1, 1, 10}, seed 0 |
| `quant` | median (quantile 0.5) regression, HiGHS solver, L1 alpha ∈ {0.01, 0.1, 1} |

`EXTRA_SPECS` has 17 pairs (mostly `subnet_alpha`, `graph_alpha`, `edges_alpha` and the FHNN features).

Totals: `current` 51 models (16 model types), `current_reg` 59 (19 types), `moca6m` 63 (20 types).

## Statistics
- Metrics come from `aim2_classify.py` (`class_metrics`, `auc_metrics`, `score_metrics`): pooled out-of-fold BA and AUC with 2000 class-stratified bootstrap CIs, sensitivity, specificity, PPV, NPV, per-site BA; MAE, R², Spearman for the regressors.
- Permutation: `--n-perm` label shuffles within site (default 200). Each shuffle refits every model with its inner CV.
- `perm_p` = per-model p. `maxT_p` = (1 + number of shuffles in which the best BA over all models ≥ the observed BA) / (1 + shuffles). In the summary file, it controls the family-wise error over the models of one family.
- **Joint max-T over the families.** Every family uses the same shuffle seeds (20000 + i), so shuffle i has the same label order in every `explore_perm_null_*` file of a task. The wiki builder joins the null files of all families column-wise, takes the best BA of each shuffle, and computes `maxT p (all)` from it. This controls the family-wise error over all models of the task. Use it for any claim.

## Usage
```text
conda run -n vci-fhnn python scripts/aim2_explore.py --task current     [--n-perm 200] [--jobs 22] [--only <substring> ...]
conda run -n vci-fhnn python scripts/aim2_explore.py --task current_reg
conda run -n vci-fhnn python scripts/aim2_explore.py --task moca6m
conda run -n vci-fhnn python scripts/aim2_explore.py --task <task> --family new     # or --family extra (regression tasks)
conda run -n vci-fhnn python -X utf8 scripts/aim2_explore_wiki_build.py      # rebuild results-aim2-explore.md
```
One pass with no permutations takes about 2.5 minutes for each task. 200 shuffles on 20–22 workers take about 30 minutes or more for each task and family. The Gaussian-process models print many convergence warnings. Set `PYTHONWARNINGS=ignore` to keep the stdout file small.

## Output (`results/aim2/explore/`)
| File | Content |
|---|---|
| `explore_summary_<task>.csv` | aggregate metrics of every model |
| `explore_run_<task>.json` | the model list, the ensemble members, run time |
| `explore_predictions_<task>.csv` | LOCAL ONLY (subject keys; git-ignored) |
| `explore_perm_null_<task>.csv` | null BA of every model for each shuffle (git-ignored) |
| `explore_<task>[_<family>]_stdout.txt` | the console output of each run |
| `loop_ledger.csv` | `/loop` model search: one row for each task and model type (family, status, best features by MAE, MAE, BA, AUC, family maxT p) |
| `loop_summary.md` | `/loop` model search summary: one table for each regression task, sorted by MAE, with the joint maxT p |

Families `new` and `extra` add `_new` / `_extra` to every file name. `--only` adds the filter strings to the file names, so a partial run does not replace the full summary.

## Wiki page
`scripts/aim2_explore_wiki_build.py` writes [[results-aim2-explore]] from `scripts/wiki_templates/results-aim2-explore.md`. It fills these slots:
- `{{<task>}}`, `{{<task>_new}}`, `{{<task>_extra}}`: one table for each family, sorted by BA, with `maxT p (family)` and `maxT p (all)`.
- `{{types_<task>}}`: one row for each model type, with its best feature set (by MAE for the regression tasks, by BA for `current`).

Edit the notes in the template, not in the page. When a summary has no permutation columns, the p cells say "pending".

## `/loop` model search (2026-11-27)
A self-paced Claude Code `/loop` (user request) ran the model search for the two regression tasks. Each run of the loop did one step, then scheduled the next run. A background job that ended also started the next run.

**Goal:** test at least 15 model types (estimator names) on `current_reg` and on `moca6m`. The same estimator on other feature sets counts as one type.

**Rules given to the loop:**
- Use `aim2_explore.py`. Keep its subjects, outer folds, inner CV, permutation seeds and metrics.
- Do not change or delete existing result files.
- Read only `explore_summary_*.csv`, `explore_run_*.json` and `*_stdout.txt`. Do not open `explore_predictions_*.csv` or files in `data/`.
- Do not commit or push.
- If a job fails: read the end of its stdout, fix the cause and try one more time. After a second failure, mark the job `failed`. After 3 failures in a row, stop and report.

**Ledger:** `results/aim2/explore/loop_ledger.csv`, one row for each task and model type. Columns: `task`, `model_type`, `family`, `status` (done / running / failed), `best_features` (the feature set with the lowest MAE), `MAE`, `BA`, `AUC`, `maxT_p` (family max-T), `source_file`, `date`.

**Steps of each run:**
1. If there is no ledger, make it from the `explore_summary_<task>.csv` files.
2. For each `running` row: if the job still runs, end this run. If the job stopped, set the row to `done` or `failed` and copy the metrics from the summary file.
3. Count the `done` types of each task. If both tasks have 15 or more, go to step 5.
4. Start the next job:
   - If a task has no family `new` results, run family `new`.
   - If family `new` is done and there are still fewer than 15 types, add family `extra` to the script. Then run a smoke test (`--n-perm 2 --only <model>`), then the full run in the background.
   - Add a `running` row and end this run.
5. Write `loop_summary.md`: one table for each task, sorted by MAE, with the max-T p over all families of the task. Compare the best model with the FHNN Aim 2 results, and for `moca6m` also with the 1-month MoCA reference. State that the search is exploratory. Then stop the loop.

**What happened** (local time, 2026-11-27):

| Time | Step |
|---|---|
| 19:45 | Before the loop: the family `new` jobs for `current`, `current_reg` and `moca6m` (200 shuffles, 22 workers) were queued after the `base` `moca6m` job, for the request to try other classifiers |
| 19:53 | Loop start. The ledger was made from the `base` results: 7 done types for `current_reg`, 8 for `moca6m` (with `resid`). The family `new` types were marked `running` |
| 19:53–21:38 | 5 runs. Each found the family `new` job still running and waited (fallback check every 30 minutes) |
| 21:47–22:05 | Family `new` ends (`current` 21:47, `current_reg` 21:57, `moca6m` 22:05). Its end started the next run: 6 regression types added to each task (`pls`, `gp`, `et`, `hgb`, `l1`, `knn`), so 13 and 14 types, fewer than 15 |
| 22:07–22:09 | The loop added family `extra` (`enet`, `kridge`, `bayes`, `huber`, `mlp`, `quant`) to `aim2_explore.py`. Smoke test on `moca6m` (`--only quant mlp`, 2 shuffles), then the full run for both tasks (`PYTHONWARNINGS=ignore`) |
| 22:09–23:00 | 2 checks (22:40, 23:00) while `extra` ran (`current_reg`, then `moca6m` from 22:37) |
| 23:00–23:03 | Family `extra` done. Final ledger: 19 types for `current_reg`, 20 for `moca6m`, all `done`, no `failed` row. `loop_summary.md` written, its claims checked against the summary files (wrong numbers corrected), loop stopped |

**Result** (details in [[results-aim2-explore]]): 59 models for `current_reg` and 63 for `moca6m`. No brain-only model passes the joint max-T test. The lowest p is 0.080 (`graph_alpha` + extra trees, `current_reg`). The best brain-only `moca6m` MAE is 2.62 (`subnet_alpha` + `gp`), against 2.12 for the 1-month MoCA alone.

**Notes:**
- The loop did not cover the classification task `current`. Its families `base` and `new` ran outside the loop, from the same queued job.
- The loop added family `extra` after it knew the `base` and `new` results, so this family is exploratory too.
- The ledger keeps the max-T p of one family. `loop_summary.md` and [[results-aim2-explore]] give the joint max-T p over all families.

## Tabular foundation models (`aim2_tfm.py`, 2026-11-29)
Six pretrained tabular foundation models (TFMs) for `current_reg` and `moca6m` (user request, 2026-11-29). A TFM predicts by in-context learning: `fit()` keeps the training rows and `predict()` does one forward pass. There is no fine-tuning and no inner-CV grid: library defaults, seed 0. The models were chosen after the `base`, `new` and `extra` results were known, so they are exploratory. Results: [[results-aim2-tfm]].

**Protocol.** `scripts/aim2_tfm.py` uses the subjects, outer folds, target standardisation, cut (prediction < 25.5 = impaired), metrics and permutation seeds (20000 + i, within site) of `aim2_explore.py`. It imports `build_features`, `get_X` and `CUT` from `aim2_explore.py`, so the features are the same. A check adapter (`tfm_models/_ridge_check.py`, standardise → ridge alpha 100) on `fhnn_tan` gave the same values as FHNN M4. This is only a harness check, not a result.

**Feature sets.** TFMs are made for at most a few hundred features, so the 4005 raw edges are not used directly: `subnet_alpha`, `subnet_ab`, `graph_alpha`, `fhnn_tan`, and `pca20_edges_alpha` (standardise → PCA(20) of the alpha edges, both fitted on the training rows of each fold).

**Adapters.** One module for each model in `scripts/tfm_models/<name>.py`, with `INFO` (package, version, checkpoint, license; copied to the run JSON) and `make_regressor(seed, device)`. Weights come only from the official repository of each model. No cloud inference API is used (the data stays on this machine).

| Adapter | Model | Notes |
|---|---|---|
| `tabpfn` | TabPFN v2 regressor | v2 weights, because the newer package default is gated |
| `tabicl` | TabICL v2 regressor | library defaults (8 estimators) |
| `mitra` | Mitra (AutoGluon) | pure in-context mode, no fine-tuning |
| `tabdpt` | TabDPT 1.3 | |
| `limix` | LimiX-16M | source install with work-arounds (see [[results-aim2-tfm-limix]]) |
| `tabfm` | Google TabFM 1.0 | 2 ensemble members instead of 32 (shared-GPU memory), `--jobs 1` |

Each model page ([[results-aim2-tfm]]) lists the exact version, checkpoint, license and every change from the defaults.

**Environments.** One conda env for each model, cloned from `tfm-base` (Python 3.11, torch 2.6.0+cu124): `C:\Users\yvakilna\envs\tfm-<model>`. Do not run `aim2_tfm.py` in `vci-fhnn` (its torch build is broken on this machine).

**Statistics.** `perm_p` and `maxT_p` (over the 5 feature sets of one model) as in `aim2_explore.py`. `maxT_all_p` joins the null with the `base`, `new` and `extra` nulls of the task (needs 200 shuffles). The wiki builder also joins the nulls of all six TFMs: `maxT p (joint)` covers every explore and TFM model of the task, and `maxT p (brain)` drops the `resid` models, which use the 1-month MoCA.

**Runs.** Each model ran as a detached PowerShell process (`C:\Users\yvakilna\tfm_smoke\<model>\run_full.ps1`), so that a restart of the Claude Code session does not stop it. The runner does `current_reg`, then `moca6m`, and skips a task whose summary file exists. All six ran at the same time on the shared GPU (Quadro RTX 5000, 16 GB), with 2 permutation workers (TabFM `current_reg`: 1, with one retry after a CUDA out-of-memory error). One task took 1.0–3.0 hours (TabFM `current_reg`: 6.7 hours). TabFM `moca6m` ran later from a second runner (`run_moca6m.ps1`, 2 workers), in parallel with `current_reg`, when the GPU had free memory.

```text
C:\Users\yvakilna\envs\tfm-<model>\python.exe -u scripts/aim2_tfm.py --model <model> --task <task> [--n-perm 200] [--jobs 2] [--device cuda]
conda run -n vci-fhnn python -X utf8 scripts/aim2_tfm_wiki_build.py [--dry-run]     # rebuild the TFM pages
```

**Output** (`results/aim2/explore/`): `explore_summary_<task>_tfm_<model>.csv`, `explore_perm_null_<task>_tfm_<model>.csv`, `explore_run_<task>_tfm_<model>.json`, `explore_<task>_tfm_<model>_stdout.txt`, and `explore_predictions_<task>_tfm_<model>.csv` (LOCAL ONLY: subject keys).

**Wiki pages.** `scripts/aim2_tfm_wiki_build.py` writes one page for each model (`results-aim2-tfm-<model>.md`) and the hub [[results-aim2-tfm]]. The model notes are in `MODEL_NOTES` in the script. Edit them there, not in the pages.

## Figure
`scripts/plot_aim2_best_bars.py` makes `figures/aim2_best_results_bars.png` and `.pdf`.
- Two panels: the 1-month class (`current`, plus the best `current_reg` model) and the 6-month class (`moca6m`).
- Bars: BA, sensitivity, specificity, F1 of the impaired class, and ROC-AUC for each model. Whiskers: 95% bootstrap CI for BA and AUC. Dashed line: chance (0.5).
- Under each panel: a short description of each model, with its values and corrected p (max-T over all families for the exploratory models, Holm for the pre-specified FHNN models).
- Models: the best exploratory models, the best pre-specified FHNN model of each task (M3, M4), the `resid` model and the 1-month MoCA reference. The model list is fixed in `PANELS` in the script.
- Data: the summary files only (`aim2_fhnn_summary_<task>.csv`, `explore_summary_<task>[_new|_extra].csv`). It uses `load()` of `aim2_explore_wiki_build.py` for the joint max-T p.
- Colors: a categorical palette that passed a color-blindness check (fixed color for each model role in both panels).

```text
conda run -n vci-fhnn python -X utf8 scripts/plot_aim2_best_bars.py [--out figures/aim2_best_results_bars]
```

## Related
[[impl-overview]] · [[impl-aim2]] · [[impl-aim2-tune]] · [[results-aim2-explore]] · [[results-aim2-tfm]] · [[brain-network-graph-metrics]] · [[functional-subnetwork-definitions]] · [[small-sample-evaluation]]
