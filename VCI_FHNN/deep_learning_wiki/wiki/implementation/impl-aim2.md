---
title: "Implementation: Aim 2 Embedding and Classification (aim2_embed.py, aim2_classify.py)"
type: implementation
sources: [fhnn-vci-code]
tags: [final-project, implementation, aim2, classification, moca, permutation-test]
updated: 2026-11-27
---

# Implementation: Aim 2 Embedding and Classification

Two scripts do Aim 2 of the plan ([[final-project-implementation-plan]] § Aim 2). `aim2_embed.py` encodes each subject's brain graph with the frozen Aim 1 encoders. `aim2_classify.py` predicts cognitive status from those embeddings. All numbers on this page are aggregate. Part of [[impl-overview]].

## Decisions (2026-11-25/26, user, before any Aim 2 result)
- **Model priority:** M3 (primary) → M1 → M4 → M2. The IDs did not change. This is a deviation from [[final-project-study-design]] (H2 named radii + RF).
- **Two tasks:**
  - `current`: classify the 1-month MoCA class. Impaired (≤ 25) = 1, normal (≥ 26) = 0. 71 subjects (29 impaired).
  - `moca6m`: predict the 6-month MoCA **score** by regression. A prediction that rounds to 26 or more (≥ 25.5) counts as normal. Compare it with the true 6-month class. 52 subjects (16 impaired at 6 months).
- The 1-month MoCA is **not** an input of task `moca6m`. It appears only in two reference rows.
- Rejected targets for the change from 1 to 6 months: "better against worse" (48% of changes are within ±1 point, which is test noise) and "crossed 26" (12 against 40, and it mixes recovery with decline).

## `scripts/aim2_embed.py`
- For each fold k, encoder k (`logs/fhnn/fold{k}/best_model.pth`, the frozen `cfg36` model) encodes the **full** visit-1 graph of all 71 Aim 2 subjects. All 200 edges are input. No edge is hidden, unlike Aim 1. Training and test subjects of fold k share one frame.
- Features for each encoder:
  - `Z`: 90 points on the hyperboloid.
  - `radii`: `dist0`, 90 values.
  - `tangent`: `logmap0(Z)[..., 1:]`, 180 values.
  - `D`: the product distance, the sum over regions of the geodesic distance between two subjects, as a 71 × 71 matrix.
- It reuses `load_model()` from `aim1_eval.py`. No label is read.
- **Checks (all passed):**
  - Constraint error at most 3.1e-5.
  - Finite values, and `D` is symmetric with a zero diagonal.
  - No fold-k test subject was a training or validation subject of encoder k.
  - The mean radius is 1.83–1.97, with a range of 0.03–3.27.
  - The mean radius of encoder-training subjects equals that of test subjects (for example 1.967 against 1.968 in fold 1). No in-sample shift is visible.
  - The region radius profiles of the 5 encoders correlate at 0.79–0.93 (mean 0.86).
- Output: `data/interim/aim2_embeddings_alpha.npz` (local only, has subject keys) and `results/aim2/aim2_embed_summary.json` (aggregate).

## `scripts/aim2_classify.py`

| Model | Features | `current` (classifier) | `moca6m` (regressor) | Grid (inner 3-fold CV) |
|---|---|---|---|---|
| M3 | `D` → K = exp(−λ D / median(D_train)) | SVC, precomputed kernel, balanced | SVR, precomputed kernel | λ ∈ {0.1, 0.3, 1, 3, 10}, C ∈ {0.1, 1, 10} |
| M1 | radii | RF 500 trees, balanced | RF regressor 500 trees | none |
| M4 | tangent, standardised | L2 logistic regression, balanced | ridge | C ∈ {0.01, 0.1, 1, 10} / α ∈ {0.1, 1, 10, 100} |
| M2 | radii, standardised | RBF SVC, balanced | RBF SVR | C ∈ {0.1, 1, 10} |

- Outer folds: `splits.csv` (nested CV, see the next section). Fold k uses encoder k's features. Each scaler, median and grid sees only the training part.
- Regressors fit the 6-month score standardised with the training mean and SD.
- Metrics on the pooled out-of-fold predictions:
  - Balanced accuracy, with a 95% CI from 2000 class-stratified subject bootstraps.
  - Fold SD, accuracy, macro-F1, sensitivity, specificity, PPV, NPV, F1 of the impaired class, per-site balanced accuracy and the confusion matrix.
  - ROC-AUC of a continuous score, with a CI from the same bootstraps (added 2026-11-27). Score = the classifier decision value (SVC, logistic regression) or the forest probability; for `moca6m`, minus the predicted score (so `auc` = `auc_score_vs_class`). The reference rows use minus the 1-month MoCA.
  - For `moca6m` also MAE, R² and Spearman.
- Permutation test: 1000 label shuffles **within site**. The whole pipeline is refitted, including the inner CV. Holm correction over the 4 models of one task.
- Commands:
  ```
  conda run -n vci-fhnn python scripts/aim2_classify.py --task current --jobs 12
  conda run -n vci-fhnn python scripts/aim2_classify.py --task moca6m --jobs 12
  ```
  Each takes about 7–10 min.
- **Windows note:** with `--jobs -1` (24 workers), one run stopped with `TerminatedWorkerError`, a joblib worker crash. It was not a memory problem: 88 GB were free. 12 workers worked.
- Output in `results/aim2/`:
  - `aim2_fhnn_summary_<task>.csv`, `aim2_fhnn_confusion_<task>.csv`, `aim2_fhnn_perm_null_<task>.csv`, `aim2_fhnn_run_<task>.json`.
  - `aim2_fhnn_predictions_<task>.csv` is **local only** (subject keys and labels). Columns `pred_<model>`, `pred_class_<model>` and (since 2026-11-27) `score_<model>`, the continuous score used for the AUC.
- The 2026-11-27 rerun (both bands, both tasks) reproduced every earlier metric and permutation p exactly. It only added the AUC, PPV and NPV columns.

## Cross-validation (nested, by subject)
- **Outer loop: 5 folds** from `splits.csv`. A subject and all of their visits are in one fold. The folds are stratified by cohort × site × 1-month MoCA class. Aim 1 and Aim 2 use the same split, made once with a fixed seed.
- For outer fold k, the classifier trains on the subjects outside fold k and is tested on the fold-k subjects. The features come from encoder k, which never saw the fold-k subjects (Aim 1 trained it on the subjects outside fold k).
- **Seen and unseen subjects.** The classifier's training subjects in fold k were training or validation subjects of encoder k (the encoder saw their graphs, not their labels). The fold-k test subjects were not. The inner CV does not copy this difference. The mean radius is almost the same for the two groups (for example 1.967 against 1.968 in one fold), so the effect seems small.
- **Inner loop: 3 folds** inside the training part. It tunes M3 (λ, C), M4 (C or α) and M2 (C). M1 has no grid. Stratified for task `current`, plain k-fold for `moca6m`.
- The out-of-fold predictions of the 5 folds are pooled, and the metrics come from the pooled set. The fold SD is reported as well.
- Each of the 1000 permutations reruns the whole nested CV.

Fold sizes (subjects / impaired):

| Fold | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Task `current` (1-month class) | 13 / 6 | 14 / 5 | 15 / 6 | 15 / 6 | 14 / 6 |
| Task `moca6m` (6-month class) | 8 / 2 | 13 / 4 | 11 / 2 | 11 / 5 | 9 / 3 |

**Limits**
- **One split, no repeats.** Each encoder belongs to one fold, so another split would need new encoders. A repeated CV of the classifiers alone would use encoders that saw some of the test subjects.
- **Task `moca6m` folds are less balanced.** The stratification used the 1-month class, not the 6-month class. Two folds have only 2 impaired subjects. This is one reason for the large fold SD (about 0.17–0.19).
- **The inner CV is small.** 40–58 training subjects in 3 parts leave about 3–8 impaired subjects in each inner fold, so the tuning choices are noisy.

## Reference rows (task `moca6m`)
Both use the **1-month MoCA score only**, with no brain data. They show what the clinical score already gives.
- **Carry forward the 1-month score (or class):** the predicted 6-month score equals the 1-month score. Nothing is fitted. It is right whenever a subject does not cross 26 (40 of 52).
- **Linear regression on the 1-month MoCA:** in each outer fold, fit *6-month = a + b × 1-month* on the training subjects, predict the test subjects, then apply the same cut as the brain models. The line learns the mean change: low scorers rise a little (regression to the mean, practice effect) and high scorers cannot rise much (ceiling). So a subject at 25 can get a prediction above 25.5. Results: [[results-aim2-alpha]].
- The brain models get only the visit-1 graph, and the references get only the 1-month MoCA. So the comparison asks whether the brain network predicts the 6-month status as well as a 1-month cognitive test. Whether the network **adds** to the 1-month MoCA is next check 2.

## Subnetwork features (`--features`, 2026-11-27)
`aim2_classify.py --features {all, subnet_means, subnet_regions}`. Default `all` = the 90-ROI features above (unchanged). The other two use only Baker's 8 subnetworks ([[functional-subnetwork-definitions]]), from `src/subnetworks.py`:
- `subnetwork_indices()` maps the 26 region names to the VCI `roi_labels.txt` and stops unless each name gives one left and one right ROI and the union is 52 ROIs.
- `subnet_means`: radii = 8 subnetwork mean radii (M1, M2); tangent = 8 subnetwork centroids in the tangent space, 16 values (M4); D = sum over subnetworks of the mean geodesic distance over the subnetwork's regions (M3).
- `subnet_regions`: radii, tangent and D restricted to the 52 ROIs.
- The distances come from the saved coordinates `Z` (hyperboloid, curvature −1); on 90 ROIs they reproduce the saved `D` to float32 rounding.
- Output: `results/aim2[/<band>]/<features>/` with the same files as the 90-ROI run. Command: `conda run -n vci-fhnn python scripts/aim2_classify.py --task <task> --features subnet_regions [--band Theta]`.
- Results: [[results-aim2-subnetworks]].

## Results
Moved to [[results-aim2-alpha]] (alpha), [[results-aim2-theta]] (theta) and [[results-aim2-subnetworks]] (subnetwork features only).

## Helper script `scripts/aim2_threshold_metrics.py`
It refits nothing. It reads the saved out-of-fold predictions of all three estimates and tags each row with `estimate`:
- `protocol`: `aim2_fhnn_predictions_<task>.csv` (this page);
- `nested`: `tune/<task>_nested_predictions.csv` ([[impl-aim2-tune]]);
- `grid_best`: `tune/<task>_best_predictions.csv` (optimistic).

It writes `results/aim2[/<band>]/aim2_threshold_metrics_<task>.csv` with balanced accuracy, sensitivity, specificity, accuracy, precision (PPV), NPV and F1 (impaired), and the ROC-AUC of `score_<model>`, all with 95% CIs (2000 class-stratified bootstraps). For `moca6m` it adds `impairment_accuracy` and the number of predictions in [25.5, 26), for every estimate. Before 2026-11-27 the `nested` and `grid best` rows had no `impairment_accuracy`, because the tune prediction files have no true 6-month score. The script now takes that score from `labels.csv` by subject key, and `aim2_tune.py` now saves `true_moca_6m` in new runs. The rerun changed no other value. Command: `conda run -n vci-fhnn python scripts/aim2_threshold_metrics.py --task <current|moca6m> [--band Theta]`. It has run for both tasks and both bands (2026-11-27).

## Wiki result pages (`scripts/aim2_wiki_build.py`)
[[results-aim2-alpha]] and [[results-aim2-theta]] are generated, so that both bands always have the same tables.
- `scripts/wiki_templates/results-aim2-<band>.md` holds the hand-written text (notes, meaning) and a `{{name}}` slot for each table.
- `scripts/aim2_wiki_tables.py <band>` builds the tables from the result files. It reads the local prediction files only for aggregates (SD and range of the predicted scores).
- Rebuild after any Aim 2 rerun: `conda run -n vci-fhnn python -X utf8 scripts/aim2_wiki_build.py <alpha|theta>` (`--dry-run` prints the page instead).
- **Edit the notes in the template, not in the wiki page.** A rebuild overwrites the page. When a rerun changes the numbers, check that the notes still agree with the tables.

## Exhaustive tuning and nested check
Code: [[impl-aim2-tune]]. Results: [[results-aim2-alpha]] § Exhaustive tuning.

## Next checks (proposed, not run)
1. Task `current` on the same 52 subjects. This tests whether the difference between the tasks comes from the sample.
2. Brain features plus the 1-month MoCA against the 1-month MoCA alone. This asks whether the network adds to the clinical score.
3. Classify the 6-month class directly. This removes the shrinkage problem of M3 and M2.
4. Fig. B (balanced accuracy with CIs and the null) and Fig. C (Poincaré disk) are not made yet.
5. ~~Nested M1 for alpha~~: done 2026-11-27, see [[results-aim2-alpha]] § 5.
6. If the tuned M3 is kept: clip its `moca6m` predictions to 0–30, or limit C, so that its scores are valid.

## Related
[[impl-overview]] · [[impl-aim2-tune]] · [[impl-theta-band]] · [[impl-aim1-eval]] · [[impl-pending]] · [[impl-labels]] · [[final-project-implementation-plan]] · [[hyperbolic-embedding-classifiers]] · [[small-sample-evaluation]]

## Sources
[[fhnn-vci-code]]
