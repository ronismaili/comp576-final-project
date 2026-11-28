---
title: "Implementation: Aim 1 Evaluation (aim1_eval.py)"
type: implementation
sources: [fhnn-vci-code]
tags: [final-project, implementation, aim1, evaluation, bootstrap, link-prediction]
updated: 2026-11-27
---

# Implementation: Aim 1 Evaluation

`scripts/aim1_eval.py` scores the held-out **test** pairs with the frozen FHNN models and gives bootstrap confidence intervals. It is fix 9 of the code audit: the original code saved only averages, so a graph bootstrap was not possible. Run it **one time**, after the S3 freeze and Stage A ([[impl-aim1-sweep]]). It changes no choice: the models, the settings and the best epochs are already fixed by validation. Part of [[impl-overview]].

## What it scores
The same test pairs for 5 methods. The test pairs are the stored test edges and fixed non-edges of each fold's test graphs (10% of the edges, with an equal number of non-edges).

| Method | Source |
|---|---|
| `fhnn_tuned` | the frozen setting `cfg36`: `logs/fhnn/fold{k}/best_model.pth` |
| `fhnn_cfg00` | the baseline: `logs/fhnn/baseline_cfg00/fold{k}/best_model.pth` |
| `template` | the fraction of fold-k **training** subjects that have the edge (the visits of one subject are averaged first) |
| `CN`, `AA` | common neighbours and Adamic–Adar in the graph's own training adjacency |

## Method
1. For each fold, rebuild each test graph with `build_graph()`. The pairs are identical to training and to Stage A, because the edge split depends only on the manifest row.
2. Rebuild the `LPModel` from the run's `result.json` (same steps as training: `patch_hidden_dim()`, then the learned decoder if `learn_rt = 1`), then load the best-epoch weights.
3. Encode the graph from its training edges only, and score the test edges and non-edges with the Fermi–Dirac decoder.
4. **Metric:** per-graph ROC-AUC and AP, averaged over graphs. This is the same definition as the sweep objective. Each recording is a test graph in exactly one fold, so the 5 folds give 257 graphs. It is **not** one AUC over all pairs together, so the results pages call it "test ROC-AUC (mean per graph)", not "pooled". One AUC over all pairs gives almost the same values (tuned FHNN: alpha 0.9610 against 0.9609, theta 0.9642 against 0.9661). Each graph counts once, so subjects with more recordings count more. The `subject` bootstrap below checks this.
5. **Bootstrap** (2000 resamples, seed 0). The same resample indices serve every method, so the differences are **paired**.
   - `graph`: resample whole graphs. This is the primary interval of the plan.
   - `subject`: resample subjects with all their visits. This is a check, because the visits of one subject are correlated. The two intervals agree closely.
6. **Subsets:** all, VCI, MCI, and each cohort × site.
7. **Check:** the mean test AUC and AP of each fold, computed again from the saved model, must equal `result.json["test"]` (tolerance 1e-4). Result: all 20 values match, with largest difference 0.

## Output (`results/aim1/`)

| File | Content |
|---|---|
| `aim1_fhnn_scores.csv` | `fold, row, cohort, site, i, j, label, score` for `fhnn_tuned`. This is the **team-wide format**: the other encoders write the same columns. It has no subject key |
| `aim1_other_scores.csv` | the same columns plus `method` (`fhnn_cfg00`, `template`, `CN`, `AA`) |
| `aim1_fhnn_summary.csv` | method × subset: graphs, subjects, ROC-AUC and AP with both CIs, parameters |
| `aim1_paired_differences.csv` | A − B for 5 pairs and every subset: difference, both CIs, two-sided p (graph bootstrap), graphs where A is better |
| `aim1_eval_per_graph.csv` | one row for each graph and method: AUC and AP (no subject key) |
| `aim1_eval_per_fold.csv`, `aim1_eval_check.csv` | the per-fold means and the reproduction check |

Command: `conda run -n vci-fhnn python scripts/aim1_eval.py [--boot 2000] [--seed 0] [--threads 3]`. It takes about 40 s.

## Results
Moved to [[results-aim1-alpha]] § Test scores, all folds (alpha) and [[results-aim1-theta]] (theta).

## Threshold metrics (`scripts/aim1_threshold_metrics.py`)
The script reads the saved pair scores (`aim1_fhnn_scores.csv`, `aim1_other_scores.csv`). It does **not** score the test edges again.
- Threshold 0.5. For the FHNN, this is the Fermi–Dirac edge probability (the same threshold as the accuracy in the learning curves). For the template, 0.5 means that most training subjects have the edge.
- CN and AA are counts with no natural threshold, so they are not in the table.
- Edge = positive class. Each metric is computed for each graph and averaged over graphs. The 95% CI uses 2000 resamples of whole graphs.
- Output: `results/aim1/aim1_threshold_metrics.csv`. With `--band Theta` (2026-11-27): `results/aim1/theta/aim1_threshold_metrics.csv`.
- Results: [[results-aim1-alpha]] § Threshold metrics, [[results-aim1-theta]] § Threshold metrics.

## Notes
- The template uses the fold's training subjects only, as in [[impl-reference-auc]]. Adding the validation subjects would make it slightly stronger.
- Aim 2 reuses the same `best_model.pth` files as frozen encoders ([[impl-pending]]).
- `aim1_fhnn_scores.csv`, `aim1_other_scores.csv` and `aim1_eval_per_graph.csv` have one row per recording or pair (manifest row, cohort, site). They are git-ignored in every band folder (2026-11-27).

## Related
[[impl-overview]] · [[impl-aim1-training]] · [[impl-aim1-sweep]] · [[impl-reference-auc]] · [[impl-learning-curves]] · [[final-project-implementation-plan]] · [[small-sample-evaluation]]

## Sources
[[fhnn-vci-code]]
