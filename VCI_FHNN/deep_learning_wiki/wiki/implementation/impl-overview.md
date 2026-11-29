---
title: "Implementation: Overview of the FHNN Workspace"
type: implementation
sources: [fhnn-vci-code, project-readme]
tags: [final-project, implementation, code, fhnn]
updated: 2026-11-27
---

# Implementation: Overview of the FHNN Workspace

This folder documents **how the code of the FHNN arm works**: the files, what each script reads and writes, the important functions and the checks that were run. The results are in a separate folder: [[results-overview]]. The plan, which says what to do and why, is [[final-project-implementation-plan]]. The protocol is [[final-project-study-design]]. All numbers on these pages are aggregate. Subject-level data stays on the local machine.

## Principles
- **The original repository is never modified.** `VCI_FHNN/fhnn_vci_public/` (Pantazis group) stays as it is, so Run 0 is a true reference. The new code imports its classes (`LPModel`, `RiemannianAdam`, `process`, the manifolds) and adds the fixes around them.
- **One workspace:** `VCI_FHNN/` in the team repository `comp576-final-project` (moved there on 2026-11-27 from `project/yash_analysis/`, with the data in `data/PLV mats/`, the original repo in `fhnn_vci_public/` and this wiki in `deep_learning_wiki/`). Every script finds its paths from its own location, so it runs from any directory.
- **One-click run:** `run_all.py` (or `run_all.bat` / `run_all.sh`, which also create the env) runs every step below for alpha and theta, in order. It skips a step whose output exists, so it resumes after a stop; `--list` shows the status, `--only` / `--from` / `--force` select steps. Logs: `logs/run_all/<step>.log`.
- **One environment:** the conda env `vci-fhnn` ([[impl-environment]]). Run a script with `conda run -n vci-fhnn python scripts/<script>.py`.
- **Everything is deterministic.** The config, the seeds and the manifest rows fix the graphs, the folds, the edge splits and the sweep settings.
- **Local data only.** `data/`, `logs/`, `*.npy`, `*.pth`, every prediction file and the Aim 1 pair and per-graph score files are git-ignored (`.gitignore` updated 2026-11-27). Never copy their rows to the wiki, GitHub or a report.

## Folder layout

```
VCI_FHNN/
  config/study_config.yaml   every frozen choice: data, splits, edges, fhnn, sweep, aim1, aim2, run_order
                             (+ fhnn_tuned after the sweep freeze)
  src/fhnn_data.py           shared helpers: config, Step 0 arrays, fold graphs, deterministic edge split
  scripts/
    run0_original_reference.py   Run 0: the unchanged original pipeline on a copy
    plot_learning_curves.py      Run 0 figures from the original log format
    step0_build_dataset.py       MAT files -> graphs, manifest, folds
    make_labels.py               REDCap export -> labels.csv (MoCA only)
    aim1_reference_auc.py        template / CN / AA reference AUCs
    aim1_train_fold.py           FHNN training on one fold (all fixes)
    plot_curves.py               one run: curves.csv -> curves.png
    run_sweep.py                 Aim 1 sweep S1 -> S2 -> freeze
    plot_sweep_cfg_curves.py     learning curves of one sweep setting (train and validation)
    aim1_stageA_compare.py       Stage A: test curves, cfg36 against cfg00, reproduction check
    aim1_stageA_train_val.py     Stage A: train against validation curves, both settings
    aim1_eval.py                 Aim 1: test scores of 5 methods, bootstrap CIs, team-wide score file
    aim1_threshold_metrics.py    Aim 1: sensitivity, specificity, accuracy, F1 at 0.5, from the saved scores
    aim2_embed.py                Aim 2: embed the full visit-1 graphs with the 5 frozen encoders
    aim2_classify.py             Aim 2: M3, M1, M4, M2 for tasks current and moca6m, permutation test
    aim2_threshold_metrics.py    Aim 2: metrics with CIs and impairment_accuracy, from the saved predictions
    aim2_tune.py                 Aim 2: exhaustive grid search (optimistic) and --nested check
    aim2_explore.py              Aim 2, exploratory: PLV features, 20 model types in 3 families, max-T permutation
    aim2_explore_wiki_build.py   wiki: rebuild results-aim2-explore.md from wiki_templates/ + explore summaries
    plot_aim2_best_bars.py       Aim 2 best models: bar chart of BA, sens, spec, F1, ROC-AUC (figures/aim2_best_results_bars.png)
    aim1_stageA_run.py           Stage A for an alternative band (--band Theta)
    aim2_wiki_tables.py          wiki: the Aim 2 result tables of one band, from the result files (aggregates only)
    aim2_wiki_build.py           wiki: rebuild results-aim2-<band>.md from wiki_templates/ + aim2_wiki_tables.py
    wiki_templates/              page templates (hand-written notes + {{slot}} for each generated table)
                                 Most scripts take --band <Band>; outputs then go to <folder>/<band>/
  data/interim/              plv_<band>.npy, adj_top5_<band>.npy, thresholds_<band>.csv, manifest.csv,
                             splits.csv, roi_labels.txt, step0_summary_<band>.json
  data/labels/labels.csv     MoCA at 1/6/12/24 months (local only)
  logs/fhnn/checks/          overfit check, dry run, option checks
  logs/fhnn/sweep/           one folder per sweep run
  runs/run0_original/        Run 0 working copies of the original repo
  results/                   run0_original/, aim1/ (reference_auc.csv, sweep/, sweep_theta/, theta/),
                             aim2/ (tune/, theta/)
  figures/                   Run 0, sweep and Stage A curves; figures/theta/
```

## Run order and status (2026-11-27)

| Step | Script | Status | Page |
|---|---|---|---|
| Run 0: original reference | `run0_original_reference.py` | Done | [[impl-run0-reference]] |
| Step 0: dataset (alpha primary, theta) | `step0_build_dataset.py` | Done, with labels | [[impl-step0-dataset]] |
| Labels | `make_labels.py` | Done: Aim 2 n = 71, binary target | [[impl-labels]] |
| Overfit check, fold-1 dry run | `aim1_train_fold.py` | Done | [[impl-aim1-training]] |
| Reference AUCs | `aim1_reference_auc.py` | Done: template 0.989 | [[impl-reference-auc]] |
| Aim 1 sweep S1 → S2 | `run_sweep.py` | Done: 195 runs, 0 failed. Top settings tied | [[impl-aim1-sweep]] |
| S3 freeze | `run_sweep.py freeze` | Done: `cfg36` frozen (2026-11-25) | [[impl-aim1-sweep]] |
| Stage A (`cfg36` and `cfg00`, test curves) | `aim1_train_fold.py --with-test`, `aim1_stageA_compare.py` | Done: test ROC-AUC 0.9611 against 0.9569 | [[impl-pending]] |
| `aim1_eval.py` (test scores, bootstrap) | `aim1_eval.py` | Done: test ROC-AUC 0.9609, template 0.9922 | [[impl-aim1-eval]] |
| Aim 2 (`aim2_embed.py`, `aim2_classify.py`) | `aim2_embed.py`, `aim2_classify.py` | Done: `current` at chance; `moca6m` M4 0.68 (Holm 0.048), below the 1-month MoCA reference 0.81 | [[impl-aim2]] |
| Aim 2 exhaustive tuning, nested check | `aim2_tune.py` | Done: optimistic best 0.65 / 0.78; nested 0.45–0.52 / 0.57–0.64 (all 4 models) | [[impl-aim2-tune]] |
| Aim 2 exploratory models | `aim2_explore.py` (families `base`, `new`, `extra`) | Done, with 200 max-T permutations for each family and task: see the results page | [[impl-aim2-explore]] |
| Theta band (sweep → Aim 2) | `--band Theta` in each script, `aim1_stageA_run.py` | Done: `cfg97` frozen, test ROC-AUC 0.9661; Aim 2 at chance | [[impl-theta-band]] |

Figures: [[impl-learning-curves]]. Results: [[results-overview]].

## Pages in this folder
- [[impl-environment]]: the conda env and its checks.
- [[impl-run0-reference]]: Run 0, the train-log patch, the reproduction results.
- [[impl-step0-dataset]]: graphs, manifest, folds.
- [[impl-labels]]: the REDCap mapping and the subject flow.
- [[impl-aim1-training]]: `src/fhnn_data.py` and `aim1_train_fold.py`, fix by fix.
- [[impl-reference-auc]]: the no-training reference scores.
- [[impl-aim1-sweep]]: `run_sweep.py`, the lock and the loop.
- [[impl-aim1-eval]]: `aim1_eval.py`, the test scores and the bootstrap.
- [[impl-aim2]]: `aim2_embed.py` and `aim2_classify.py`, the two tasks and their results.
- [[impl-aim2-tune]]: `aim2_tune.py`, the exhaustive search and the nested check.
- [[impl-theta-band]]: the theta band run, from the sweep to Aim 2.
- [[impl-learning-curves]]: the curve files and figures.
- [[impl-pending]]: the scripts still to write, and the interfaces they must use.

## Related
[[results-overview]] · [[final-project-implementation-plan]] · [[final-project-study-design]] · [[final-project]] · [[fhnn-vci-code]]

## Sources
[[fhnn-vci-code]] · [[project-readme]]
