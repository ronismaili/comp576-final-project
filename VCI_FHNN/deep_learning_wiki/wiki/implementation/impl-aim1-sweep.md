---
title: "Implementation: Aim 1 Sweep Runner (run_sweep.py)"
type: implementation
sources: [fhnn-vci-code]
tags: [final-project, implementation, hyperparameter-sweep, loop]
updated: 2026-11-27
---

# Implementation: Aim 1 Sweep Runner

`scripts/run_sweep.py` runs the Aim 1 hyperparameter sweep of the plan ([[final-project-implementation-plan]] § Aim 1 hyperparameter sweep) as code: S1 screen → S2 full → S3 freeze. It is deterministic and resumable, and it enforces the stop and drop rules. A Claude `/loop` only starts it and reports. Each run is one call of `aim1_train_fold.py` ([[impl-aim1-training]]). Part of [[impl-overview]].

## Settings
- The `sweep:` block of the config defines 13 swept keys: `lr`, `dropout`, `weight_decay`, `margin`, `r`, `t`, `grad_clip`, `lr_reduce_freq`, `loss`, `neg_ratio`, `learn_rt`, `hidden_dim`, `act`. `use_att` is excluded (crashes in the original code).
- `cfg00` = the baseline (the `fhnn:` block). `cfg01`–`cfg149` = distinct random draws with seed 0 (`sweep.n_random: 149`), never equal to the baseline. The total is 150 settings.
- The list is written **once**, before the first run, to `results/aim1/sweep/sweep_configs.csv`. Later calls read it. If the config would now draw a different list, the script warns and keeps the saved list.

## Stages

| Stage | Runs | Budget | Selection |
|---|---|---|---|
| S1 | 150 settings × fold 1 | epochs 200, patience 30, min 50 | Top 8 by the ranking rule below (`sweep.s1.keep_top: 8`), plus `cfg00` |
| S2 | the 9 kept settings × folds 1–5 = 45 runs | epochs 500, patience 50, min 100 | Highest **mean** validation ROC-AUC over 5 folds. Only settings with all 5 folds done are eligible. A setting with 2 failed folds is also marked `dropped` |
| S3 | — | — | `freeze` writes an `fhnn_tuned:` block (replaces an earlier one) |

**Ranking rule** (S1 and S2): each ROC-AUC goes in a fixed bin of width 0.002 (`floor(auc/0.002)`). A higher bin ranks first. Inside a bin: higher AP, then smaller `hidden_dim`, then lower `lr`. Missing values rank last. This is not the plan's "within 0.002 of the leader": two values 0.0001 apart can fall in different bins, and the AP sort also acts in S1. The effect on S2 membership is on [[results-aim1-alpha]] and [[results-aim1-theta]] § Sweep. Test edges are never scored.

## Running
- At most `--workers` runs at the same time (default 4). Torch threads per run = physical cores / workers (3 on this machine). Stage A should use the same thread count. The theta Stage A ran with 2 threads and still reproduced all 10 S2 runs exactly, so the thread count seems not to change these results. Since 2026-11-27 `result.json` records the thread count (`threads`).
- **Child environment.** `child_env()` puts the conda env's DLL folders first on `PATH` (as `conda activate` does). Without it, a sweep started with `python.exe` directly crashed every run (exit 0xC06D007E).
- **Lock.** `run` holds `results/aim1/sweep/run.lock` (pid and start time). A heartbeat thread touches it every 30 s; a lock older than 5 min is stale. A second `run` prints `ALREADY RUNNING` and exits with code 3 without starting runs. The first line of `status` is `SWEEP RUNNING` or `SWEEP NOT RUNNING`. (The pid is not tested with `os.kill(pid, 0)`, because on Windows that call ends the process.) Since 2026-11-27 the lock file is created atomically (`os.open` with `O_CREAT | O_EXCL`). A lock is removed as stale only when its heartbeat is older than 5 min. At the end, `run` deletes the lock only if the file still holds its own pid and start time.
- **Stop rules.** No new runs after 3 failed runs in a row or after `--max-hours` (default 8): the script prints `STOPPED` and exits with code 2. `run` again continues where it stopped; `--retry-failed` repeats failed runs.
- **Statuses.** `done` (result status `ok`), `nan`, `failed` (crash, no `result.json`, or constraint failure), `pending`.

## Files

| File | Content |
|---|---|
| `results/aim1/sweep/sweep_configs.csv` | the 150 settings |
| `results/aim1/sweep/sweep_log.csv` | one row per (config, stage, fold): settings, status, val AUC/AP, best epoch, epochs run, minutes, parameters, constraint error. Rebuilt from the run folders at each `status` |
| `results/aim1/sweep/sweep_summary.md` | S1 statistics, S1 ranking, S2 mean ± SD ± SE with a t interval, the winner of each fold, fit and cost, paired differences from `cfg00` and the top setting, one-SE candidates, S1 against S2 on fold 1, reference AUCs, the proposed winner |
| `results/aim1/sweep/s1_ranking.csv`, `s1_flag_effects.csv`, `s2_per_fold.csv`, `s2_summary_extended.csv` | the same statistics as tables |
| `logs/fhnn/sweep/<cfg>_<stage>_fold<k>/` | `result.json`, `curves.csv`, `curves.png`, `best_model.pth`, `args.json`, `stdout.txt` (`failed.json` if no result) |

## Commands
```
conda run -n vci-fhnn python scripts/run_sweep.py status
conda run -n vci-fhnn python scripts/run_sweep.py run --workers 4      # --until S1, --retry-failed, --max-hours 8
conda run -n vci-fhnn python scripts/run_sweep.py freeze               # after a check of sweep_summary.md
conda run -n vci-fhnn python scripts/run_sweep.py run --smoke          # logic test in separate folders
```
`status` writes `sweep_log.csv` and `sweep_summary.md`. While a sweep runs, prefer to read those files.

## Statistics in the report (added 2026-11-25)
`run_extras` and `extra_report` in `run_sweep.py` add the statistics above to `write_summary`. They run inside a try/except, so an error there never stops the sweep. The sweep logic is unchanged. The functions use a t interval for the 5-fold mean (`_tcrit`).

## Results
Moved to [[results-aim1-alpha]] § Sweep (alpha) and [[results-aim1-theta]] (theta).

## Stage A after the freeze
Stage A trained `cfg36` and `cfg00` on folds 1–5 with `--with-test` (3 threads). Results: [[results-aim1-alpha]] § Stage A.

## Tests (2026-11-25)
- `--smoke` (3 settings, folds 1–2, 2 epochs, 10 graphs): S1 → selection → S2 → freeze into a config copy; a second `run` starts nothing; a second `freeze` leaves one block; the frozen keys parse in the training script.
- Two concurrent starts: the second got `ALREADY RUNNING` (exit 3); the lock was removed at the end.
- 2026-11-27, new lock code, in a scratch folder: a second lock is refused; a lock that another process wrote is kept; a stale lock is replaced; `status` still works for both bands.
- Before the child-environment fix, the "3 failures in a row" stop triggered correctly.

## The loop
The `/loop` prompt is in the plan (§ Aim 1 hyperparameter sweep). Use **one** Sonnet session: the script already runs 4 processes in parallel, the agent only checks and reports, and the lock refuses a second sweep. The loop must not run `freeze`. **Status: finished (2026-11-25).** The loop checked `status` every 30 minutes and stopped at "Proposed winner".

## Related
[[impl-overview]] · [[impl-aim1-training]] · [[impl-learning-curves]] · [[final-project-implementation-plan]]

## Sources
[[fhnn-vci-code]]
