---
title: "Implementation: Run 0, the Original Reference"
type: implementation
sources: [fhnn-vci-code]
tags: [final-project, implementation, run0, reproduction]
updated: 2026-11-27
---

# Implementation: Run 0, the Original Reference

Run 0 runs the **original FHNN pipeline with no code changes**, before any corrected run. It shows that the new environment reproduces the June 2025 result, and it gives a reference for the effect of the fixes. Its metrics are **not** held-out link prediction. Part of [[impl-overview]].

## Script: `scripts/run0_original_reference.py`
1. Copy `fhnn_vci_public/` to `runs/run0_original/<mode>/repo/`, without `logs/`, `old_code_unused/` (153 MB, not imported) and `__pycache__/`. The original repository does not change.
2. Step 1, by mode:
   - `--step1 saved` (default, exact reproduction): keep the repo's saved `data/vci/*.npy`.
   - `--step1 rerun`: run the original `step1` again (29 files, alpha `band[2]`, global 95th-percentile threshold). `MPLBACKEND=Agg` stops its `plt.show()` from blocking.
3. Add one training-metric log line to the working copy's `step2` (on by default; `--no-train-log` turns it off). The original code resets the epoch statistics at each validation and so discards the training metrics. The patch resets `epoch_stats` before the training batches and logs them after. It only changes bookkeeping. The best validation and test metrics are identical with and without it, in both modes.
4. Run the original `step2` with the `.vscode/launch.json` command: HyboNet, Lorentz, `dim 3`, lr 0.05, dropout 0.25, weight decay 1e-3, grad clip 0.1, patience 50, seed 1234.
5. Parse `log.txt` ("Precision" in the log is average precision) and write `results/run0_original/<mode>/summary.json`.

**Other bands (`--band Theta`, added 2026-11-27).** Only with `--step1 rerun`, because the saved arrays are alpha. The script changes the two `['band'][2]` reads of the working copy's `step1` to the requested band (`band[1]` for theta) and stops if it does not find exactly two. Nothing else changes. Folders: `runs/run0_original/rerun_theta/`, `results/run0_original/rerun_theta/`. Results: [[results-aim1-theta]] § Run 0.

## Results
Moved to [[results-aim1-alpha]] § Run 0.

## Figures
`scripts/plot_learning_curves.py` → `figures/run0_{saved,rerun}_learning_curves.png`, plus CSVs of the values ([[impl-learning-curves]]). With `--band Theta`: `figures/theta/run0_rerun_learning_curves.png`; `plot_test_metrics.py --band Theta` → `figures/theta/run0_test_metrics.png`, `results/theta/run0_test_metrics.csv`. Findings: in saved mode, train accuracy ≈ 0.90, test ≈ 0.87, validation ≈ 0.85; the selected epoch is a single spike in the noisy validation curve.

## Related
[[impl-overview]] · [[impl-learning-curves]] · [[fhnn-vci-code]] · [[final-project-implementation-plan]]

## Sources
[[fhnn-vci-code]]
