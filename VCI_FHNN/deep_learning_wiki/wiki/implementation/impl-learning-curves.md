---
title: "Implementation: Learning-Curve Files and Figures"
type: implementation
sources: [fhnn-vci-code]
tags: [final-project, implementation, figures, learning-curves]
updated: 2026-11-27
---

# Implementation: Learning-Curve Files and Figures

Five scripts make learning-curve figures. Both show loss, accuracy, precision and ROC-AUC against the epoch, for train, validation and (when present) test. Part of [[impl-overview]].

## `scripts/plot_curves.py` (every corrected run)
- Input: a run folder with `curves.csv` (columns `epoch, split, loss, accuracy, precision_05, ap, roc_auc, lr`) and `result.json`. `aim1_train_fold.py` calls `plot_run(folder, res=result)` at the end of each run, so the figure has the settings even before `result.json` exists. A plot error never fails a run; it is recorded as `plot_error`.
- Output: `curves.png`, 2 × 2 panels: Loss; Accuracy (p ≥ 0.5); Precision (AP solid, precision at p = 0.5 dashed); ROC-AUC. A dashed vertical line marks the best epoch. The subtitle gives the fold, band, status and every setting.
- Command: `conda run -n vci-fhnn python scripts/plot_curves.py <run_folder> [...]`.

## `scripts/plot_learning_curves.py` (Run 0)
- Reads the original `log.txt` format (`Train/Val/Test Epoch: …` lines; the train lines come from the Run 0 log patch, [[impl-run0-reference]]).
- Output: `figures/run0_{saved,rerun}_learning_curves.png` and a CSV of the values in `results/run0_original/<mode>/`.

## `scripts/plot_sweep_cfg_curves.py` (one sweep setting)
- Usage: `python scripts/plot_sweep_cfg_curves.py cfg36 [--stage S2] [--out ...]`. It plots loss, accuracy, AP and ROC-AUC for the S2 folds: train in blue, validation in orange, one thin line for each fold, a dot at the best epoch. It reads no test rows. Output: `figures/sweep_cfg36_S2_curves.png`.

## `scripts/aim1_stageA_compare.py` (after the freeze)
- Plots **test** loss, accuracy, AP and ROC-AUC against epoch for `cfg36` (blue) and `cfg00` (orange) in one figure, folds 1–5, with dots at the best epoch chosen by validation. Output: `figures/stageA_test_curves_cfg36_vs_cfg00.png`, `results/aim1/stageA_test_compare.csv`, `results/aim1/stageA_repro_check.csv`. It also prints the paired differences and the reproduction check against S2. Run it with `conda run -n vci-fhnn python scripts/aim1_stageA_compare.py`.

## `scripts/aim1_stageA_train_val.py` (after the freeze)
- One row of 4 panels (loss, accuracy, AP, ROC-AUC). Colour is the setting (`cfg36` blue, `cfg00` orange). Line style is the split (train dashed, validation solid). One line for each fold. No test rows. Output: `figures/stageA_train_val_curves.png`, `results/aim1/stageA_train_val_gap.csv`.

## Other bands (2026-11-27)
- `plot_learning_curves.py`, `plot_test_metrics.py`, `plot_sweep_cfg_curves.py`, `aim1_stageA_compare.py` and `aim1_stageA_train_val.py` take `--band Theta`. The figures go to `figures/theta/` and the tables to the band folders (`results/aim1/theta/`, `results/theta/`). The Stage A scripts read the winner from `fhnn_tuned_<band>` (`cfg97` for theta) instead of the fixed name `cfg36`. With no `--band`, the alpha names and paths stay as before.
- New alpha figure: `figures/sweep_cfg00_S2_curves.png` (theta already had it).

## Design
- Colours: the reference categorical palette, slots 1–3 (train blue `#257de0`, validation orange `#f47230`, test aqua `#00b894`). Validated with the dataviz palette script: CVD ΔE 12.6, normal-vision ΔE 28.1. Orange and aqua have less than 3:1 contrast on white, so every line also has a **direct label** at its end (labels are moved apart when they would collide), plus a legend.
- Thin lines, light grid, no top or right axis lines.
- In the Stage A figures, compare the settings only on AP and ROC-AUC. Loss and accuracy depend on the loss type, margin and `r`, `t`. The train–validation ROC-AUC gap at the best epoch is +0.021 for `cfg36` and +0.019 for `cfg00`.

## Notes for reading the curves
- Validation and test are **held-out** pairs in the corrected runs, averaged over graphs. In Run 0 they score edges that the encoder sees.
- Accuracy and precision at 0.5 depend on the decoder distance `r`, so compare them only within one setting. AP and ROC-AUC compare across settings.

## Related
[[impl-overview]] · [[impl-aim1-training]] · [[impl-run0-reference]] · [[impl-aim1-sweep]]

## Sources
[[fhnn-vci-code]]
