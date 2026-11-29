---
title: "Implementation: Theta Band Run (alternative band G1)"
type: implementation
sources: [fhnn-vci-code]
tags: [final-project, implementation, theta, aim1, aim2, alternative-band]
updated: 2026-11-27
---

# Implementation: Theta Band Run

The whole FHNN pipeline also ran on the **theta band** (4–8 Hz), the first alternative band of the plan (G1 in [[final-project-implementation-plan]] § Alternatives). The steps are the same as for alpha: sweep, freeze, Stage A, `aim1_eval.py`, then Aim 2. The run is dated 2026-11-26, 01:16–06:00. The log has no entry for it from that time. The results are on [[results-aim1-theta]] and [[results-aim2-theta]]. Alpha stays the primary band. Theta is exploratory. All numbers are aggregate. Part of [[impl-overview]].

## How the band option works
- Each script takes `--band Theta`. With no `--band`, it uses the primary band (alpha), and the outputs stay where they were.
- `src/fhnn_data.py` has the helpers: `band_tag()` gives `theta`, `band_path(base)` gives `base/theta` for an alternative band, and `tuned_block()` reads `fhnn_tuned_theta` from the config.
- Output folders for theta: `logs/fhnn/sweep_theta/`, `logs/fhnn/theta/`, `results/aim1/sweep_theta/`, `results/aim1/theta/`, `results/aim2/theta/`, `figures/theta/`.
- New script `scripts/aim1_stageA_run.py --band Theta`: Stage A for an alternative band. It retrains the frozen winner and `cfg00` on folds 1–5 with test scoring, and it checks that each run reproduces its S2 run. The check goes to `results/aim1/<band>/stageA_run_repro_check.csv` (renamed 2026-11-27, because `aim1_stageA_compare.py` writes `stageA_repro_check.csv` in the same folder). Default threads: physical cores / 4, as in the sweep with 4 workers (it was 2; the theta Stage A with 2 threads still matched S2 exactly).
- Command order:
  ```
  conda run -n vci-fhnn python scripts/step0_build_dataset.py --band Theta
  conda run -n vci-fhnn python scripts/run_sweep.py run --band Theta ...
  conda run -n vci-fhnn python scripts/run_sweep.py freeze --band Theta
  conda run -n vci-fhnn python scripts/aim1_stageA_run.py --band Theta
  conda run -n vci-fhnn python scripts/aim1_eval.py --band Theta
  conda run -n vci-fhnn python scripts/aim2_embed.py --band Theta
  conda run -n vci-fhnn python scripts/aim2_classify.py --task current --band Theta
  conda run -n vci-fhnn python scripts/aim2_tune.py --task current --band Theta [--nested]
  ```
- The same analyses as for alpha (added 2026-11-27). These scripts also take `--band Theta`:
  ```
  conda run -n vci-fhnn python scripts/run0_original_reference.py --step1 rerun --band Theta
  conda run -n vci-fhnn python scripts/plot_learning_curves.py --band Theta
  conda run -n vci-fhnn python scripts/plot_test_metrics.py --band Theta
  conda run -n vci-fhnn python scripts/aim1_reference_auc.py --band Theta
  conda run -n vci-fhnn python scripts/plot_sweep_cfg_curves.py cfg97 --band Theta
  conda run -n vci-fhnn python scripts/aim1_stageA_compare.py --band Theta
  conda run -n vci-fhnn python scripts/aim1_stageA_train_val.py --band Theta
  conda run -n vci-fhnn python scripts/aim1_threshold_metrics.py --band Theta
  conda run -n vci-fhnn python scripts/aim2_threshold_metrics.py --task <current|moca6m> --band Theta
  ```
- The Stage A scripts read the winner name from `fhnn_tuned_<band>`, so the figure names carry it (for example `figures/theta/stageA_test_curves_cfg97_vs_cfg00.png`).
- Both bands now have the same result files. The only differences are the winner names and Run 0: alpha has `saved` and `rerun` modes, theta only `rerun_theta`.

## Results
- Aim 1: [[results-aim1-theta]].
- Aim 2: [[results-aim2-theta]].

## Related
[[impl-aim2-tune]] · [[impl-aim2]] · [[impl-aim1-sweep]] · [[impl-aim1-eval]] · [[impl-step0-dataset]] · [[impl-overview]] · [[final-project-implementation-plan]]

## Sources
[[fhnn-vci-code]]
