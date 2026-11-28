---
title: "Implementation: Step 0 Dataset Build"
type: implementation
sources: [fhnn-vci-code, project-readme]
tags: [final-project, implementation, dataset, folds, plv]
updated: 2026-11-25
---

# Implementation: Step 0 Dataset Build

`scripts/step0_build_dataset.py` turns the 257 PLV MAT files into binary graphs, a manifest of recordings and the subject-level folds. It replaces the original `step1`, which read a 29-file subset with a global threshold. Both aims and every alternative use its outputs. Part of [[impl-overview]].

## Input
- `PLV mats/{VCI,MCI}/<site>/[ses-0N/]*.mat` (path from `data.plv_root` in the config, or `--plv-root`).
- Each file has `band`, a 5 × 1 struct array: Delta 2–4, Theta 4–8, **Alpha 8–12**, Beta 12–30, Gamma 30–55 Hz. Each band has `plv_rms` and `ciplv_rms` (90 × 90) and the ROI `label`s.
- Optional: `data/labels/labels.csv` ([[impl-labels]]). The script never opens the clinical CSV.

## Method
1. **Find recordings.** Parse the cohort and site from the folder, the subject number from the file name (regex `^(vci|vc|mci)(\d+)_`), and the session from `ses-0N` (VCI; 1/2/3/4 = 1/6/12/24 months). MCI has one session. Subject key = `<cohort>_<site>_<number>` (keeps the zero-padded number), so IDs from different sites cannot clash. The script stops if a subject has two recordings for one session.
2. **Load one band.** The band is selected **by name**, and the script stops if the name and `band_index` disagree. Primary band: **Alpha** (`band_index: 2`, decision 2026-11-25). Alternatives: `--band Theta` (next), Delta, Beta, Gamma.
3. **Clean.** Set the diagonal to 0, require finite values off the diagonal, then symmetrise (the files are already symmetric; maximum asymmetry 0).
4. **Threshold.** Keep the **200 strongest upper-triangle edges** of each recording (top 5% of 4005; stable sort). The script asserts exactly 200 edges. The k-th weight is the threshold for that recording.
5. **Labels and strata.** If `labels.csv` exists, `moca_1m` becomes a class (normal ≥ 26, mild 19–25, severe ≤ 18). Aim 2 set = VCI subjects with a visit-1 recording and a class. Stratum = cohort × site × class, or `unlabelled`.
6. **Folds.** `StratifiedKFold(5, shuffle, seed 0)` over **subjects** by stratum. In each fold, about 10% of the training subjects become early-stopping validation subjects (`val_for_fold_k`), stratified by stratum (fallback: cohort × site).
7. **Target.** If every class has ≥ 10 subjects, 3 classes; otherwise binary normal vs impaired. `--write-target` writes the decision to `aim2.target` in the config.

## Output (`data/interim/`)

| File | Content |
|---|---|
| `plv_<band>.npy` | 257 × 90 × 90 float64, diagonal 0 |
| `adj_top5_<band>.npy` | 257 × 90 × 90 uint8, 200 edges each |
| `thresholds_<band>.csv` | row, k-th weight (the threshold used) |
| `manifest.csv` | row (= array index), file, subject_key, cohort, site, session, visit_month, run, n_edges, fold (band-independent) |
| `splits.csv` | one row per subject: cohort, site, n_recordings, has_visit1, in_aim2, stratum, fold, val_for_fold_1…5 |
| `roi_labels.txt` | the 90 AAL names in array order |
| `step0_summary_<band>.json` | aggregate counts only |

## Results
- 257 recordings, 185 subjects: VCI JHU 45 (93 recordings), VCI UTH 34 (58), MCI UTH 60, MCI UTSW 46. VCI visits 73/41/28/9; 6 VCI subjects have no visit 1.
- Built for **alpha** and **theta**. Alpha and theta graphs share a median of 90% of their edges (79–97%).
- With labels (2026-11-25): Aim 2 set 71, target **binary**; each fold has 37 subjects, with 5–6 impaired and 7–9 normal Aim 2 subjects. `splits.csv` is the same for every band.
- Since 2026-11-27 the script stops, and writes nothing, when the recording or subject count differs from `data.expected_*` in the config. Before, it printed a warning and still wrote `manifest.csv` and `splits.csv`, which all bands share.
- `fold_graphs()` in `src/fhnn_data.py` stops with an error when a manifest subject has no row in `splits.csv` (2026-11-27). Before, such a subject went into validation with no message. Every current subject has a row.

## Commands
```
conda run -n vci-fhnn python scripts/step0_build_dataset.py --write-target   # alpha (primary)
conda run -n vci-fhnn python scripts/step0_build_dataset.py --band Theta     # an alternative
```
Run it again after any change to `labels.csv` or to `PLV mats/`. The folds change, so do it before the sweep or before Stage A, never between them.

## Related
[[impl-overview]] · [[impl-labels]] · [[impl-aim1-training]] · [[meg-functional-connectivity]] · [[final-project-implementation-plan]]

## Sources
[[fhnn-vci-code]] · [[project-readme]]
