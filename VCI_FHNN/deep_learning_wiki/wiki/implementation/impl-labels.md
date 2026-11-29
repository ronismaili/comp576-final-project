---
title: "Implementation: Labels from the REDCap Export"
type: implementation
sources: [project-readme]
tags: [final-project, implementation, labels, moca]
updated: 2026-11-25
---

# Implementation: Labels from the REDCap Export

`scripts/make_labels.py` makes `data/labels/labels.csv`, the MoCA scores that Aim 2 predicts. The source is the clinical REDCap export `PLV mats/VCI/JHU VCI REDCap deID.csv`. The script copies **only the MoCA totals** and the study key, and prints aggregate counts only. The output stays on the local machine. Part of [[impl-overview]].

## Facts about the export (aggregate checks, 2026-11-25)
- 237 rows, 274 columns, **long format**: one row for each subject and visit. `redcap_event_name` ∈ {`1m_visit_arm_1`, `6m_visit_arm_1`, `12m_visit_arm_1`, `24m_visit_arm_1`}.
- `moca` on a visit's row is that visit's total score (range 9–30). It agrees 100% with the file's flags at every visit: `moca_mild_*` = moca < 26 and `moca_severe_*` = moca < 19. These are the proposal's cutoffs.
- The subject column is `VC number` (98 subjects, 1–2 digits). It is **one study-wide number**: it matches the MEG subject numbers of both sites, and the JHU and UTH number sets do not overlap. `data_acquisition_number` (56 values, form `R####`, 1-month rows only) does not match the MEG numbers.
- Other columns (for example dates and acquisition numbers) are dropped.

## Method
1. Read only `VC number`, `redcap_event_name` and `moca`. Stop if a subject has two rows for one visit.
2. Pivot to one row per subject: `moca_1m`, `moca_6m`, `moca_12m`, `moca_24m`.
3. Join to the VCI subjects of `manifest.csv` by the integer subject number, and copy the manifest's `subject_key` exactly (it keeps zero padding). Stop if a number occurs at two sites.

## Output
`data/labels/labels.csv`: `subject_key`, `site`, `moca_1m`, `moca_6m`, `moca_12m`, `moca_24m`. 79 rows, one for each VCI subject with MEG data. An empty cell means no score at that visit.

## Subject flow

| Step | Subjects | Reason for the drop |
|---|---|---|
| REDCap export | 98 | — |
| `labels.csv` | 79 | 19 REDCap subjects have no PLV file |
| … with a 1-month MoCA | 77 | 2 have no 1-month score |
| … with a visit-1 MEG | 73 | 6 have MEG only from later visits |
| **Aim 2 set** | **71** | JHU 38, UTH 33 |

Scores at each visit among the 79: 1 m 77, 6 m 59, 12 m 45, 24 m 22.

**1-month classes (n = 71):** normal 42, mild 25, severe 4. Severe has fewer than 10, so the target is **binary: normal 42 vs impaired 29**.

All 19 REDCap subjects without MEG have a 1-month MoCA. Why their MEG is missing is unknown (an open question in [[final-project]]).

## Rules
- Never print, quote or copy rows of the export or of `labels.csv` (CLAUDE.md exception for this script only).
- Edit `labels.csv` only as CSV. After any change, run Step 0 again ([[impl-step0-dataset]]).

## Command
```
conda run -n vci-fhnn python scripts/make_labels.py "<path to JHU VCI REDCap deID.csv>"
```

## Related
[[impl-overview]] · [[impl-step0-dataset]] · [[final-project-study-design]] · [[final-project-proposal]]

## Sources
[[project-readme]]
