# E19: separate FHNN and HGCN rerun diagnostics

[Full matched report](A2_E19_matched_cfg36_results.md) | [Fixed protocol](A2_E19_matched_cfg36_protocol.md) | [Consolidated record](00_experiment_consolidation.md)

Status: completed training, inference, independent replay, and restart checks. Date: 2026-12-06.

## Main team comparison

Use the [team comparison](A2_E19_team_comparison.md) for Yash’s original reported result beside Ron’s HGCN result.
The tables below document separate rerun diagnostics. They do not replace Yash’s original result.

## Rerun diagnostics and the original reference

| Run | Six-month BA | ROC-AUC | MAE |
|---|---:|---:|---:|
| HGCN fresh, matched float64 | 56.2% | 0.608 | 2.923 |
| FHNN fresh, matched float64 | 59.4% | 0.630 | 2.919 |
| FHNN fresh, original float32 | 68.4% | 0.681 | 2.779 |
| FHNN archived, original environment | 72.9% | 0.759 | 2.608 |

**The first two rows form a separate shared-environment diagnostic.**
They share data, folds, the cfg36 settings, numerical precision, link decoder, feature helper, ridge fitting, and evaluation.
The final two rows examine archival reproduction. They provide reproduction context for the fresh float64 diagnostic.

The new float32 FHNN run did not reproduce the archived 72.9% BA exactly.
The original checkpoints and cached embeddings were unavailable. The current software versions differ from those in Yash’s report.
We did not change settings or select another seed to recover the archived score.

## Why precision changed

The initial HGCN float32 run failed the hyperboloid-validity check before any clinical evaluation.
We preserved the failed run, source snapshot, and error log. It supplies no accepted comparison checkpoint.
The primary comparison therefore trains both encoders in float64. A separate FHNN float32 run checks the original precision.

This makes the primary pair comparable within one environment. It does not exactly reproduce the original software environment.

## Fresh float64 clinical inference

| Encoder | Raw M4 BA p | Holm p, four models |
|---|---:|---:|
| HGCN, float64 | 0.2617 | 1.0000 |
| FHNN, float64 | 0.1349 | 0.5395 |

HGCN minus fresh FHNN BA: -3.12 percentage points, interval [-15.28, +9.03].
The interval describes paired patient resampling. It is not a formal test of encoder superiority.
The archived permutation p-value and Holm result do not transfer to either new run.
The float32 reproduction check reports observed metrics only. It does not inherit the archived significance.

## Software scope

| Package | Current shared environment | Archived report |
|---|---|
| torch | 2.15.0 | 2.5.1 CPU |
| scikit-learn | 1.9.1 | 1.7.0 |
| numpy | 2.4.6 | 1.26.4 |
| scipy | 1.17.1 | 1.10.1 |
| pandas | 3.1.1 | 2.3.0 |

The current primary pair uses float64. The archived run and separate reproduction reference use float32.
Only the observed model implementations match exactly in the parity test. This does not prove identical training trajectories across environments.

## Poster handoff

- Use Yash’s original reported result and Ron’s HGCN result in the team comparison.
- Label precision and software differences beside that comparison.
- State that cfg36 came from FHNN tuning. This run does not compare equal-budget tuned optima.
- Keep the reused-cohort, post hoc selection, single-seed, and site limits visible.

All six-month rows use 52 patients, including 16 impaired patients. No clinical covariate enters these brain-only predictors.
The [rerun comparison figure](A2_E19_matched_cfg36_results.png) uses the fresh float64 pair only.

## Validation

The recorded test suite passed 66 tests. Native FHNN initialization, forward output, and decoder output passed parity tests.
The primary audit replayed 40 observed outer predictor fits and a complete permutation for each encoder.
The independent audit re-encoded all ten primary checkpoints and replayed their Aim 1 pair scores.
A real restart preserved the completed scientific job files. The original tracked and protected result files remained unchanged.

The run saved 1,000 four-model permutations per primary encoder. It also saved five separate float32 FHNN checkpoints.
Private subject-level files remain in ignored result folders.

Rebuild this handoff after the primary runner and audits complete:

```bash
uv run python HGCN/scripts/A2_E19_comparison_handoff.py
```
