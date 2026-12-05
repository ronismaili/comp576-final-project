# E12-E14: Aim 2 follow-up findings

[Wiki home](index.md) | [Fixed execution protocol](A2_E12_14_execution_protocol.md)

Status: completed experiments, independent audits, and restart checks. Snapshot: **2026-12-04 12:14 CST**.

## What changed

E12 tuned patient classifiers while keeping the original HGCN encoders frozen.
E13 predicted six-month MoCA from visit-1 information. It compared graph features, one-month MoCA, and their combination.
E14 compared all regions with functional-network means and selected regional features.

The studies completed 635 outer-fold jobs. Each sweep selected parameters using inner training predictions only.
The training selectors also chose model families, and E14 feature modes, inside the outer training folds.
We did not select a headline model by maximizing outer evaluation scores.

These studies remain exploratory. We ran no new permutation tests for the expanded searches.
Existing fixed-method p-values do not validate the new tuned procedures.

## E12: one-month classification

The task uses 71 VCI patients: 42 normal and 29 impaired. BA means balanced accuracy.
The selector chooses a model family and its parameters from each outer training partition.

| Band | Original primary M3 BA | Tuned HGCN training-selector BA | 95% patient interval | Selector AUC |
|---|---:|---:|---|---:|
| Alpha | 52.3% | 52.3% | 40.6%–64.0% | 0.558 |
| Theta | 52.9% | 49.1% | 37.5%–60.7% | 0.494 |

The original primary method is a fixed reference. The selector represents a different, training-only model-selection procedure.
The detailed report also includes every individual model, matched raw-PLV and degree controls, and paired changes.
[E12 report](A2_E12_classifier_sweep_results.md) contains the complete results.

## E13: six-month score prediction

The task uses 52 paired patients, including 16 impaired patients at six months.
Each graph input comes from visit 1. Six-month scans never enter the predictive features.
Primary selection minimizes inner MAE. Lower MAE means smaller errors in MoCA points.

The impairment category is secondary. Its shared rule thresholds predicted scores at 25.5.

| Band | Procedure | MAE | 95% patient interval | R² | Spearman | Secondary BA |
|---|---|---:|---|---:|---:|---:|
| clinical | Carry forward one-month score | 2.25 | 1.71–2.90 | 0.384 | 0.605 | 76.4% |
| clinical | Linear regression on one-month MoCA | 2.12 | 1.58–2.81 | 0.388 | 0.592 | 80.6% |
| clinical | Tuned MoCA-only selector | 2.23 | 1.66–2.92 | 0.257 | 0.555 | 70.8% |
| clinical | Training mean | 2.95 | 2.29–3.73 | -0.034 | -0.138 | 50.0% |
| Alpha | Tuned graph-only selector | 2.87 | 2.15–3.69 | -0.186 | 0.218 | 47.6% |
| Alpha | Tuned graph + MoCA selector | 2.11 | 1.60–2.73 | 0.347 | 0.624 | 75.3% |
| Theta | Tuned graph-only selector | 2.81 | 2.20–3.54 | -0.136 | 0.147 | 47.2% |
| Theta | Tuned graph + MoCA selector | 2.17 | 1.66–2.77 | 0.349 | 0.586 | 75.7% |

The MoCA-only and graph-plus-MoCA selectors use the same four model families where applicable.
Combined M3 adds a fixed scaled MoCA-distance term to the graph distance. Other combined models append the one-month score.

### Does the embedding add to one-month MoCA?

The following paired changes compare combined inputs with the MoCA-only selector and the two simple clinical references.
Negative MAE changes favor adding the embeddings. BA changes use percentage points. Intervals condition on saved fitted procedures.

| Band | Reference | MAE change | 95% paired interval | BA change, pp | 95% interval, pp |
|---|---|---:|---|---:|---|
| Alpha | MoCA-only selector | -0.111 | [-0.334, +0.094] | +4.5 | [-6.2, +16.7] |
| Alpha | Linear MoCA reference | -0.002 | [-0.298, +0.318] | -5.2 | [-16.0, +4.2] |
| Alpha | Carry forward | -0.135 | [-0.577, +0.365] | -1.0 | [-12.8, +9.4] |
| Theta | MoCA-only selector | -0.056 | [-0.367, +0.241] | +4.9 | [-2.8, +14.2] |
| Theta | Linear MoCA reference | +0.053 | [-0.285, +0.417] | -4.9 | [-14.6, +3.8] |
| Theta | Carry forward | -0.080 | [-0.564, +0.455] | -0.7 | [-11.1, +8.0] |

The bootstrap does not correct earlier adaptive exploration or model-training randomness. These comparisons need independent replication.
[E13 report](A2_E13_six_month_prediction_results.md) contains all regressors, class metrics, references, and paired comparisons.

## E14: functional subnetworks

Yash's unchanged mapping defines eight overlapping networks across 52 distinct AAL regions.
Subnetwork means contain eight radii and 16 tangent coordinates. Restricted-region features retain 52 radii and 104 tangent coordinates.
The graph encoder stays unchanged. These are readout comparisons after embedding.

### Training-only choice of model family and feature mode

| Task | Band | Full-region selector BA | Feature-mode selector BA | Full-region MAE | Feature-mode MAE |
|---|---|---:|---:|---:|---:|
| current | Alpha | 52.3% | 52.8% | — | — |
| current | Theta | 49.1% | 49.4% | — | — |
| moca6m | Alpha | 47.6% | 47.6% | 2.87 | 2.95 |
| moca6m | Theta | 47.2% | 47.2% | 2.81 | 2.90 |

The shared Alpha M4 regional readout reached 68.4% six-month BA, compared with 62.2% for all regions.
The paired increase was 6.25 percentage points, with an interval of [-2.78, 17.01].
Its MAE was 2.91 points, compared with 2.12 for linear prediction from one-month MoCA.
The paired improvement remains uncertain. This fixed-method point score does not replace the training-only selector.

This selector chooses among full regions, subnetwork means, and restricted regions within each training partition.
A separate table compares each fixed model family across all three feature modes. It does not select a winner from outer scores.
[E14 report](A2_E14_functional_subnetworks_results.md) contains that comparison and the complete individual procedures.

## How to interpret the findings

The one-month and six-month tasks contain different patient subsets and predict different outcomes. Their BA values are not a direct improvement comparison.
Higher six-month BA does not necessarily mean smaller score errors. We report both outcomes and select regressors by MAE.
A confidence interval above or below a reference is descriptive here. It does not provide correction for the expanded experiment family.

Frozen representations make inner selection conditional on the outer encoder. The encoders did not exclude every inner validation patient from pretraining.
These patient folds concern the two known sites. Generalization to another hospital remains untested.

## Completion and validation

- All 635 outer-fold predictions passed replay and patient-role checks.
- Every saved inner candidate passed its signature, metric, and training-role checks.
- Independent checks repeated the selected inner searches and verified subnetwork reductions and clinical references.
- A real restart reused all completed candidates and folds. Saved job bytes and modification times stayed unchanged.
- The original Aim 1 training artifacts stayed unchanged.
- All 51 project tests passed. STE-flavored documentation uses aggregate results only.

## Inspect or resume

```bash
uv run python HGCN/scripts/A2_E12_14_prediction_studies.py status
uv run python HGCN/scripts/A2_E12_14_prediction_studies.py start
uv run python HGCN/scripts/A2_E12_14_report.py
```

The start command launches an independent process. It checks fingerprints before reusing saved work.
After a resumed run completes, the report command restores this overview and the annotated stage reports.
Local outputs remain under ignored `HGCN/results/aim2_extended/`. Patient-level files stay outside Git.


## Reference to Yash’s six-month subnetwork result

These rows compare our shared M4 procedure with Yash’s archived M4 reports. Both tables report 52 patients and the same target.
They provide context for the subnetwork hypothesis. They do not isolate geometry or establish a joint inferential comparison.
FHNN uses globally Aim-1-selected encoders. HGCN retains the original fixed baseline encoders.

| Band | Features | HGCN M4 BA | HGCN MAE | Archived FHNN M4 BA | Archived FHNN MAE |
|---|---|---:|---:|---:|---:|
| Alpha | all | 62.2% | 3.06 | 68.1% | 2.82 |
| Alpha | subnet_means | 52.8% | 3.15 | 52.4% | 2.73 |
| Alpha | subnet_regions | 68.4% | 2.91 | 72.9% | 2.61 |
| Theta | all | 46.9% | 3.30 | 60.8% | 3.00 |
| Theta | subnet_means | 56.9% | 2.97 | 46.9% | 3.12 |
| Theta | subnet_regions | 51.4% | 3.26 | 53.1% | 3.31 |
