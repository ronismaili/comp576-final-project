# Team comparison: Yash’s reported FHNN result and Ron’s HGCN result

[Poster text](A2_E19_poster_sections.md) | [Consolidated record](00_experiment_consolidation.md) | [Rerun diagnostics](A2_E19_comparison_handoff.md)

This is the main E19 team comparison. It keeps Yash’s reported results and adds Ron’s completed HGCN results.
Yash’s code, report, original figure, and saved results remain unchanged.

**The clinical protocol matches. Numerical precision and software versions differ.**
This is a descriptive comparison of two completed runs. It does not isolate the effect of the encoder architecture.

## Aim 2: six-month cognitive prediction

Both rows predict six-month MoCA from first-month brain graphs for the same 52 patients, including 16 impaired patients.
Both use five patient folds, 52 functional regions, 104 tangent coordinates, standardisation, and ridge regression.
The target, inner tuning grid, impairment cutoffs, and bootstrap procedure match.

| Metric | Yash: reported FHNN [95% interval] | Ron: new HGCN [95% interval] |
|---|---|---|
| Balanced accuracy | 72.92% [59.03%, 86.11%] | 56.25% [42.36%, 70.49%] |
| ROC-AUC | 0.759 [0.602, 0.892] | 0.608 [0.436, 0.766] |
| F1, impaired | 0.625 [0.414, 0.800] | 0.387 [0.167, 0.595] |
| Macro-F1 | 0.729 [0.594, 0.853] | 0.563 [0.419, 0.707] |
| Sensitivity | 0.625 [0.375, 0.875] | 0.375 [0.125, 0.625] |
| Specificity | 0.833 [0.694, 0.944] | 0.750 [0.611, 0.889] |
| PPV | 0.625 [0.444, 0.846] | 0.400 [0.188, 0.625] |
| NPV | 0.833 [0.744, 0.933] | 0.730 [0.649, 0.824] |
| Accuracy | 0.769 [0.654, 0.885] | 0.635 [0.500, 0.750] |
| MAE, MoCA points | 2.608 [1.931, 3.377] | 2.923 [2.176, 3.726] |
| R² | 0.094 [-0.100, 0.266] | -0.087 [-0.449, 0.114] |
| Spearman correlation | 0.438 [0.176, 0.651] | 0.267 [-0.005, 0.508] |

Yash’s reported four-model Holm p-value is 0.016. Ron’s HGCN four-model Holm p-value is 1.000.
Each p-value belongs to its own run. These tests do not compare the encoders directly.
Yash’s report identifies post hoc model selection and site limits. Those limits remain relevant when we retain his reported result.

## Aim 1: the encoders that supply the features

Both columns average link-prediction metrics over 257 held-out graphs from 185 subjects, including VCI and MCI.
These are the encoders used for this clinical comparison. They are separate from our earlier HGCN sweep winners.

| Metric | Yash: reported FHNN | Ron: new HGCN |
|---|---:|---:|
| ROC-AUC | 0.961 | 0.957 |
| AP | 0.959 | 0.958 |
| Sensitivity | 0.744 | 0.725 |
| Specificity | 0.966 | 0.967 |
| Precision | 0.958 | 0.958 |
| F1 | 0.832 | 0.820 |
| Accuracy | 0.855 | 0.846 |

## Poster graphs

### Aim 1: predicting brain connections

![Aim 1: connection prediction](../figures/A1_E19_connection_prediction.png)

[Scalable SVG](../figures/A1_E19_connection_prediction.svg) | [High-resolution PNG](../figures/A1_E19_connection_prediction.png)

ROC-AUC measures how well each model ranks true connections above non-connections. Higher scores indicate better ranking.
The figure shows all seven connection-prediction metrics on a 0–100% scale. ROC-AUC and average precision measure ranking quality.
The interval resamples graphs. Multiple recordings from one person can be correlated.

### Aim 2: predicting cognitive impairment

![Aim 2: cognitive prediction](../figures/A2_E19_cognitive_prediction.png)

[Scalable SVG](../figures/A2_E19_cognitive_prediction.svg) | [High-resolution PNG](../figures/A2_E19_cognitive_prediction.png)

The figure shows all nine classification metrics. Its table adds MAE, R², and Spearman correlation for the predicted MoCA scores.
Balanced accuracy gives equal weight to patients with and without impairment. Clinical intervals resample patients.
Whiskers and brackets show 95% confidence intervals. Chance levels differ between metrics, so these figures omit a common chance line.

The green bars and their intervals come directly from Yash’s saved aggregate tables. We did not replace them with rerun values.
The blue bars and their intervals come from Ron’s completed E19 HGCN run.

## What matches and what differs

| Item | Comparison scope |
|---|---|
| Graph preparation | Same Alpha PLV graphs, 90 regions, top 200 binary connections, identity features, and row normalisation |
| Patient and edge partitions | Same shared five folds and fixed edge-sampling rules |
| Encoder settings | Transfer FHNN cfg36: width 128, two intrinsic dimensions, seed zero, and the same optimiser and selection settings |
| Link decoder | Same FHNN squared-Lorentz-chord decoder quantity and learned Fermi parameters |
| Clinical prediction | Same region mapping, feature helper, ridge procedure, target, and evaluation rules |
| Architecture | FHNN versus HGCN. Their native transformations and aggregation differ |
| Precision | Yash’s reported FHNN uses float32. Ron’s HGCN uses float64 after a float32 validity failure |
| Software | Yash reports PyTorch 2.5.1 and scikit-learn 1.7.0. The HGCN run uses 2.15.0 and 1.9.1 |
| Tuning | cfg36 came from FHNN selection. We did not give HGCN an independent tuning budget in E19 |

The shared data and clinical procedure support a side-by-side report. The precision and software differences limit causal claims about architecture.
A fully controlled architecture comparison needs a common working numerical and software setup.

## Why the separate FHNN reruns differ

The shared-float64 FHNN rerun reached 59.4% balanced accuracy. A separate fresh float32 FHNN rerun reached 68.4%.
Yash’s original reported balanced accuracy remains 72.9%. Neither rerun replaces it.
Precision and software changes can alter training trajectories, selected checkpoints, and downstream predictions.
We did not isolate the cause of the remaining reproduction difference. The original FHNN checkpoints and cached embeddings were unavailable locally.
See the [rerun diagnostics](A2_E19_comparison_handoff.md) for those experiments and their limits.

## Sources and reproduction

- [Yash’s original concise report](../../VCI_FHNN/deep_learning_wiki/wiki/final-model/final-model-report-concise.md)
- [Yash’s original clinical aggregate table](../../VCI_FHNN/results/aim2/final_model/final_model_metrics.csv)
- [Yash’s original link-prediction table](../../VCI_FHNN/results/aim1/aim1_fhnn_summary.csv)
- [Yash’s original threshold metrics](../../VCI_FHNN/results/aim1/aim1_threshold_metrics.csv)
- [Ron’s HGCN experiment and protocol](A2_E19_matched_cfg36_protocol.md)
- [Aggregate reporting script](../scripts/A2_E19_team_comparison_report.py)

The reporting command reads saved aggregate tables. It does not retrain a model or modify Yash’s files.

```bash
uv run python HGCN/scripts/A2_E19_team_comparison_report.py
```
