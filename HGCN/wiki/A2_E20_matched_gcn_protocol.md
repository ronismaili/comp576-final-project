# E20 matched Euclidean GCN protocol

Status: completed. [Read the results](A2_E20_three_model_comparison.md).

This experiment adds a Euclidean GCN to the fixed E19 comparison. Yash’s original FHNN results remain the reported reference.
The existing fresh FHNN and HGCN runs provide a separate comparison under one current environment.

## Fixed comparison

| Item | Setting |
|---|---|
| Graphs | Alpha PLV, 90 AAL regions, top 200 binary connections, one-hot node features |
| Splits | Original shared five patient folds and identical fixed positive and negative edge pairs |
| Encoder | Native two-layer GCN, hidden width 128, ReLU, two free Euclidean coordinates |
| Dimension match | Two free coordinates per region for every model. Hyperbolic models store an additional constrained coordinate |
| Optimisation | Same cfg36 settings, seed zero, float64, batch 64, maximum 500 epochs, minimum 100, patience 50 |
| Checkpoint selection | Mean validation ROC-AUC and average precision. Test results do not select settings |
| Decoder | Shared learned Fermi–Dirac function, initial r 1 and t 0.5. GCN uses squared Euclidean distance |
| Geometry | HGCN/FHNN use squared Lorentz chord distance for link decoding. Their clinical readout uses hyperbolic geometry |
| Clipping | No Euclidean unit-ball rescaling. The decoder does not change node coordinates |
| Clinical graph | Full first-visit graph, including all 200 connections |
| Clinical cohort | Same 52 patients, including 16 with six-month impairment |
| Functional regions | Same fixed Baker-derived union of 52 regions |
| M4 | 104 raw Euclidean coordinates, standardisation, ridge regression with the same inner folds and penalty grid |
| Other models | M1/M2 use 52 Euclidean norms. M3 uses summed Euclidean distances across the same selected regions |
| Target | Six-month MoCA score. True impairment below 26, predicted impairment below 25.5 |
| Uncertainty | Same 2,000 class-stratified patient bootstraps and 2,000 Aim 1 graph bootstraps |
| Permutations | Same 1,000 within-site score shuffles, seeds 10000–10999. Refit M3, M1, M4, and M2 |
| Correction | Holm adjustment over the four models. M4 remains the headline procedure |

GCN’s raw coordinates are the flat-space counterpart of the hyperbolic tangent coordinates.
The distance formulas differ because the models use different geometries. Equal hidden width does not imply exactly equal parameter counts.
These settings transfer FHNN’s selected configuration. This is not an equal-budget search for each architecture’s optimum.

## Preservation and validation

The new run writes private outputs only under ignored `HGCN/results/matched_gcn_cfg36/`.
It reads the original Euclidean patch and the shared experiment helpers without editing their files.
The source manifest fixes the configuration, software versions, data fingerprints, and original E19 sources.
Each completed fold and clinical fit has a checksum. Each permutation round has a signed record.

Checks must verify patient separation, hidden-edge exclusion, identical test pairs, finite outputs, and all 104 clinical features.
The final audit must replay every outer predictor fit, each selected checkpoint, and a complete permutation round.
A separate audit must re-encode the checkpoints and recompute the metrics and corrected p-values.
A restart must preserve the completed scientific job files.

## Interpretation

GCN and HGCN share the current float64 environment. The existing fresh FHNN run uses that environment too.
Yash’s original reported FHNN result uses float32 and older software. It stays visible with that limitation.
Previously studied patients and a selected configuration limit independent clinical claims. The experiment uses one encoder seed.

```bash
uv run python HGCN/scripts/A2_E20_matched_gcn.py check
uv run python HGCN/scripts/A2_E20_matched_gcn.py start
uv run python HGCN/scripts/A2_E20_matched_gcn.py status
```
