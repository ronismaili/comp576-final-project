# E7-E10: encoder comparison results

[Wiki home](index.md) | [Fixed execution protocol](A2_E7_10_execution_protocol.md)

Snapshot: **2026-12-03 02:39 CST**. All four experiments are complete.
We ran E7, E8, E9, and E10 in order. Each report passed its checks before the next experiment started.

## What changed

- E7 tested PLV weights and graph density.
- E8 tested 2, 4, and 8 intrinsic dimensions at curvature -1.
- E9 compared frozen pretraining, final-layer fine-tuning, and supervised training from scratch.
- E10 compared link prediction, contrastive pretraining, and a random frozen encoder.

Every comparison kept the same 71 patients, target, and five outer folds.
All visits of an outer evaluation patient stayed outside encoder fitting and checkpoint selection.
Each procedure produced one evaluation prediction per patient. No global Aim 1 sweep winner entered these experiments.

## Primary results

E7, E8, and E10 used fixed gradient boosting on 90 regional radii.
E9 used the same linear neural head across its three arms. Compare variants within each experiment.

| Experiment | Variant | Alpha balanced accuracy | Theta balanced accuracy |
|---|---|---:|---:|
| E7 | binary05 | 69.1% | 51.2% |
| E7 | weighted05 | 70.9% | 46.5% |
| E7 | binary10 | 55.3% | 49.3% |
| E7 | binary20 | 63.4% | 64.5% |
| E8 | dim2 | 69.1% | 51.2% |
| E8 | dim4 | 49.8% | 53.0% |
| E8 | dim8 | 58.7% | 52.8% |
| E9 | frozen | 52.2% | 49.1% |
| E9 | fine_tuned_last | 46.0% | 49.2% |
| E9 | scratch | 52.3% | 48.6% |
| E10 | link_prediction | 69.1% | 51.2% |
| E10 | contrastive | 45.2% | 41.1% |
| E10 | random_frozen | 43.6% | 41.8% |

## Interpretation

E7 gave two leads: weighted Alpha graphs and denser Theta graphs. Their paired improvement intervals include zero.
E8 did not improve Alpha classification. Its Theta scores stayed near chance.
E9 did not improve classification with final-layer fine-tuning under the tested settings.

E10 Alpha: contrastive pretraining changed balanced accuracy by -24.0 percentage points against link prediction.
Its paired 95% interval was [-37.9, -9.4] percentage points.
E10 Theta: contrastive pretraining changed balanced accuracy by -10.2 percentage points against link prediction.
Its paired 95% interval was [-23.7, +2.8] percentage points.

These results remain exploratory. We tested one seed and previously inspected this population.
Patient-bootstrap intervals condition on saved predictions. They do not include all training uncertainty or correct for selecting the largest score.

No permutation test ran for the expanded E7-E10 family. These runs do not establish confirmed cognitive-prediction improvements.
The radii readout can omit angular information. E10 also changes visit sampling and pretraining budget.

The results do not compare every possible configuration or equal computational cost.

## Work and checks

We saved **130 fold jobs**: 40 for E7 and 30 each for E8, E9, and E10.
The work includes 60 new label-free encoder runs, 30 supervised fits, 10 random controls, and 30 reused baseline checkpoints.
The two classical readouts produced 200 fitted classifiers. E9 added 30 supervised readout fits.

All 32 unit tests passed before the full runs. An independent audit checked every completed fold and recomputed its reported metrics.
The E7 restart check skipped all 40 saved jobs without changing their completed artifacts.
Source fingerprints, patient roles, embedding geometry, and frozen-layer rules passed the applicable checks.

Private features, labels, predictions, and model files remain under ignored `HGCN/results/encoder_studies/`.

## Reports

- [E7 report](A2_E7_graph_construction_results.md)
- [E8 report](A2_E8_embedding_dimensions_results.md)
- [E9 report](A2_E9_supervised_fine_tuning_results.md)
- [E10 report](A2_E10_contrastive_pretraining_results.md)

## Aim 1 status and remaining work

The original Aim 1 sweep completed all 390 jobs with zero failures during this work. It still did not evaluate test edges.
Its selected validation configurations were cfg051 for Alpha and cfg032 for Theta.
Aim 1 still needs its selected-checkpoint test comparison and the final team table.
A final clinical procedure needs a separate inference plan that includes label-dependent selection and multiple comparisons.
Learned curvature, 16 dimensions, ComBat, and auxiliary supervised/link losses remain untested extensions.
