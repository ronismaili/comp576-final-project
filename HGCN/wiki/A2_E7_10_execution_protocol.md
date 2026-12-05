# E7-E10: fixed execution protocol

[Wiki home](index.md) | [Experiment proposal](A2_E1_10_experiment_plan.md)

Date: 2026-12-03. We fixed this plan before new outer-fold scores.
Run E7, E8, E9, and E10 in order. Save and check each report before the next experiment.

## Comparisons

| Experiment | Fixed comparison | New encoder runs |
|---|---|---:|
| E7 | Binary 5%, weighted 5%, binary 10%, binary 20% | 30 |
| E8 | 2, 4, and 8 intrinsic dimensions, curvature -1 | 20 |
| E9 | Frozen linear head, final-layer fine-tuning, supervised scratch model | 30 supervised fits |
| E10 | Link-prediction pretraining, contrastive pretraining, random frozen encoder | 10 contrastive runs |

Each comparison uses Alpha and Theta, five patient folds, and one seed.
E7 and E8 reuse the original two-dimensional baseline where settings match exactly.
E10 also reuses the original link-prediction checkpoints. No global sweep winner enters these experiments.

The 5%, 10%, and 20% graphs retain 200, 400, and 801 unique undirected edges.
Stable sorting matches the shared preprocessing. Each recording defines its own retained edges.
Weighted 5% graphs keep the same 200 edges as the binary baseline.
Weights affect message aggregation. The link decoder still predicts binary presence.

New link-prediction encoders use the original 500-epoch maximum, 100-epoch minimum, and 50-epoch patience.
Checkpoint selection uses validation edges on the declared validation patients.
Each graph variant has its own edge targets. Do not compare their link-prediction scores as shared-pair Aim 1 results.

The primary E7, E8, and E10 readout uses fixed shallow gradient boosting on 90 radii.
The secondary readout uses standardized logistic regression with C = 1.
Both use the same settings for every variant. No outer evaluation score selects a variant.

E9 uses 100 fixed supervised epochs with one linear head on 90 ordered radii.
Each outer-training partition supplies its feature scaler, class weights, and training labels.
Fine-tuning updates only the final encoder layer. The scratch arm trains both encoder layers.
All three arms disable encoder dropout for the supervised stage.

E10 uses 100 fixed contrastive epochs, learning rate 0.001, weight decay 0.001, and temperature 0.2.
Each epoch selects one recording per training patient. Different visits never become negative pairs within a batch.

Two views independently remove 10% of visible training edges. Both retain every node and its AAL identity.
The projection head maps ordered tangent coordinates through 64 hidden units to 32 outputs.
Classification discards this projection head and uses the same radii readouts as the other pretraining controls.

The random frozen encoder is the no-pretraining control. E9 separately tests supervised training from scratch.

## Patient isolation

Keep the same 71 first-visit VCI patients and the same five outer folds.
Exclude each outer evaluation patient from encoder fitting, encoder selection, clinical scaling, and classifier fitting.
Keep all visits of a patient together. MCI may supply allowed training graphs, but never supplies VCI cognitive labels.
The encoders use the original cohort-specific fold assignments. They never use the global Aim 1 sweep selection.

Fixed classifier settings avoid another label-dependent search.
The existing label-free encoder protocol can expose classifier training representations to other classifier training patients.
Thus these are comparisons of frozen representations, not a claim of fully nested encoder selection for every inner split.

## Evidence and limits

Save each completed fold atomically. Record checksums, patient roles, source hashes, configuration, and training histories.
Reject damaged results and changed frozen inputs on restart.
Keep private data and fitted models under ignored `HGCN/results/encoder_studies/`.
Use one CPU thread at lower priority. Preserve the active Aim 1 sweep and shared graph arrays.

Report balanced accuracy, ROC-AUC, macro-F1, sensitivity, specificity, site results, and patient-bootstrap intervals.
Report paired balanced-accuracy differences against the declared reference within each experiment.
Intervals condition on saved predictions. They do not include all training uncertainty or correct for adaptive comparisons.

No permutation inference runs in this first encoder-comparison batch.
All results remain exploratory because we already inspected this population and expanded the experiment family.
A later final procedure needs a separate inference plan that includes label-dependent selection and multiple comparisons.
Do not present the largest outer score as confirmed improvement.

Learned curvature, 16 dimensions, ComBat, and auxiliary supervised/link losses remain optional extensions.
These experiments do not test every possible configuration.

## Commands

Run each command only after the previous experiment report passes its checks:

```bash
uv run python HGCN/scripts/A2_E7_graph_construction.py run
uv run python HGCN/scripts/A2_E8_embedding_dimensions.py run
uv run python HGCN/scripts/A2_E9_supervised_fine_tuning.py run
uv run python HGCN/scripts/A2_E10_contrastive_pretraining.py run
```

Each runner also accepts `check` and `status`. Rerun the same `run` command to skip valid completed folds.
An interrupted fold restarts. Its earlier completed folds remain available.

## Research basis

[GraphCL](https://papers.neurips.cc/paper_files/paper/2020/hash/3fe230348e9a12c13120749e3f9fa4cd-Abstract.html) motivates graph contrastive learning from augmented views.
[PTGB](https://proceedings.mlr.press/v209/yang23a.html) motivates label-free brain-network pretraining.
Our E10 adapts these ideas to HGCN. It does not reproduce either published model.
