# HGCN: consolidated experiment record and team handoff

[Wiki home](index.md) | [Simple graphs](A2_E12_18_simple_graphs.md) | [Project description](../../docs/project_description.md)

**Snapshot: 2026-12-06. Owner: Ron. Status: completed HGCN experiments and reporting.**

This page consolidates the HGCN baseline, all five Aim 1 stages, and Aim 2 experiments E1–E20.
It is the main HGCN reference for team comparison and poster preparation. Detailed reports remain as evidence.
Earlier reports preserve their original dates and progress statements. Use this page for the current completion status.

Main team comparison: [Reported FHNN, matched HGCN, and matched GCN](A2_E20_three_model_comparison.md).

## 1. Findings to carry into the team discussion

- **Aim 1:** tuning improved Alpha and Theta link prediction. The group template remained stronger than HGCN.
- **Original Aim 2:** none of the fixed HGCN classifiers passed the declared correction after 1,000 label shuffles.
- **Exploratory Aim 2:** some high scores did not survive broader selection checks or new encoder seeds.
- **Six-month extension:** functional-region features showed a modest, uncertain classification lead.
- **Clinical reference:** the tested embeddings did not demonstrate reliable added prediction beyond one-month MoCA.

Good connection prediction and good cognitive prediction are separate results. One does not establish the other.
The six-month experiments extend Aim 2. They do not replace the original one-month task.

## 2. Shared data, model, and evaluation

| Item | HGCN setup |
|---|---|
| Default brain graph | 90 AAL regions. Binary graphs retain 200 unique connections, approximately the strongest 5% |
| Node features | One-hot region identities. Connections carry recording-specific information |
| Main bands | Alpha and Theta. Delta received an Aim 1 baseline follow-up only |
| Encoder | Two-layer HGCN on the hyperboloid, fixed curvature −1 |
| Original size | Hidden width 24. Two intrinsic dimensions, represented by three stored coordinates per region |
| Baseline training objective | Link prediction with a Fermi–Dirac decoder and the shared margin loss |
| Original budget | Maximum 500 epochs, minimum 100, patience 50. Validation selects the checkpoint |
| Aim 1 population | 257 recordings from 185 people. Primary VCI evaluation: 151 recordings from 79 patients |
| Original Aim 2 population | 71 VCI patients: 42 normal and 29 impaired by the one-month study cutoff |
| Six-month population | 52 paired VCI patients: 36 normal and 16 impaired at six months |
| Clinical cutoff | True impairment: MoCA below 26. Score-regression class cutoff: predicted score below 25.5 |
| Patient separation | Five outer patient folds. All visits of an evaluation patient stay outside encoder fitting and checkpoint selection |
| Classifier selection | Inner training folds select settings where the procedure calls for tuning |
| MCI role | Label-free encoder graphs. Original Aim 1 also evaluates MCI separately. Clinical classifiers use eligible VCI labels |
| Clinical encoder scope | Original fold-specific baseline encoders. The global Aim 1 sweep winners do not supply the clinical results |

Aim 1 also splits edges within each graph. Its encoder receives visible edges, while held-out pairs supply connection-prediction targets.
Aim 2 uses full first-visit graphs to predict cognitive outcomes. It does not hide graph edges at classifier inference.

For the augmentation comparison, both arms use VCI-only validation and testing. Only one arm adds MCI training graphs.
That comparison has a different validation population from the original common baseline. Their point scores are not interchangeable.

The model inputs and evaluation rules follow the shared FHNN preparation. Encoder operations remain specific to HGCN.
See the [pipeline](00_data_evaluation_pipeline.md), [baseline config](../config/A1_01_link_prediction.yaml), and [shared config](../../VCI_FHNN/config/study_config.yaml).

## 3. Classifiers and features

The encoder creates one embedding per region. A readout turns those embeddings into inputs for a separate patient predictor.

| ID or family | Input | One-month category prediction | Six-month score prediction |
|---|---|---|---|
| M1 | Regional radii, or distances from the hyperbolic origin | Random forest classifier | Random forest regressor |
| M2 | Regional radii | RBF support vector classifier | RBF support vector regressor |
| M3, original primary | Hyperbolic distances between corresponding regions of different patients | Geodesic-kernel SVM | Geodesic-kernel support vector regressor |
| M4 | Coordinates mapped to tangent space | Logistic regression | Ridge regression |
| Additional exploratory models | Radii, graph summaries, PLV edges, or combined features | Gradient-boosted trees, shrinkage LDA, smaller forests, PCA plus logistic regression | Not all exploratory families received a score-prediction counterpart |
| Clinical references | One-month MoCA alone | Direct logistic prediction or thresholded score prediction | Linear regression, ridge, unchanged prior score, or training mean |

Ridge predicts a number. We then apply a cutoff for the secondary impairment result.
Logistic regression predicts impairment directly. These are different training objectives.

The Baker-derived mapping contains eight overlapping functional networks and 52 distinct regions.
Network means produce eight radius features or 16 tangent features. Separate regional features produce 52 radii or 104 tangent features.
The recent 60.2% result uses **104 regional tangent features with ridge**, not eight network averages.
The encoder still processes all 90 regions. Region selection happens after embedding.

See [fixed classifiers](A2_01_final_evaluation_results.md#fixed-procedures), [early classifier comparisons](A2_E1_4_classifier_comparison_results.md), and [subnetwork helper](../../VCI_FHNN/src/subnetworks.py).

## 4. Aim 1: complete experiment inventory

| Stage | Question and change | Result and interpretation | Evidence |
|---|---|---|---|
| A1_01 | Can the shared HGCN baseline recover hidden connections? | VCI ROC-AUC: Alpha 0.9456, Theta 0.9508. Structural prediction works well | [Baseline report](00_progress_report.md#aim-1-baseline), [script](../scripts/A1_01_link_prediction.py) |
| A1_02 | Does adding MCI training graphs help VCI link prediction? | No clear gain. Both bands’ paired intervals include zero. Twenty encoders across two training arms | [Augmentation report](00_progress_report.md#controlled-mci-augmentation), [script](../scripts/A1_02_mci_augmentation.py) |
| A1_03 | Can tuning improve validation performance? | Completed 390 jobs with zero failures. Selected cfg051 for Alpha and cfg032 for Theta by validation | [Sweep record](00_experiment_log.md), [config](../config/A1_03_hyperparameter_sweep.yaml) |
| A1_04 | How do the selected checkpoints perform on reserved pairs? | VCI ROC-AUC: Alpha 0.9617, Theta 0.9575. The template remains stronger | [Final report](A1_04_final_evaluation_results.md), [script](../scripts/A1_04_final_evaluation.py) |
| A1_05 | Does the same baseline work on Delta graphs? | VCI ROC-AUC 0.9540, AP 0.9527. One seed, no Delta sweep or clinical evaluation | [Delta report](A1_05_delta_band_results.md), [script](../scripts/A1_05_delta_band.py) |

### Primary VCI link-prediction table

ROC-AUC and AP measure edge prediction. They are not cognitive-classification accuracy.
Each recording contributes a score. Patient resampling keeps repeated recordings together.

| Band | Procedure | ROC-AUC | 95% patient interval | AP |
|---|---|---:|---|---:|
| Alpha | HGCN common baseline | 0.9456 | [0.9379, 0.9530] | 0.9473 |
| Alpha | HGCN tuned | 0.9617 | [0.9560, 0.9676] | 0.9600 |
| Alpha | Group template | 0.9894 | [0.9843, 0.9934] | 0.9895 |
| Theta | HGCN common baseline | 0.9508 | [0.9437, 0.9575] | 0.9521 |
| Theta | HGCN tuned | 0.9575 | [0.9522, 0.9628] | 0.9546 |
| Theta | Group template | 0.9866 | [0.9803, 0.9919] | 0.9860 |
| Delta | HGCN common baseline | 0.9540 | [0.9464, 0.9613] | 0.9527 |
| Delta | Group template | 0.9841 | [0.9774, 0.9901] | 0.9831 |

The template scores region pairs by their frequency among training patients. It requires no neural encoder.
Common neighbors counts shared neighbors. Adamic–Adar gives less weight to shared neighbors with many connections.
All reference methods score the same evaluation pairs within a band.

Tuned-minus-baseline ROC-AUC intervals exclude zero for Alpha and Theta in this follow-up.
Alpha AP also improved. The small Theta AP gain remains uncertain.
These patients and partitions informed earlier development. This is not a new untouched test population.

### Controlled MCI augmentation

| Band | Training arm | VCI ROC-AUC | VCI AP |
|---|---|---:|---:|
| Alpha | VCI only | 0.9437 | 0.9438 |
| Alpha | Same VCI patients plus MCI | 0.9432 | 0.9441 |
| Theta | VCI only | 0.9522 | 0.9556 |
| Theta | Same VCI patients plus MCI | 0.9522 | 0.9534 |

Both arms retain the same VCI evaluation patients and positive/negative pairs. All reported paired augmentation intervals include zero.
The experiment tests the original baseline settings, not augmentation under the sweep winners.

## 5. Original Aim 2: baseline and fixed final evaluation

The MoCA categories are study labels, not independent clinical diagnoses.
A2_00 built the original classifier pipeline and ran a 20-shuffle pilot.
A2_01 retained its observed HGCN predictions, added controls, and completed 1,000 shuffles for 16 fixed procedure/band cells.
The final evaluation refines inference. It does not improve the original classifier scores.

| Band | Classifier | BA | 95% patient interval | ROC-AUC | Holm p, 16 cells |
|---|---|---:|---|---:|---:|
| Alpha | M3 | 52.3% | 40.6%–64.0% | 0.484 | 1.0000 |
| Alpha | M1 | 54.7% | 43.7%–65.8% | 0.637 | 1.0000 |
| Alpha | M4 | 48.7% | 36.9%–60.8% | 0.469 | 1.0000 |
| Alpha | M2 | 50.3% | 38.7%–62.0% | 0.527 | 1.0000 |
| Theta | M3 | 52.9% | 41.7%–63.3% | 0.500 | 1.0000 |
| Theta | M1 | 52.4% | 41.4%–63.4% | 0.443 | 1.0000 |
| Theta | M4 | 51.1% | 39.7%–62.8% | 0.502 | 1.0000 |
| Theta | M2 | 46.5% | 35.4%–57.6% | 0.510 | 1.0000 |

No fixed HGCN readout passed this correction. Raw-PLV and degree controls also failed the 16-cell correction.
The highest control point score was 65.0% BA for Theta raw-PLV SVM. It is not a confirmed clinical model.
A training-majority rule provides the 50% BA reference. Ordinary accuracy would obscure the class imbalance.

Radii tracked node degree: median Spearman correlations were −0.724 for Alpha and −0.760 for Theta.
This suggests structural information in the radius. It does not demonstrate extra cognitive information.

[Final fixed-procedure report](A2_01_final_evaluation_results.md) includes controls, confusion counts, site results, and label-shuffle distributions.

## 6. Aim 2: complete E1–E20 inventory

Unless stated otherwise, BA refers to the original one-month category task on 71 patients.
Every stage below completed. Conditional E15–E18 permutation tests did not run because the declared stability gate failed.

| Experiment | Question and tested change | Result and limit | Detailed evidence |
|---|---|---|---|
| E1 | Simpler classifiers on regional radii: logistic regression, shrinkage LDA, and smaller forests | Alpha BA 55.7%, 55.7%, and 56.4%. No reliable improvement established | [E1–E4](A2_E1_4_classifier_comparison_results.md) |
| E2 | Select an impairment probability threshold inside training folds | Alpha forest BA 54.7% → 56.6%. Theta 52.4% → 43.1%. Sensitivity gains did not generalize consistently | [E1–E4](A2_E1_4_classifier_comparison_results.md) |
| E3 | Combine Alpha and Theta radii | Logistic BA 52.8%, LDA 49.4%. No fusion advantage established | [E1–E4](A2_E1_4_classifier_comparison_results.md) |
| E4 | Compare graph summaries, radii, and their combination with linear and boosted classifiers | Alpha boosting: radii 69.1%, graph-only 70.2%, combined 63.8%. Selected high scores remain exploratory | [E1–E4](A2_E1_4_classifier_comparison_results.md) |
| E5 | Use 4,005 within-patient hyperbolic region-pair distances, with PCA and logistic regression | Alpha BA 52.7%, Theta 55.6%. Both intervals include 50% | [Geometry and validation](A2_E5_6_validation_results.md) |
| E6 | Diagnose site information, then test training-only within-site standardization of Alpha radii | Site prediction reached 92.8% BA with Alpha radii and logistic regression. Cognitive boosting BA fell from 69.1% to 60.0% after standardization | [Site diagnostic](A2_E5_6_validation_results.md), [correction](A2_E6_site_correction_results.md) |
| E7 | Retrain encoders with PLV weights or 5%, 10%, and 20% graph densities | Alpha weighted 5% reached 70.9% versus 69.1% binary. Theta binary 20% reached 64.5% versus 51.2%. Paired gain intervals include zero | [E7](A2_E7_graph_construction_results.md) |
| E8 | Compare 2, 4, and 8 intrinsic embedding dimensions at fixed curvature | Alpha BA 69.1%, 49.8%, 58.7%. Theta 51.2%, 53.0%, 52.8%. No reproducible dimension advantage established | [E8](A2_E8_embedding_dimensions_results.md) |
| E9 | Compare frozen encoders, final-layer supervised fine-tuning, and training from scratch | Alpha BA 52.2%, 46.0%, 52.3%. Theta 49.1%, 49.2%, 48.6%. Fine-tuning did not help under these settings | [E9](A2_E9_supervised_fine_tuning_results.md) |
| E10 | Compare link-prediction pretraining, contrastive pretraining, and random frozen encoders | Alpha BA 69.1%, 45.2%, 43.6%. Theta 51.2%, 41.1%, 41.8%. Contrastive pretraining did not improve the tested readout | [E10](A2_E10_contrastive_pretraining_results.md) |
| E11 | Check the Theta 20%-density lead with two new encoder seeds | New-seed mean BA was 48.7% at both densities. Paired change 0.0 pp, interval [−11.7, +12.2]. The earlier density gain did not persist | [E11](A2_E11_theta_density_stability_results.md) |
| E12 | Tune M1–M4 and select classifier families within training folds | HGCN selector BA: Alpha 52.3%, Theta 49.1%. No reliable tuning gain established | [E12](A2_E12_classifier_sweep_results.md) |
| E13 | Forecast six-month MoCA from visit-1 embeddings, one-month MoCA, or both, using 52 paired patients | Linear MoCA MAE 2.117. Graph-only selectors 2.871 Alpha, 2.805 Theta. Alpha combined MAE 2.115, an uncertain change versus linear MoCA | [E13](A2_E13_six_month_prediction_results.md) |
| E14 | Compare full regions, eight network means, and 52 separate functional-region features on both tasks | Historical Alpha six-month M4 BA: 62.2% all regions, 52.8% network means, 68.4% selected regions. Selected-region gain interval includes zero | [E14](A2_E14_functional_subnetworks_results.md) |
| E15 | Test the Alpha 52-region ridge lead across three new encoder seeds and five patient folds | New-seed BA 60.2% versus 54.9% all regions. Gain +5.32 pp, interval [−2.08, +12.62]. JHU improved and UTH worsened | [E15](A2_E15_subnetwork_seed_stability_results.md) |
| E16 | Compare functional regions with 25 fixed random sets of 52 regions, preserving bilateral pairs | Functional BA 60.2%, random median 54.6%. Two random sets matched or exceeded it. This is a diagnostic, not a p-value | [E16](A2_E16_region_count_controls_results.md) |
| E17 | Predict six-month impairment directly with logistic regression instead of ridge-score conversion | Functional-region BA 58.6% versus 60.2% for ridge. Paired change −1.62 pp, interval [−13.78, +10.42] | [E17](A2_E17_six_month_classifier_results.md) |
| E18 | Add 52-region tangent features to one-month MoCA, with matched ridge and logistic procedures | MoCA alone BA 80.6%. Combined BA 67.2% ridge, 61.9% logistic. These procedures did not demonstrate added value | [E18](A2_E18_subnetwork_moca_added_value_results.md) |
| E19 | Match Yash’s final clinical protocol and retain his original reported result | Six-month BA: Yash’s reported FHNN 72.9%, Ron’s new HGCN 56.25%. Precision and software differ. Separate reruns remain diagnostic | [Team comparison](A2_E19_team_comparison.md), [rerun diagnostics](A2_E19_comparison_handoff.md) |
| E20 | Match the Euclidean GCN to the E19 data, free dimensions, 52-region readout, and inference | GCN six-month BA 60.8%. Same current float64 environment as HGCN. Reported FHNN stays visible | [Three-model report](A2_E20_three_model_comparison.md), [protocol](A2_E20_matched_gcn_protocol.md) |

E7, E8, and E10 use gradient boosting on radii for their primary comparisons. E9 uses a matched neural head.
Compare variants within an experiment. These rows are not a ranking of otherwise identical models.

E11 tests graph density in Theta. E15 tests region selection in Alpha. They examine different hypotheses and use different new seed sets.
The original eight network means and the later 52 regional features are different readouts.

### Selection and inference checks for early leads

The E1–E4 training-only selector reached 53.4% BA, despite individual point scores near 70%.
Follow-up shuffles evaluated the selected Alpha radii and raw-graph boosting procedures. Neither passed the declared family correction.
After adding site correction, the reported Bonferroni family contained 35 procedures.
The adjusted p-value for uncorrected radii was 0.4196.
The adjusted p-value for the corrected procedure was 1.0000 under the primary site-and-fold scheme.

The fixed A2_01 evaluation instead uses Holm correction across 16 standard procedure/band cells.
These are different statistical families. Do not combine their adjusted p-values or apply them to E12–E18.
The broader E12–E18 searches did not receive new permutation validation. Their point estimates remain exploratory.

## 7. Six-month extension: results for poster consideration

### Score prediction in E13: historical encoder seed zero

MAE reports errors in MoCA points. Lower is better. The category BA is a secondary result.

| Predictor | MAE | 95% patient interval | Secondary BA |
|---|---:|---|---:|
| One-month MoCA, linear regression | 2.117 | [1.578, 2.812] | 80.6% |
| Alpha graph-only training selector | 2.871 | [2.151, 3.688] | 47.6% |
| Theta graph-only training selector | 2.805 | [2.197, 3.535] | 47.2% |
| Alpha graph + MoCA training selector | 2.115 | [1.602, 2.730] | 75.3% |
| Theta graph + MoCA training selector | 2.170 | [1.657, 2.769] | 75.7% |

The Alpha combined selector changed MAE by −0.002 versus linear MoCA, with paired interval [−0.298, +0.318].
This does not establish added value. It also does not support saying that every combined model performed worse.

### Fixed regional follow-up: three new encoder seeds

All graph scores below average separately evaluated seeds 1, 2, and 3. Clinical-only procedures need no encoder seed.
The population remains 52 patients, not 156 independent seed-patient observations.

| Features | Predictor | BA | 95% patient interval | MAE |
|---|---|---:|---|---:|
| All 90 regions | ridge | 54.9% | 44.2%–66.2% | 2.901 |
| Functional 52 regions | ridge | 60.2% | 49.4%–71.3% | 2.970 |
| Functional 52 regions | logistic | 58.6% | 47.5%–70.4% | — |
| One-month MoCA alone | ridge | 80.6% | 68.1%–91.3% | 2.135 |
| Functional regions + one-month MoCA | ridge | 67.2% | 55.2%–79.3% | 2.849 |
| One-month MoCA alone | logistic | 80.6% | 68.4%–91.3% | — |
| Functional regions + one-month MoCA | logistic | 61.9% | 50.8%–73.1% | — |

The functional-region ridge gain over all regions was +5.32 pp. Its paired interval includes zero.
The mean site change was +10.56 pp at JHU and −7.29 pp at UTH.
JHU contributes 32 paired patients, including 12 impaired patients. UTH contributes 20, including four impaired patients.

Adding regional features to MoCA increased ridge MAE by 0.714 points, with paired interval [+0.214, +1.260].
The combined logistic BA changed by −18.63 pp, with interval [−32.87, −4.75].
These conditional intervals concern the tested fits. They do not correct the earlier experiment history.

The selected-region ridge readout improved category BA while its score MAE remained near three points.
A higher category BA does not necessarily mean a better score forecast.

## 8. Figures and copy-ready poster content

[Poster Results, Conclusions, and Future Work](A2_E20_poster_sections.md).

### Figure library

| Intended use | Figure | Scope |
|---|---|---|
| E20: connection prediction | [Poster PNG](../figures/A1_E20_three_model_comparison.png), [SVG](../figures/A1_E20_three_model_comparison.svg) | Three models, all seven connection metrics |
| E20: cognitive prediction | [Poster PNG](../figures/A2_E20_three_model_comparison.png), [SVG](../figures/A2_E20_three_model_comparison.svg) | Three models, all nine classification metrics |
| E20: MoCA score table | [PNG](../figures/A2_E20_moca_score_table.png), [SVG](../figures/A2_E20_moca_score_table.svg) | Separate MAE, R², and Spearman table for all three models |
| E19: connection prediction | [Poster PNG](../figures/A1_E19_connection_prediction.png), [SVG](../figures/A1_E19_connection_prediction.svg) | Yash’s reported FHNN versus new HGCN. All seven link metrics |
| E19: cognitive prediction | [Poster PNG](../figures/A2_E19_cognitive_prediction.png), [SVG](../figures/A2_E19_cognitive_prediction.svg) | Nine clinical classification metrics and three MoCA score metrics, 52 patients |
| Aim 1 main result | [Baseline, tuned HGCN, and reference methods](A1_04_final_evaluation_results.png) | Final follow-up connection prediction |
| Original Aim 2 main result | [Fixed readouts and shuffled-label scores](A2_01_final_evaluation_results.png) | One-month categories, 71 patients |
| Explain classifier tuning | [E12 simple graph](../figures/A2_E12_classifier_tuning_simple.png) | One-month categories, 71 patients |
| Compare forecast inputs | [E13 simple graph](../figures/A2_E13_six_month_score_simple.png) | Six-month score MAE, 52 patients, historical seed zero |
| Explain functional-region lead | [E15 simple graph](../figures/A2_E15_functional_regions_simple.png) | Six-month category BA, three new seeds |
| Check region choice | [E16 simple graph](../figures/A2_E16_random_region_controls_simple.png) | Equal-size region-set diagnostic |
| Compare prediction objectives | [E17 simple graph](../figures/A2_E17_direct_classification_simple.png) | Ridge-score conversion versus direct classification |
| Show incremental clinical test | [E18 simple graph](../figures/A2_E18_moca_added_value_simple.png) | Matched MoCA-only versus combined procedures |

The [simple graph guide](A2_E12_18_simple_graphs.md) displays all six recent graphs with explanations.
Keep the population, task, band, metric, and seed scope in any reused caption.

### Suggested poster findings

**Aim 1:** HGCN recovered hidden brain-network connections well. Hyperparameter tuning improved ROC-AUC, but the group-template baseline remained stronger.

**Original Aim 2:** The fixed HGCN readouts did not exceed the declared shuffled-label reference after multiple-comparison correction.

**Exploratory extension:** Functional-region features showed a modest, uncertain six-month classification lead. The tested embeddings did not demonstrate reliable added prediction beyond one-month MoCA.

**Interpretation:** Preserving shared connection patterns does not necessarily preserve the differences needed for cognitive prediction.

### Suggested figure priority

1. Combine the team’s Aim 1 results with the group template as a visible reference.
2. Show the shared one-month clinical task before the exploratory six-month extension.
3. If space permits, show MoCA-only versus graph-plus-MoCA for the extension.
4. Keep the region-selection and random-mask diagnostics as supporting evidence.

This list proposes figure choices for team review. It does not establish independent clinical validation.

## 9. Handoff to FHNN and GCN colleagues

Use the numeric HGCN tables above for the first comparison draft. Confirm each colleague’s matching procedure before finalizing cross-method conclusions.

| Field to align | Why it matters | HGCN handoff value |
|---|---|---|
| Population and task | One-month labels and six-month outcomes use different patients | 71 for one-month categories. 52 for paired six-month outcomes |
| Band and graph rule | Different graph inputs change the task | Alpha/Theta top-200 binary graphs. Delta is a separate baseline |
| Patient folds and edge pairs | Methods need the same evaluation cases | Shared patient assignments and within-band Aim 1 pairs |
| Node features | Different information can explain a performance difference | One-hot AAL region identities |
| Intrinsic dimension | Stored hyperboloid coordinates include an extra constrained coordinate | Original HGCN: two intrinsic dimensions, three stored coordinates |
| Encoder selection scope | Global tuning can affect clinical independence | Clinical results use fold-specific baseline encoders, not global sweep winners |
| Width and tuning budget | Model capacity and search effort can differ | Original width 24. Aim 1 sweep: 390 jobs |
| Readout and classifier | A geometry comparison must identify both | M1–M4 mapping in Section 3. Recent region lead: M4 ridge |
| Clinical references | Embeddings need comparison with simpler predictors | Raw PLV, degree, majority, and one-month MoCA where appropriate |
| Seeds and summaries | A selected high seed is not a mean across fixed seeds | Historical seed zero separate from E15 new-seed mean |
| Metric and uncertainty | AUC, AP, BA, and MAE answer different questions | Report the metric, patient interval, and statistical family together |
| Site handling | Mixed-site folds do not measure unseen-site transfer | JHU and UTH included in folds. Site-specific results reported |

Archived FHNN and GCN comparisons already exist in the [earlier final findings](00_final_results_summary.md).
They are descriptive archive comparisons. Their widths, tuning budgets, coordinate dimensions, or encoder-selection scopes differ.
Partner owners should confirm the final rows and matching scope before the poster claims a controlled geometry comparison.

Relevant team entry points: [FHNN wiki](../../VCI_FHNN/deep_learning_wiki/wiki/index.md) and [GCN results](../../euclidean_gcn/RESULTS.md).

### Remaining team work

- Confirm the common headline task, population, metric, and model-selection scope.
- Collect owner-approved FHNN and GCN aggregate rows using the fields above.
- Build the shared comparison figures and select the poster narrative.
- Agree on which exploratory extension fits the available poster space.

Additional HGCN training is not required to report the experiments in this record.

## 10. Evidence limits and completion checks

These patients informed repeated experiments. The later results are follow-ups on a reused cohort, not independent clinical replication.
Patient intervals condition on saved fits. They do not include all model-training uncertainty or correct the full adaptive search.
New seeds measure training stability. They do not add patients.

Each outer clinical evaluation patient stayed outside encoder fitting, checkpoint selection, and classifier fitting.
Frozen outer-fold encoders make inner classifier tuning conditional. Inner validation patients can inform unsupervised encoder training within the outer training population.
Shared ridge target scaling and M3 normalization rules require the scope notes in the detailed reports.

Site prediction can reflect acquisition, preprocessing, population differences, or their combination. It does not isolate a cause.
No leave-one-site-out evaluation or independent external cohort ran. The site-standardization comparison does not establish successful harmonization.

The latest recorded HGCN suite passed 70 tests. E15–E18 audits re-encoded 20 checkpoints and replayed 645 outer predictor fits.
A real restart preserved 4,000 completed job files. Earlier Aim 1 training artifacts and prior clinical artifacts remained unchanged.
The final E15 stability gate failed. All four fixed follow-ups completed, but the conditional additional permutation analysis did not run.

Patient recordings, labels, embeddings, predictions, and fitted models stay under ignored local data/result folders.
Only aggregate tables, figures, code, and documentation belong in the shared repository.

### Local aggregate evidence

These links require the existing local result folders. The tables above remain readable without them.

| Stage | Local aggregate records |
|---|---|
| Aim 1 final | [Metrics](../results/final_evaluation/aim1/summary.csv), [paired changes](../results/final_evaluation/aim1/paired_differences.csv) |
| MCI augmentation | [Metrics](../results/augmentation/run_d05c378bdb/summary.csv), [paired changes](../results/augmentation/run_d05c378bdb/paired_differences.csv) |
| Delta | [Metrics](../results/delta_band/summary.csv) |
| Original Aim 2 final | [Metrics and inference](../results/final_evaluation/aim2/summary.csv) |
| E1–E4 | [Metrics](../results/aim2_experiments/exp1_4/summary.csv) |
| E5 and site diagnostic | [Observed metrics](../results/aim2_followup/validation_e5_site/observed_summary.csv) |
| E6 correction | [Observed metrics](../results/aim2_site_correction/alpha_radii/observed_summary.csv) |
| E7–E10 | [E7](../results/encoder_studies/E7/summary.csv), [E8](../results/encoder_studies/E8/summary.csv), [E9](../results/encoder_studies/E9/summary.csv), [E10](../results/encoder_studies/E10/summary.csv) |
| E11 | [Per-seed metrics](../results/encoder_studies/E11/per_seed_metrics.csv), [paired changes](../results/encoder_studies/E11/paired_changes.csv) |
| E12–E14 | [E12](../results/aim2_extended/E12/summary.csv), [E13](../results/aim2_extended/E13/summary.csv), [E14](../results/aim2_extended/E14/summary.csv) |
| E15–E18 | [Plotted aggregates](../results/subnetwork_followup/report_aggregates.csv), [E15 changes](../results/subnetwork_followup/E15/paired_changes.csv), [E16 controls](../results/subnetwork_followup/E16/region_count_comparison.csv), [E17 changes](../results/subnetwork_followup/E17/paired_changes.csv), [E18 changes](../results/subnetwork_followup/E18/paired_changes.csv) |

Run commands and source/config links remain in the [HGCN README](../README.md).
This page consolidates reporting. It does not change experiment files, saved results, or their statistical scope.
