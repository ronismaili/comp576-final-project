# Aim 2 experiment proposal

[Wiki home](index.md) | [Progress report](00_progress_report.md)

Date: 2026-12-02. This page records the experiment proposal.
Experiments E1 through E4 are complete. See [the separate results](A2_E1_4_classifier_comparison_results.md).
E5 pairwise geometry and E6 site diagnostics are complete. See [the follow-up report](A2_E5_6_validation_results.md).
The E6 within-site standardization comparison is complete. See [the E6 report](A2_E6_site_correction_results.md).
ComBat remains untested. The [fixed E7-E10 protocol](A2_E7_10_execution_protocol.md) defines the new encoder comparisons.

Start with the saved embeddings and the weighted connectivity data. Test a small set of classifiers before training more encoders.

Better link prediction may not improve cognitive classification. The two tasks reward different information.

<!-- encoder-study-status-start -->
- E7: [Completed results](A2_E7_graph_construction_results.md).
- E8: [Completed results](A2_E8_embedding_dimensions_results.md).
- E9: [Completed results](A2_E9_supervised_fine_tuning_results.md).
- E10: [Completed results](A2_E10_contrastive_pretraining_results.md).
<!-- encoder-study-status-end -->

## Current evidence

Our primary task uses 71 VCI patients: 42 normal and 29 impaired by the one-month MoCA category.
The strongest observed HGCN baseline has 54.7% balanced accuracy and 0.637 ROC-AUC, using Alpha radii with a random forest.
Its balanced-accuracy confidence interval includes chance. The current permutation analysis contains 20 shuffles, not the planned 1,000.
See the [progress report](00_progress_report.md) for all baseline results.

The code already uses full graphs for Aim 2, class-balanced classifiers, and inner selection for M2, M3, and M4.
Repeating those choices would not be a new experiment. M1 uses 500 trees with no hyperparameter selection.

Our working hypotheses are that binary graphs discard useful weights, radii omit useful geometry, or link prediction learns mostly shared connectivity.
These explanations remain hypotheses. The current results do not establish which explanation is correct.

## Lessons from the shared wiki

[Yash's exploratory results](../../VCI_FHNN/deep_learning_wiki/wiki/results/results-aim2-explore.md) provide leads for our HGCN experiments.
His Alpha graph features with gradient boosting reached 70.2% balanced accuracy for the same one-month classification task.
The corrected max-T p-value was 0.104 across 51 models. This result does not establish a reliable improvement.

His [subnetwork experiments](../../VCI_FHNN/deep_learning_wiki/wiki/results/results-aim2-subnetworks.md) did not establish an improvement for the one-month task.
His better six-month findings concern another outcome and a smaller population. They are not directly comparable with our one-month task.

## Check the target before more training

Reconfirm the scan visit, patient identifier, and one-month MoCA match for every eligible patient.
Check missing labels and the score distribution by site. Check how many scores lie near the cutoff of 26.
These checks can expose a data problem. They do not assume that the current label matching is wrong.
Do not remove patients or change the cutoff after inspecting prediction errors.

## Ranked experiments

Costs describe relative work. They are not measured runtime estimates.

| ID | Experiment | Encoder retraining | Priority |
|---|---|---|---|
| E1 | Simpler classifiers and smaller forests | No | First |
| E2 | Select the classification threshold inside training | No | First |
| E3 | Combine Alpha and Theta embeddings | No | First |
| E4 | Test weighted PLV features and combine them with embeddings | No | First |
| E5 | Use distances between regions within each patient | No | Next |
| E6 | Test site effects and feature harmonization | No for feature correction | Next |
| E7 | Compare weighted graphs and graph densities | Yes for encoder variants | Later |
| E8 | Compare embedding dimensions and curvature | Yes | Later |
| E9 | Fine-tune HGCN for cognitive classification | Yes | Later |
| E10 | Compare another pretraining objective | Yes | Stretch |

### E1 Simpler classifiers and smaller forests

Compare L2 logistic regression on the 90 radii, shrinkage linear discriminant analysis, and a regularized random forest.
Keep the current random forest as the reference.

Start with logistic strengths C = 0.01, 0.1, and 1.
For the forest, test maximum depths 2 and 4 and minimum leaf sizes 3 and 5.
Keep 500 trees and balanced class weights. Select settings inside the training patients of each outer fold.

The current forest can learn complex rules from only about 57 training patients per outer fold.
Simpler rules may generalize better. Logistic regression on radii is new here: our existing logistic model uses tangent coordinates.

Optional extension: test TabPFN on the same compact features after the simpler comparisons.
The [TabPFN paper](https://doi.org/10.1038/s41586-024-08328-6) motivates a pretrained classifier for small tabular datasets.
It does not establish performance on this MEG task. Use local inference if this extension proceeds.

### E2 Select the classification threshold inside training

Compare the default forest threshold of 0.5 with a threshold selected from inner validation predictions.
Use a small fixed grid, such as 0.3, 0.4, 0.5, 0.6, and 0.7.
Choose the threshold by balanced accuracy, then freeze it before predicting the outer test patients.

Alpha M1 has 0.637 ROC-AUC but only 37.9% sensitivity at its current threshold.
This suggests a threshold experiment, not proof that another threshold will help.
A threshold changes class decisions. It does not improve the underlying ranking or ROC-AUC.

Do not choose a threshold from the pooled predictions of all 71 evaluation patients.

### E3 Combine Alpha and Theta embeddings

Concatenate the 90 Alpha radii and 90 Theta radii into 180 features per patient.
Compare Alpha alone, Theta alone, and the combined features with the same regularized classifier.
Match patients and use the corresponding encoder for each outer fold.

The bands may contain complementary information. They may also be redundant.
This comparison uses saved features and does not require another encoder run.

### E4 Test weighted PLV features and combine them with embeddings

First test connectivity without HGCN. Use the saved full PLV matrices to compute 90 node strengths and 90 weighted clustering values.
Add four global summaries: mean PLV, PLV standard deviation, mean weighted clustering, and global efficiency.
This gives the 184-feature design from Yash's exploratory model.
Compare a regularized classifier and one shallow gradient-boosting model on these features.
Also test a regularized model on the 4,005 unique PLV values.
If we reduce the feature count, fit PCA inside the training pipeline. Try only a small range, such as 5 and 10 components.

Then compare three arms with the same classifier: connectivity alone, HGCN features alone, and both together.
This checks whether the embedding discards useful patient information or adds information beyond ordinary connectivity.

Yash's graph-feature result makes this a useful local lead, although its corrected test was inconclusive.
[Baker et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11700499/) combined PLV and hyperbolic radius features in a different MEG classification task.
That study supports the comparison, not an expected score for VCI patients.

Full PLV values are legitimate Aim 2 inputs. They must not reveal hidden target edges in an Aim 1 link-prediction experiment.

### E5 Use distances between regions within each patient

Compute hyperbolic distances between pairs of regions in each patient's embedding.
This gives 4,005 values per patient before any reduction.
Compare a small PCA representation with the current radii using the same regularized classifier.

Radii describe distance from the origin. They omit how regions lie relative to each other.
Distances within a patient's graph capture relative geometry and remain unchanged under a shared hyperbolic isometry.

This proposal differs from M3. M3 compares corresponding regions across two patients.
E5 compares pairs of regions within one patient. Both use the same saved node embeddings.

### E6 Test site effects and feature harmonization

Start with two diagnostics: predict site from the embeddings, and predict the cognitive category using site alone.
These diagnostics ask whether location could explain an apparent cognitive signal.

Then compare no correction with feature standardization within each site, using training patients to estimate each site's parameters.
Consider ComBat only after this simpler comparison. Never use the evaluation patients' MoCA labels as harmonization covariates.

[Yu et al.](https://onlinelibrary.wiley.com/doi/10.1002/hbm.24241) demonstrated connectivity harmonization in multi-site fMRI.
Applying it to MEG is an adaptation. Correction can also remove real signal when site correlates with cognitive category.

Report JHU and UTH results separately. Leave-one-site-out testing answers a different question and should remain a separate robustness analysis.
A correction fitted on known sites does not automatically handle a new site.
An unseen-site claim also requires excluding that site from encoder training and model selection.

### E7 Compare weighted graphs and graph densities

Separate two questions. First compare binary edges with PLV weights on the same retained edges.
Then compare graph densities of 5%, 10%, and 20%, with other settings fixed.

An encoder may need weaker connections or connection strengths to preserve cognition-related information.
More edges can also add noise. [Thresholding research](https://doi.org/10.1016/j.neuroimage.2017.02.005) motivates checking construction choices rather than assuming one density is optimal.

This experiment needs separate graph preparation and encoder runs.
The current loader asserts binary graphs with exactly 200 retained edges. Do not bypass that check or overwrite the shared baseline inputs.

### E8 Compare embedding dimensions and curvature

Start with 2, 4, and 8 intrinsic dimensions. Add 16 only if the smaller comparison gives a clear reason.
These require 3, 5, 9, and 17 stored hyperboloid coordinates, respectively.
Radii still provide 90 features. Tangent feature counts increase with the intrinsic dimension.

Test fixed curvature first. A learned-curvature model can be a separate extension.
[Chami et al.](https://proceedings.neurips.cc/paper_files/paper/2019/hash/0415740eaa4d9decbc8da001d3fd805f-Abstract.html) introduced layer-wise trainable curvature.
The [Baker MEG study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11700499/) also compared dimensions and curvature.
Neither result guarantees better one-month MoCA classification.

Our Aim 2 code currently requires two intrinsic dimensions and three stored coordinates.
Generalize its shape and geometry checks before using another dimension. Keep the current two-dimensional baseline unchanged.

### E9 Fine-tune HGCN for cognitive classification

Compare a frozen encoder with a small supervised classifier against an encoder fine-tuned using cognitive labels.
Start by updating only the final encoder layer. Keep the classifier small and preserve the identities of the 90 regions in its readout.

A classification loss teaches the representation to distinguish cognitive categories.
An optional auxiliary link-prediction loss can preserve graph information during fine-tuning.
Select the balance between losses using training data only.

[BrainGB](https://arxiv.org/abs/2204.07054) provides brain-network classification design recipes.
[PTGB](https://proceedings.mlr.press/v209/yang23a.html) motivates brain-specific pretraining followed by downstream adaptation.
Adapting these ideas to HGCN is our proposed experiment, not a result from those papers.

This has a higher implementation and overfitting risk with 71 labels. Compare frozen pretraining, fine-tuning, and the same small encoder trained from scratch.

### E10 Compare another pretraining objective

Compare current link-prediction pretraining with a graph-level contrastive objective.
The model should recognize two mildly changed views of the same patient's graph.
Use a small set of perturbations that retain the AAL region identities and plausible connectivity.

[GraphCL](https://papers.neurips.cc/paper_files/paper/2020/hash/3fe230348e9a12c13120749e3f9fa4cd-Abstract.html) motivates graph-level contrastive pretraining.
PTGB is the closer brain-network reference. Both require adaptation and validation on our data.

Use only allowed training graphs, including MCI where the protocol permits it.
Compare against link prediction and no pretraining. Extra MCI graphs do not create extra VCI cognitive labels.

## Secondary questions

Predicting the continuous one-month MoCA score is a useful secondary experiment.
Use ridge regression and report mean absolute error and rank correlation against a training-mean baseline.
It preserves score differences that a binary target discards. It remains a different evaluation task and must not replace the primary classification result.

Check whether recorded age, sex, or education variables are available before proposing a combined clinical model.
Compare clinical-only, brain-only, and combined models if the team approves that scope.
Do not use the one-month MoCA score to predict its own category.

## Evaluation protocol

1. Keep the same 71 patients, target definition, and five outer patient folds.
2. Keep all visits of a patient together. Use one out-of-fold primary prediction per patient.
3. Fit scalers, PCA, feature selection, site correction, classifier settings, and thresholds within the appropriate training splits.
4. For saved baseline encoders, keep the fold-specific encoder that excluded the outer evaluation patients from training and validation.
5. For new encoders, select settings and checkpoints without using the outer evaluation patients or their graphs.
6. Never promote the global Aim 1 sweep winner directly into a claim of fully unseen-patient Aim 2 evaluation.
7. Freeze the experiment family before examining its new outer-fold results. Report all planned comparisons, not only the maximum.
8. Report balanced accuracy, ROC-AUC, macro-F1, sensitivity, specificity, confidence intervals, and site results.
9. Use the planned 1,000 within-site permutations for the final chosen evaluation procedure. Repeat every label-dependent selection step in each shuffle.
10. Account for multiple comparisons. Additional random seeds test stability and do not create new independent patients.

We already inspected this population. Further comparisons remain exploratory until independent replication.
Small datasets can produce wide uncertainty even with cross-validation.
[Varoquaux](https://arxiv.org/abs/1706.07581) explains this problem in neuroimaging.
More permutations improve statistical assessment. They do not improve a classifier's predictions.

## Terms used in this proposal

Regularization limits model complexity to reduce overfitting.
PCA reduces correlated features to a smaller set of components.
Fine-tuning updates a pretrained model using the downstream task.
Harmonization adjusts systematic differences between recording sites.

## First implementation batch

Run E1 through E4 before adding encoder variants. Use compact grids and record a fixed candidate list.
Keep HGCN-only, connectivity-only, and combined models in separate result rows.
A gain from connectivity alone is useful evidence, but it is not an HGCN improvement.

Promote a small number of approaches through training-only selection.
Choose the best experiment procedure inside each outer training fold, rather than selecting a winner from the outer test scores.
If these comparisons remain near chance, prioritize E7 and E9 over an unrestricted classifier search.

## Local sources

- [Current Aim 2 implementation](../scripts/A2_00_moca_baseline.py) and [configuration](../config/A2_00_moca_baseline.yaml).
- [Saved HGCN pilot summary](../results/aim2/run_c8f0742f0d/summary.csv).
- [Shared study design](../../VCI_FHNN/deep_learning_wiki/wiki/final-project/final-project-study-design.md).
- [Shared experiment plan](../../VCI_FHNN/deep_learning_wiki/wiki/final-project/final-project-implementation-plan.md).
- [Shared literature review](../../VCI_FHNN/deep_learning_wiki/wiki/final-project/final-project-literature-search.md).
