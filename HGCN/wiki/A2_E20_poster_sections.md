# Poster Results Conclusions and Future Work

[Figures and source tables](A2_E20_three_model_comparison.md)

## Results

**Aim 1: connection prediction.** Across 257 recordings from 185 people, ROC-AUC was 0.961 for reported FHNN, 0.957 for HGCN, and 0.954 for GCN.
Average precision was 0.959, 0.958, and 0.951, respectively.

**Aim 2: six-month cognitive prediction.** We predicted six-month Montreal Cognitive Assessment (MoCA) scores from one-month brain recordings for 52 patients.
Balanced accuracy was 72.9% for reported FHNN, 56.3% for HGCN, and 60.8% for GCN.
ROC-AUC was 0.759, 0.608, and 0.696, respectively.
Mean absolute prediction errors were 2.61, 2.92, and 2.78 MoCA points.

Four-model corrected permutation p-values were 0.016, 1.000, and 0.436, respectively.
This correction does not cover FHNN’s broader model search.
At UTH, the models identified 0, 0, and 0 of four impaired patients, respectively.

## Conclusions

Strong connection prediction did not guarantee reliable cognitive prediction.
The shared GCN and HGCN evaluation holds data, patient folds, feature count, and training settings fixed.
Reported FHNN uses different software and numerical precision, which limits conclusions about architecture alone.
Small samples, site differences, and model selection within the same cohort limit clinical generalisation.

## Future Work

- Repeat all models across random seeds with comparable tuning budgets.
- Validate on independent patients and assess transfer between hospitals.
- Test whether embeddings add information beyond one-month MoCA.
- Compare embedding dimensions and graph density under the same evaluation protocol.
