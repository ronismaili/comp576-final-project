# Poster Results Conclusions and Future Work

[Figures and source tables](A2_E19_team_comparison.md)

## Results

**Aim 1: connection prediction.** Across 257 recordings from 185 people, FHNN achieved ROC-AUC 0.961 and average precision 0.959.
HGCN achieved 0.957 and 0.958, respectively.

**Aim 2: six-month cognitive prediction.** We predicted six-month Montreal Cognitive Assessment (MoCA) scores from one-month brain recordings for 52 patients.
FHNN achieved 72.9% balanced accuracy (95% confidence interval 59.0–86.1%).
HGCN achieved 56.3% (42.4–70.5%).
ROC-AUC was 0.759 and 0.608, respectively.
Mean absolute errors were 2.61 and 2.92 MoCA points, respectively.

The four-model corrected permutation p-values were 0.016 for FHNN and 1.000 for HGCN.
This correction does not cover FHNN’s broader model search.
At UTH, neither model identified any of the four impaired patients.

## Conclusions

Both models recovered brain connections well, but this did not ensure accurate cognitive prediction.
FHNN had the higher reported clinical score.
Software and numerical precision differences prevent us from attributing the performance gap solely to architecture.
Small samples and model selection within the same cohort limit confidence in clinical generalisation.

## Future Work

- Evaluate both models with the same software versions and numerical precision.
- Repeat training across random seeds with comparable tuning budgets.
- Validate on independent patients and assess transfer between hospitals.
- Compare against Euclidean encoders and one-month MoCA baselines.
