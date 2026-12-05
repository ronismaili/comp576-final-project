---
title: "Results: Final Summary, Aim 2 Models Above Chance"
type: results
sources: [fhnn-vci-code]
tags: [final-project, results, aim2, moca, final, above-chance, alpha, theta]
updated: 2026-12-05
---

# Results: Final Summary, Aim 2 Models Above Chance

This page lists every Aim 2 model in the wiki whose **BA or ROC-AUC 95% CI does not include 0.5**, with all its statistics. It covers the pre-specified FHNN models, the subnetwork variants, the nested and exhaustive tuning, the exploratory models and the tabular foundation models (TFMs), in both bands. Of 309 brain-only result rows, **65 have a CI fully above 0.5** (23 by BA and AUC, 19 by BA only, 23 by AUC only). Only the pre-specified alpha M4 for the 6-month task also passes a correction for multiple tests. All numbers are aggregate. Part of [[results-overview]]. The Aim 1 summary is [[results-final-aim1-best]].

## Selection rule
- A row is on this page when the lower limit of the BA 95% CI or of the AUC 95% CI is above 0.5. The rule uses the full-precision limits from the summary CSVs in `results/aim2/`. The source pages round some limits to 0.50, so a few rows here show "0.50" there (for example `edges_ab` + `lr`, lower BA limit 0.502).
- **Bold** marks the CI that is above 0.5. The column "CI above 0.5" gives the same information.
- 3 rows have a CI fully **below** 0.5 (worse than chance). They are not "above chance", so they are only in § 7.
- The CIs are 2000 class-stratified subject bootstraps of one model. **They do not correct for the number of models.** With 309 brain-only rows, some rows pass by chance. Read the corrected p (Holm or max-T) for each claim.
- The rows that use the 1-month MoCA as an input (references and `resid` models) are not brain-only. They are in § 6.

## How to read the tables
- **Tasks.** `1-month class` (`current`): classify the 1-month MoCA class (impaired = MoCA ≤ 25), 71 subjects, 29 impaired. `1-month score` (`current_reg`): regress the 1-month MoCA score, then call a prediction below 25.5 impaired. `6-month score` (`moca6m`): regress the 6-month MoCA score, then call a prediction below 25.5 impaired, 52 subjects, 16 impaired. The input is always the visit-1 brain graph.
- **Metrics.** Impaired is the positive class. BA = balanced accuracy (chance 0.50). AUC = ROC-AUC of the continuous score (chance 0.50). Sens, Spec, PPV, NPV, Acc, F1 (imp.) and Macro-F1 use the cut of the model. BA JHU / UTH = BA inside each site. MAE in MoCA points. R² = 0 means no better than the training mean. Spearman = rank correlation of the predicted and the true score (regression tasks only).
- **p values.** Perm. p = permutation p of BA for this one model (1000 within-site shuffles for the pre-specified models, 200 for the exploratory models and TFMs). Holm p = Holm over the 4 models of one task and one feature set. maxT p corrects for the best of many models: (family) over one family, (all explore) over the families `base`, `new` and `extra` as on [[results-aim2-explore]], (this TFM) over the 5 feature sets of one TFM, (brain-only, all) over every brain-only exploratory and TFM model of the task, as on [[results-aim2-tfm]]. With 200 shuffles, the smallest p is 0.005.
- **Models M1–M4** ([[impl-aim2]]): M1 = FHNN radii + random forest. M2 = radii + RBF SVM. M3 = SVM with a kernel on the FHNN product distance. M4 = FHNN tangent features + linear model (logistic regression or ridge).
- **Feature sets** of the exploratory models and TFMs: [[results-aim2-explore]] § Feature sets.

## 1. Pre-specified FHNN models (primary analysis)
Source: [[results-aim2-alpha]], [[results-aim2-subnetworks]]. No theta row and no `1-month class` row passes.

| Band | Task | Features | Model | CI above 0.5 | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Acc | F1 (imp.) | Macro-F1 | BA JHU / UTH | MAE | R² | Spearman | Perm. p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| alpha | 6-month score | 90 ROIs | M1 (radii, RF) | BA + AUC | **0.653 [0.514, 0.788]** | **0.689 [0.526, 0.837]** | 0.50 | 0.81 | 0.53 | 0.78 | 0.71 | 0.52 | 0.66 | 0.64 / 0.59 | 2.90 | -0.07 | 0.34 | 0.035 | 0.105 |
| alpha | 6-month score | 90 ROIs | M4 (tangent, linear) | BA + AUC | **0.681 [0.545, 0.819]** | **0.691 [0.519, 0.849]** | 0.50 | 0.86 | 0.62 | 0.79 | 0.75 | 0.55 | 0.69 | 0.69 / 0.59 | 2.82 | -0.06 | 0.29 | 0.012 | 0.048 |
| alpha | 6-month score | subnetwork regions (52 ROIs) | M4 (tangent, linear) | BA + AUC | **0.729 [0.590, 0.861]** | **0.759 [0.602, 0.892]** | 0.62 | 0.83 | 0.62 | 0.83 | 0.77 | 0.62 | 0.73 | 0.77 / 0.50 | 2.61 | 0.09 | 0.44 | 0.004 | 0.016 |

- **Alpha M4, 6-month task, is the only brain model that passes a correction for multiple tests:** Holm p 0.048 on 90 ROIs and 0.016 on the 52 subnetwork ROIs. This is the same model and task. With all 24 alpha tests (2 tasks × 3 feature sets × 4 models), the 52-ROI result (p 0.004) would not pass Bonferroni.
- Alpha M1 has both CIs above 0.5, but its Holm p is 0.105.
- R² is at most 0.09 in the three rows. The models rank the subjects, but they do not predict the score.

## 2. Nested tuning (unbiased)
Source: [[results-aim2-alpha]] § 5. The setting is chosen inside each outer training fold. No permutation test was run. Only the AUC CI is above 0.5.

| Band | Task | Model | Settings | CI above 0.5 | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Acc | F1 (imp.) | Macro-F1 | BA JHU / UTH | MAE | R² | Spearman | Optimistic best BA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| alpha | 6-month score | M3 (distance kernel SVM) | 1768 | AUC | 0.622 [0.483, 0.767] | **0.701 [0.540, 0.856]** | 0.44 | 0.81 | 0.50 | 0.76 | 0.69 | 0.47 | 0.63 | 0.57 / 0.78 | 4.10 | -1.03 | 0.37 | 0.781 |
| alpha | 6-month score | M1 (radii, RF) | 960 | AUC | 0.618 [0.497, 0.750] | **0.684 [0.509, 0.837]** | 0.38 | 0.86 | 0.55 | 0.76 | 0.71 | 0.44 | 0.62 | 0.65 / 0.47 | 2.63 | 0.07 | 0.38 | 0.694 |

- Nested M3 predicts scores that are not valid MoCA values (MAE 4.10, R² −1.03). Its grid uses a Gauss kernel that is not positive semi-definite ([[results-aim2-alpha]] § 4).

## 3. Exhaustive tuning, grid best (optimistic)
Source: [[results-aim2-alpha]] § 4, [[results-aim2-theta]] § 4. **These values have selection bias.** Each is the best of 884–6240 settings on the pooled out-of-fold predictions. Do not report them as performance estimates.

| Band  | Task          | Model                    | Settings | Settings at the best | Grid median BA | CI above 0.5 | BA [95% CI]              | AUC [95% CI]             | Sens | Spec | PPV  | NPV  | Acc  | F1 (imp.) | Macro-F1 | BA JHU / UTH | MAE   | R²     | Spearman | Chosen |
| ----- | ------------- | ------------------------ | -------- | -------------------- | -------------- | ------------ | ------------------------ | ------------------------ | ---- | ---- | ---- | ---- | ---- | --------- | -------- | ------------ | ----- | ------ | -------- | ------ |
| alpha | 1-month class | M4 (tangent, linear)     | 2100     | 1                    | 0.500          | BA           | **0.650 [0.532, 0.761]** | 0.629 [0.495, 0.755]     | 0.59 | 0.71 | 0.59 | 0.71 | 0.66 | 0.59      | 0.65     | 0.63 / 0.61  |       |        |          |        |
| alpha | 1-month class | M1 (radii, RF)           | 2880     | 2                    | 0.530          | BA           | **0.633 [0.516, 0.748]** | 0.618 [0.485, 0.747]     | 0.55 | 0.71 | 0.57 | 0.70 | 0.65 | 0.56      | 0.63     | 0.61 / 0.64  |       |        |          |        |
| alpha | 1-month class | M2 (radii, RBF SVM)      | 3120     | 1                    | 0.500          | BA           | **0.650 [0.534, 0.761]** | 0.577 [0.427, 0.721]     | 0.59 | 0.71 | 0.59 | 0.71 | 0.66 | 0.59      | 0.65     | 0.61 / 0.63  |       |        |          |        |
| alpha | 1-month class | M3 (distance kernel SVM) | 884      | 1                    | 0.500          | BA           | **0.616 [0.500, 0.726]** | 0.531 [0.388, 0.672]     | 0.52 | 0.71 | 0.56 | 0.68 | 0.63 | 0.54      | 0.62     | 0.53 / 0.74  |       |        |          |        |
| alpha | 6-month score | M4 (tangent, linear)     | 1050     | 2                    | 0.500          | BA + AUC     | **0.684 [0.549, 0.823]** | **0.696 [0.529, 0.851]** | 0.56 | 0.81 | 0.56 | 0.81 | 0.73 | 0.56      | 0.68     | 0.68 / 0.59  | 3.16  | -0.28  | 0.23     |        |
| alpha | 6-month score | M1 (radii, RF)           | 960      | 1                    | 0.601          | BA + AUC     | **0.694 [0.559, 0.823]** | **0.684 [0.519, 0.832]** | 0.50 | 0.89 | 0.67 | 0.80 | 0.77 | 0.57      | 0.71     | 0.72 / 0.59  | 2.93  | -0.10  | 0.31     |        |
| alpha | 6-month score | M2 (radii, RBF SVM)      | 6240     | 3                    | 0.500          | BA + AUC     | **0.729 [0.590, 0.865]** | **0.688 [0.514, 0.847]** | 0.62 | 0.83 | 0.62 | 0.83 | 0.77 | 0.62      | 0.73     | 0.75 / 0.59  | 3.06  | -0.21  | 0.24     | 1      |
| alpha | 6-month score | M3 (distance kernel SVM) | 1768     | 2                    | 0.500          | BA + AUC     | **0.781 [0.660, 0.899]** | **0.830 [0.703, 0.939]** | 0.81 | 0.75 | 0.59 | 0.90 | 0.77 | 0.68      | 0.75     | 0.74 / 0.81  | 17.99 | -30.98 | 0.49     | 1      |
| theta | 1-month class | M4 (tangent, linear)     | 2100     | 1                    | 0.500          | BA           | **0.626 [0.512, 0.736]** | 0.583 [0.444, 0.714]     | 0.59 | 0.67 | 0.55 | 0.70 | 0.63 | 0.57      | 0.62     | 0.61 / 0.56  |       |        |          |        |
| theta | 1-month class | M1 (radii, RF)           | 2880     | 1                    | 0.496          | BA           | **0.597 [0.516, 0.683]** | 0.456 [0.305, 0.608]     | 0.24 | 0.95 | 0.78 | 0.65 | 0.66 | 0.37      | 0.57     | 0.63 / 0.50  |       |        |          |        |
| theta | 1-month class | M2 (radii, RBF SVM)      | 3120     | 1                    | 0.500          | BA           | **0.644 [0.532, 0.750]** | 0.562 [0.421, 0.695]     | 0.62 | 0.67 | 0.56 | 0.72 | 0.65 | 0.59      | 0.64     | 0.61 / 0.58  |       |        |          |        |
| theta | 6-month score | M4 (tangent, linear)     | 1050     | 2                    | 0.500          | BA           | **0.642 [0.503, 0.778]** | 0.635 [0.465, 0.811]     | 0.56 | 0.72 | 0.47 | 0.79 | 0.67 | 0.51      | 0.63     | 0.62 / 0.66  | 3.36  | -0.51  | 0.25     |        |
| theta | 6-month score | M1 (radii, RF)           | 960      | 1                    | 0.521          | BA           | **0.615 [0.503, 0.740]** | 0.536 [0.345, 0.726]     | 0.31 | 0.92 | 0.62 | 0.75 | 0.73 | 0.42      | 0.62     | 0.63 / 0.50  | 2.82  | -0.02  | 0.22     |        |
| theta | 6-month score | M2 (radii, RBF SVM)      | 6240     | 1                    | 0.500          | BA + AUC     | **0.719 [0.583, 0.844]** | **0.684 [0.502, 0.842]** | 0.69 | 0.75 | 0.55 | 0.84 | 0.73 | 0.61      | 0.70     | 0.74 / 0.56  | 3.13  | -0.30  | 0.26     |        |

- 14 of 16 grid-best rows pass, but only 2 of 16 nested rows pass (§ 2). Most of the gain is selection bias.
- Alpha M3, 6-month task: predictions from −34 to 87 on a 0–30 scale (MAE 17.99). It is a ranking result, not a score prediction.
- Alpha M3, 1-month task: the lower BA limit is 0.5004.

## 4. Exploratory models (classical)
Source: [[results-aim2-explore]]. **Exploratory and post hoc.** 51 models for `1-month class`, 59 for `1-month score` and 63 for `6-month score`, as counted on [[results-aim2-explore]]. Sorted by BA.

### 1-month class
| Features        | Model    | Family | CI above 0.5 | BA [95% CI]              | AUC [95% CI]             | Sens | Spec | PPV  | NPV  | Acc  | F1 (imp.) | Macro-F1 | BA JHU / UTH | MAE | R²  | Spearman | Perm. p | maxT p (family) | maxT p (all explore) | maxT p (brain-only, all) |
| --------------- | -------- | ------ | ------------ | ------------------------ | ------------------------ | ---- | ---- | ---- | ---- | ---- | --------- | -------- | ------------ | --- | --- | -------- | ------- | --------------- | -------------------- | ------------------------ |
| `graph_alpha`   | `hgb`    | new    | BA + AUC     | **0.702 [0.591, 0.808]** | **0.704 [0.566, 0.835]** | 0.69 | 0.71 | 0.62 | 0.77 | 0.70 | 0.66      | 0.70     | 0.63 / 0.73  |     |     |          | 0.010   | 0.060           | 0.104                | 0.104                    |
| `graph_alpha`   | `gp`     | new    | BA + AUC     | **0.677 [0.566, 0.780]** | **0.667 [0.525, 0.794]** | 0.76 | 0.60 | 0.56 | 0.78 | 0.66 | 0.65      | 0.66     | 0.61 / 0.72  |     |     |          | 0.005   | 0.164           | 0.229                | 0.229                    |
| `subnet_alpha`  | `gp`     | new    | BA + AUC     | **0.640 [0.539, 0.739]** | **0.667 [0.539, 0.789]** | 0.83 | 0.45 | 0.51 | 0.79 | 0.61 | 0.63      | 0.60     | 0.53 / 0.70  |     |     |          | 0.045   | 0.388           | 0.478                | 0.478                    |
| `graph_alpha`   | `rf`     | base   | BA + AUC     | **0.634 [0.523, 0.739]** | **0.680 [0.540, 0.801]** | 0.48 | 0.79 | 0.61 | 0.69 | 0.66 | 0.54      | 0.64     | 0.63 / 0.58  |     |     |          | 0.040   | 0.398           | 0.542                | 0.542                    |
| `tangent_theta` | `tan_lr` | base   | BA           | **0.633 [0.516, 0.750]** | 0.559 [0.410, 0.704]     | 0.55 | 0.71 | 0.57 | 0.70 | 0.65 | 0.56      | 0.63     | 0.68 / 0.43  |     |     |          | 0.055   | 0.423           | 0.567                | 0.567                    |
| `edges_ab`      | `lr`     | base   | BA           | **0.612 [0.502, 0.718]** | 0.573 [0.430, 0.706]     | 0.41 | 0.81 | 0.60 | 0.67 | 0.65 | 0.49      | 0.61     | 0.66 / 0.46  |     |     |          | 0.075   | 0.562           | 0.682                | 0.682                    |
| `tangent_alpha` | `tan_lr` | base   | BA           | **0.612 [0.506, 0.722]** | 0.562 [0.415, 0.702]     | 0.41 | 0.81 | 0.60 | 0.67 | 0.65 | 0.49      | 0.61     | 0.66 / 0.46  |     |     |          | 0.070   | 0.562           | 0.682                | 0.682                    |
| `subnet_alpha`  | `rf`     | base   | AUC          | 0.610 [0.499, 0.720]     | **0.660 [0.529, 0.783]** | 0.48 | 0.74 | 0.56 | 0.67 | 0.63 | 0.52      | 0.61     | 0.58 / 0.64  |     |     |          | 0.085   | 0.572           | 0.692                | 0.692                    |
| `graph_alpha`   | `et`     | new    | AUC          | 0.605 [0.491, 0.709]     | **0.709 [0.574, 0.827]** | 0.45 | 0.76 | 0.57 | 0.67 | 0.63 | 0.50      | 0.61     | 0.58 / 0.58  |     |     |          | 0.080   | 0.657           | 0.741                | 0.741                    |
| `subnet_alpha`  | `et`     | new    | AUC          | 0.580 [0.458, 0.698]     | **0.662 [0.528, 0.783]** | 0.52 | 0.64 | 0.50 | 0.66 | 0.59 | 0.51      | 0.58     | 0.55 / 0.57  |     |     |          | 0.199   | 0.796           | 0.866                | 0.866                    |
| `subnet_alpha`  | `hgb`    | new    | AUC          | 0.563 [0.447, 0.675]     | **0.663 [0.538, 0.788]** | 0.48 | 0.64 | 0.48 | 0.64 | 0.58 | 0.48      | 0.56     | 0.53 / 0.60  |     |     |          | 0.234   | 0.896           | 0.930                | 0.930                    |
| `graph_alpha`   | `knn`    | new    | AUC          | 0.530 [0.413, 0.647]     | **0.641 [0.504, 0.770]** | 0.66 | 0.40 | 0.43 | 0.63 | 0.51 | 0.52      | 0.51     | 0.58 / 0.45  |     |     |          | 0.413   | 0.965           | 0.990                | 0.990                    |

### 1-month score
| Features | Model | Family | CI above 0.5 | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Acc | F1 (imp.) | Macro-F1 | BA JHU / UTH | MAE | R² | Spearman | Perm. p | maxT p (family) | maxT p (all explore) | maxT p (brain-only, all) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `graph_alpha` | `et` | new | BA + AUC | **0.679 [0.568, 0.779]** | **0.689 [0.558, 0.810]** | 0.62 | 0.74 | 0.62 | 0.74 | 0.69 | 0.62 | 0.68 | 0.74 / 0.60 | 2.81 | 0.08 | 0.34 | 0.010 | 0.050 | 0.080 | 0.100 |
| `fhnn_rad` | `et` | new | BA + AUC | **0.633 [0.523, 0.743]** | **0.672 [0.544, 0.796]** | 0.55 | 0.71 | 0.57 | 0.70 | 0.65 | 0.56 | 0.63 | 0.58 / 0.66 | 2.86 | 0.02 | 0.30 | 0.025 | 0.219 | 0.398 | 0.438 |
| `fhnn_tan` | `enet` | extra | BA | **0.625 [0.510, 0.732]** | 0.634 [0.500, 0.764] | 0.66 | 0.60 | 0.53 | 0.71 | 0.62 | 0.58 | 0.62 | 0.63 / 0.58 | 2.93 | -0.01 | 0.27 | 0.020 | 0.249 | 0.483 | 0.527 |
| `graph_alpha` | `kridge` | extra | BA + AUC | **0.621 [0.510, 0.730]** | **0.659 [0.519, 0.788]** | 0.55 | 0.69 | 0.55 | 0.69 | 0.63 | 0.55 | 0.62 | 0.61 / 0.56 | 2.88 | 0.05 | 0.27 | 0.025 | 0.259 | 0.512 | 0.562 |
| `graph_theta` | `lr` | base | BA | **0.615 [0.502, 0.727]** | 0.577 [0.439, 0.713] | 0.59 | 0.64 | 0.53 | 0.69 | 0.62 | 0.56 | 0.61 | 0.63 / 0.49 | 2.99 | 0.01 | 0.17 | 0.030 | 0.408 | 0.607 | 0.652 |
| `subnet_alpha` | `hgb` | new | AUC | 0.597 [0.485, 0.714] | **0.649 [0.518, 0.776]** | 0.55 | 0.64 | 0.52 | 0.68 | 0.61 | 0.53 | 0.60 | 0.53 / 0.70 | 2.71 | 0.03 | 0.27 | 0.100 | 0.557 | 0.726 | 0.761 |
| `subnet_alpha` | `knn` | new | AUC | 0.592 [0.471, 0.709] | **0.636 [0.502, 0.771]** | 0.52 | 0.67 | 0.52 | 0.67 | 0.61 | 0.52 | 0.59 | 0.55 / 0.56 | 2.87 | 0.05 | 0.29 | 0.100 | 0.577 | 0.736 | 0.791 |
| `subnet_alpha` | `et` | new | AUC | 0.579 [0.462, 0.690] | **0.659 [0.530, 0.776]** | 0.59 | 0.57 | 0.49 | 0.67 | 0.58 | 0.53 | 0.57 | 0.53 / 0.60 | 2.78 | 0.04 | 0.29 | 0.154 | 0.672 | 0.816 | 0.856 |
| `graph_alpha` | `knn` | new | AUC | 0.568 [0.452, 0.683] | **0.655 [0.529, 0.777]** | 0.52 | 0.62 | 0.48 | 0.65 | 0.58 | 0.50 | 0.57 | 0.58 / 0.50 | 2.90 | 0.11 | 0.25 | 0.159 | 0.746 | 0.871 | 0.915 |
| `subnet_alpha` | `kridge` | extra | AUC | 0.550 [0.432, 0.665] | **0.637 [0.502, 0.759]** | 0.55 | 0.55 | 0.46 | 0.64 | 0.55 | 0.50 | 0.54 | 0.55 / 0.50 | 2.87 | 0.05 | 0.27 | 0.179 | 0.776 | 0.950 | 0.965 |

### 6-month score (brain-only)
| Features       | Model   | Family | CI above 0.5 | BA [95% CI]              | AUC [95% CI]             | Sens | Spec | PPV  | NPV  | Acc  | F1 (imp.) | Macro-F1 | BA JHU / UTH | MAE  | R²    | Spearman | Perm. p | maxT p (family) | maxT p (all explore) | maxT p (brain-only, all) |
| -------------- | ------- | ------ | ------------ | ------------------------ | ------------------------ | ---- | ---- | ---- | ---- | ---- | --------- | -------- | ------------ | ---- | ----- | -------- | ------- | --------------- | -------------------- | ------------------------ |
| `fhnn_tan`     | `bayes` | extra  | BA + AUC     | **0.674 [0.535, 0.809]** | **0.719 [0.556, 0.865]** | 0.62 | 0.72 | 0.50 | 0.81 | 0.69 | 0.56      | 0.66     | 0.68 / 0.62  | 3.91 | -0.68 | 0.19     | 0.025   | 0.164           | 0.289                | 0.333                    |
| `graph_alpha`  | `huber` | extra  | BA + AUC     | **0.653 [0.514, 0.788]** | **0.714 [0.566, 0.847]** | 0.50 | 0.81 | 0.53 | 0.78 | 0.71 | 0.52      | 0.66     | 0.67 / 0.56  | 3.55 | -0.46 | 0.31     | 0.060   | 0.274           | 0.453                | 0.498                    |
| `fhnn_rad`     | `et`    | new    | BA           | **0.649 [0.524, 0.785]** | 0.637 [0.453, 0.807]     | 0.44 | 0.86 | 0.58 | 0.78 | 0.73 | 0.50      | 0.66     | 0.65 / 0.59  | 2.74 | 0.05  | 0.35     | 0.050   | 0.284           | 0.473                | 0.507                    |
| `fhnn_tan`     | `pls`   | new    | BA           | **0.635 [0.507, 0.774]** | 0.623 [0.453, 0.790]     | 0.44 | 0.83 | 0.54 | 0.77 | 0.71 | 0.48      | 0.64     | 0.60 / 0.62  | 2.78 | -0.14 | 0.34     | 0.065   | 0.388           | 0.582                | 0.612                    |
| `subnet_alpha` | `hgb`   | new    | AUC          | 0.635 [0.497, 0.774]     | **0.674 [0.509, 0.828]** | 0.44 | 0.83 | 0.54 | 0.77 | 0.71 | 0.48      | 0.64     | 0.65 / 0.56  | 2.71 | -0.00 | 0.28     | 0.080   | 0.388           | 0.582                | 0.612                    |
| `graph_alpha`  | `mlp`   | extra  | BA + AUC     | **0.632 [0.510, 0.757]** | **0.715 [0.568, 0.852]** | 0.38 | 0.89 | 0.60 | 0.76 | 0.73 | 0.46      | 0.64     | 0.61 / 0.62  | 2.90 | -0.22 | 0.35     | 0.095   | 0.398           | 0.597                | 0.632                    |
| `edges_alpha`  | `bayes` | extra  | AUC          | 0.622 [0.486, 0.760]     | **0.684 [0.528, 0.825]** | 0.44 | 0.81 | 0.50 | 0.76 | 0.69 | 0.47      | 0.63     | 0.60 / 0.59  | 2.91 | -0.10 | 0.31     | 0.154   | 0.478           | 0.706                | 0.726                    |
| `graph_alpha`  | `lr`    | base   | AUC          | 0.542 [0.427, 0.663]     | **0.653 [0.503, 0.797]** | 0.25 | 0.83 | 0.40 | 0.71 | 0.65 | 0.31      | 0.54     | 0.52 / 0.50  | 3.33 | -0.34 | 0.13     | 0.194   | 0.940           | 0.980                | 0.985                    |
| `graph_alpha`  | `enet`  | extra  | AUC          | 0.510 [0.403, 0.622]     | **0.700 [0.559, 0.837]** | 0.19 | 0.83 | 0.33 | 0.70 | 0.63 | 0.24      | 0.50     | 0.46 / 0.59  | 3.24 | -0.31 | 0.15     | 0.318   | 0.950           | 0.995                | 0.995                    |

- **No exploratory row passes the max-T correction.** The lowest p: `graph_alpha` + `et`, 1-month score, maxT p 0.080 (all explore) and 0.100 (brain-only, all). For the 1-month class: `graph_alpha` + `hgb`, 0.104.
- The alpha graph metrics (`graph_alpha`) with a nonlinear model give the highest 1-month values. The family `new` was chosen after this pattern was known ([[results-aim2-explore]] § 1).
- `fhnn_tan` + `bayes` and `graph_alpha` + `huber` have the highest 6-month AUC, but R² −0.68 and −0.46.

## 5. Tabular foundation models
Source: [[results-aim2-tfm]] and the model pages ([[results-aim2-tfm-tabpfn]], [[results-aim2-tfm-tabicl]], [[results-aim2-tfm-mitra]], [[results-aim2-tfm-tabdpt]], [[results-aim2-tfm-limix]], [[results-aim2-tfm-tabfm]]). **Exploratory and post hoc.** In-context learning with no fine-tuning, 5 feature sets each. Sorted by BA.

### 1-month score
| Features | Model | TFM | CI above 0.5 | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Acc | F1 (imp.) | Macro-F1 | BA JHU / UTH | MAE | R² | Spearman | Perm. p | maxT p (this TFM) | maxT p (brain-only, all) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `graph_alpha` | `limix` | limix | BA | **0.644 [0.528, 0.755]** | 0.635 [0.498, 0.765] | 0.62 | 0.67 | 0.56 | 0.72 | 0.65 | 0.59 | 0.64 | 0.61 / 0.67 | 2.92 | -0.02 | 0.19 | 0.025 | 0.065 | 0.378 |
| `graph_alpha` | `tabicl` | tabicl | BA + AUC | **0.638 [0.522, 0.748]** | **0.697 [0.559, 0.816]** | 0.59 | 0.69 | 0.57 | 0.71 | 0.65 | 0.58 | 0.64 | 0.61 / 0.61 | 2.80 | 0.07 | 0.30 | 0.030 | 0.090 | 0.413 |
| `graph_alpha` | `mitra` | mitra | BA | **0.638 [0.523, 0.750]** | 0.590 [0.442, 0.732] | 0.59 | 0.69 | 0.57 | 0.71 | 0.65 | 0.58 | 0.64 | 0.63 / 0.56 | 2.96 | 0.01 | 0.19 | 0.005 | 0.045 | 0.413 |
| `subnet_ab` | `limix` | limix | BA + AUC | **0.638 [0.520, 0.750]** | **0.666 [0.536, 0.789]** | 0.59 | 0.69 | 0.57 | 0.71 | 0.65 | 0.58 | 0.64 | 0.58 / 0.66 | 2.96 | -0.10 | 0.24 | 0.035 | 0.095 | 0.413 |
| `subnet_alpha` | `tabfm` | tabfm | BA + AUC | **0.617 [0.507, 0.722]** | **0.669 [0.539, 0.788]** | 0.76 | 0.48 | 0.50 | 0.74 | 0.59 | 0.60 | 0.59 | 0.63 / 0.56 | 2.89 | 0.02 | 0.29 | 0.090 | 0.174 | 0.627 |
| `pca20_edges_alpha` | `limix` | limix | BA + AUC | **0.617 [0.506, 0.727]** | **0.671 [0.535, 0.800]** | 0.45 | 0.79 | 0.59 | 0.67 | 0.65 | 0.51 | 0.62 | 0.68 / 0.49 | 2.78 | 0.01 | 0.25 | 0.030 | 0.144 | 0.627 |
| `pca20_edges_alpha` | `tabdpt` | tabdpt | BA + AUC | **0.612 [0.502, 0.722]** | **0.663 [0.525, 0.789]** | 0.41 | 0.81 | 0.60 | 0.67 | 0.65 | 0.49 | 0.61 | 0.61 / 0.53 | 2.78 | 0.06 | 0.27 | 0.045 | 0.109 | 0.672 |
| `graph_alpha` | `tabfm` | tabfm | AUC | 0.600 [0.490, 0.706] | **0.656 [0.523, 0.782]** | 0.72 | 0.48 | 0.49 | 0.71 | 0.58 | 0.58 | 0.58 | 0.63 / 0.54 | 2.92 | 0.00 | 0.23 | 0.050 | 0.239 | 0.741 |
| `subnet_alpha` | `tabpfn` | tabpfn | AUC | 0.589 [0.484, 0.694] | **0.653 [0.518, 0.785]** | 0.34 | 0.83 | 0.59 | 0.65 | 0.63 | 0.43 | 0.58 | 0.63 / 0.51 | 2.91 | -0.06 | 0.21 | 0.040 | 0.090 | 0.806 |
| `pca20_edges_alpha` | `tabicl` | tabicl | AUC | 0.580 [0.463, 0.698] | **0.704 [0.569, 0.821]** | 0.52 | 0.64 | 0.50 | 0.66 | 0.59 | 0.51 | 0.58 | 0.66 / 0.43 | 2.69 | 0.13 | 0.34 | 0.114 | 0.403 | 0.846 |
| `subnet_alpha` | `limix` | limix | AUC | 0.580 [0.458, 0.697] | **0.663 [0.530, 0.787]** | 0.52 | 0.64 | 0.50 | 0.66 | 0.59 | 0.51 | 0.58 | 0.61 / 0.50 | 2.82 | -0.04 | 0.26 | 0.119 | 0.368 | 0.846 |
| `fhnn_tan` | `tabfm` | tabfm | AUC | 0.563 [0.446, 0.679] | **0.647 [0.511, 0.772]** | 0.48 | 0.64 | 0.48 | 0.64 | 0.58 | 0.48 | 0.56 | 0.55 / 0.58 | 2.78 | 0.09 | 0.33 | 0.134 | 0.438 | 0.930 |
| `graph_alpha` | `tabdpt` | tabdpt | AUC | 0.507 [0.460, 0.548] | **0.639 [0.501, 0.775]** | 0.97 | 0.05 | 0.41 | 0.67 | 0.42 | 0.58 | 0.33 | 0.50 / 0.49 | 3.08 | -0.01 | 0.27 | 0.398 | 0.816 | 1.000 |

### 6-month score
| Features | Model | TFM | CI above 0.5 | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Acc | F1 (imp.) | Macro-F1 | BA JHU / UTH | MAE | R² | Spearman | Perm. p | maxT p (this TFM) | maxT p (brain-only, all) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `fhnn_tan` | `tabicl` | tabicl | BA | **0.646 [0.507, 0.781]** | 0.595 [0.411, 0.771] | 0.62 | 0.67 | 0.45 | 0.80 | 0.65 | 0.53 | 0.63 | 0.61 / 0.66 | 3.26 | -0.17 | 0.22 | 0.040 | 0.189 | 0.522 |
| `fhnn_tan` | `limix` | limix | AUC | 0.597 [0.490, 0.719] | **0.677 [0.505, 0.842]** | 0.25 | 0.94 | 0.67 | 0.74 | 0.73 | 0.36 | 0.60 | 0.62 / 0.50 | 2.65 | 0.08 | 0.39 | 0.065 | 0.239 | 0.831 |

- **No TFM row passes the brain-only max-T correction** (lowest 0.378, `graph_alpha` + LimiX, 1-month score).
- `graph_alpha` + Mitra has maxT p 0.045 over the 5 feature sets of Mitra only. Over all brain-only models it is 0.413.
- TabFM ran with 2 ensemble members instead of 32, so its values probably understate it.

## 6. Models with the 1-month MoCA as an input (not brain-only)
Source: [[results-aim2-alpha]] § 2, [[results-aim2-explore]] § 3. 6-month task. The two references appear in every pre-specified table with the same values. They are listed once.

| Model | Source | CI above 0.5 | BA [95% CI] | AUC [95% CI] | Sens | Spec | PPV | NPV | Acc | F1 (imp.) | Macro-F1 | BA JHU / UTH | MAE | R² | Spearman | Perm. p | maxT p (all explore) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| carry forward the 1-month class | reference | BA + AUC | **0.764 [0.639, 0.882]** | **0.855 [0.714, 0.961]** | 0.75 | 0.78 | 0.60 | 0.88 | 0.77 | 0.67 | 0.75 | 0.72 / 0.81 |  |  |  |  |  |
| linear regression on the 1-month MoCA | reference | BA + AUC | **0.806 [0.681, 0.913]** | **0.843 [0.705, 0.951]** | 0.75 | 0.86 | 0.71 | 0.89 | 0.83 | 0.73 | 0.80 | 0.78 / 0.84 | 2.12 | 0.39 | 0.59 |  |  |
| `subnet_alpha` + `resid` (1-month MoCA, then brain residual) | explore base | BA + AUC | **0.792 [0.663, 0.899]** | **0.844 [0.705, 0.951]** | 0.75 | 0.83 | 0.67 | 0.88 | 0.81 | 0.71 | 0.78 | 0.75 / 0.84 | 2.15 | 0.38 | 0.59 | 0.005 | 0.010 |
| `strength_alpha` + `resid` (1-month MoCA, then brain residual) | explore base | BA + AUC | **0.760 [0.625, 0.878]** | **0.826 [0.689, 0.934]** | 0.69 | 0.83 | 0.65 | 0.86 | 0.79 | 0.67 | 0.76 | 0.71 / 0.84 | 2.30 | 0.33 | 0.54 | 0.005 | 0.025 |
| `fhnn_tan` + `resid` (1-month MoCA, then brain residual) | explore base | BA + AUC | **0.792 [0.663, 0.899]** | **0.852 [0.720, 0.955]** | 0.75 | 0.83 | 0.67 | 0.88 | 0.81 | 0.71 | 0.78 | 0.75 / 0.84 | 2.16 | 0.38 | 0.59 | 0.005 | 0.010 |
| `subnet_ab` + `resid` (1-month MoCA, then brain residual) | explore base | BA + AUC | **0.792 [0.663, 0.899]** | **0.845 [0.707, 0.951]** | 0.75 | 0.83 | 0.67 | 0.88 | 0.81 | 0.71 | 0.78 | 0.75 / 0.84 | 2.13 | 0.39 | 0.59 | 0.005 | 0.010 |

- These are the best Aim 2 models. The p of the `resid` rows comes from the 1-month MoCA, not from the brain. The brain residual does not improve on the 1-month MoCA alone (BA 0.76–0.79 against 0.806, MAE 2.13–2.30 against 2.12).

## 7. Rows below chance (CI fully below 0.5, excluded)

| Task | Features | Model | Family | BA [95% CI] | AUC [95% CI] |
|---|---|---|---|---|---|
| 1-month class | `edges_theta` | `cpm` | base | 0.364 [0.253, 0.475] | 0.434 [0.301, 0.573] |
| 1-month score | `graph_alpha` | `quant` | extra | 0.452 [0.405, 0.488] | 0.431 [0.300, 0.568] |
| 6-month score | `strength_ab` | `lr` | base | 0.444 [0.389, 0.486] | 0.427 [0.262, 0.597] |

## Meaning
- **Above chance, with correction:** only the pre-specified alpha M4 for the 6-month class (90 ROIs: BA 0.681, AUC 0.691, Holm p 0.048; 52 subnetwork ROIs: BA 0.729, AUC 0.759, Holm p 0.016). Theta does not repeat it, and it is far below the 1-month MoCA alone (BA 0.806, AUC 0.843).
- **Above chance by the CI only:** 63 other brain-only rows. They come from searches over many models and settings, and none passes Holm or max-T. Treat them as hypotheses, not findings.
- **1-month class:** no pre-specified FHNN model is above chance. The best exploratory row (`graph_alpha` + `hgb`, BA 0.702 [0.591, 0.808], AUC 0.704 [0.566, 0.835]) has maxT p 0.104.
- **Theta FHNN:** only optimistic grid-best rows pass. Two exploratory rows on theta PLV features pass by BA (`tangent_theta` + `tan_lr`, `graph_theta` + `lr`), with maxT p (all explore) 0.567 and 0.607.
- **No brain model predicts a MoCA score:** R² ≤ 0.13 in every row of this page.

## Related
[[results-overview]] · [[final-model-report]] · [[results-final-aim1-best]] · [[results-aim2-alpha]] · [[results-aim2-theta]] · [[results-aim2-subnetworks]] · [[results-aim2-explore]] · [[results-aim2-tfm]] · [[small-sample-evaluation]] · [[impl-aim2]] · [[impl-aim2-explore]]

## Sources
[[fhnn-vci-code]]
