# E6 report: training-only site correction

[Wiki home](index.md) | [Earlier follow-up](A2_E5_6_validation_results.md) | [Experiment proposal](A2_E1_10_experiment_plan.md)

Date: 2026-12-02. Status: completed fixed comparison, with exploratory limits.

## Main finding

Within-site standardization changed cognitive balanced accuracy from 69.1% to 60.0%.
The observed difference was -9.2 percentage points. Its paired 95% interval was -22.0 to +4.8 points.

The interval includes zero. This comparison does not establish a reliable improvement or a reliable decrease.
We should retain the uncorrected baseline. This experiment gives no reason to adopt this correction in the shared pipeline.

![Cognitive prediction and residual site separation before and after site scaling](A2_E6_site_correction_results.png)

## What changed

We used the same 71 VCI patients, Alpha radii, five patient folds, and fixed histogram gradient-boosting classifier.
The original encoders learned from VCI and MCI graphs. We did not retrain them or use the Aim 1 sweep winners.
The cognitive target remained a one-month MoCA score below 26 for the impaired study category.

Only the numeric classifier features changed. The original hyperbolic embeddings and their coordinates stayed unchanged.

For each outer fold and recording site, we estimated every radius feature's mean and population standard deviation from training patients.
We then applied (radius - training site mean) / training site standard deviation to patients from that known site.
A standard deviation at or below 1e-12 uses scale 1. An unknown site causes an error.

Evaluation patients never contributed to those means or standard deviations. No MoCA label entered the correction fit.

Both arms used 200 boosting iterations, depth 2, learning rate 0.05, minimum leaf size 5, and L2 penalty 1.
Both used balanced class weights, seed 0, and no early stopping.
A predicted impairment probability above 0.5 gives the impaired class.

We tuned no setting in this fixed comparison. Any later tuning must refit correction inside each inner training split.

## Cognitive results

| Features | Balanced accuracy | 95% interval | ROC-AUC | JHU BA | UTH BA |
|---|---:|---|---:|---:|---:|
| Uncorrected Alpha radii | 69.1% | 57.6%-80.3% | 0.738 | 63.2% | 79.1% |
| Within-site standardized radii | 60.0% | 49.1%-71.0% | 0.643 | 50.0% | 70.7% |

The ROC-AUC difference was -0.095, with paired interval -0.205 to +0.019.
These paired intervals resample the same patients in both arms. They condition on the saved predictions.

They do not include all training uncertainty. They are not a formal paired label-permutation test of equal model performance.

## Residual site diagnostic

We also trained the same classifier type to predict UTH versus JHU, before and after correction.
These diagnostic models use site as the target. They do not predict cognition.

| Features | Site balanced accuracy | Site ROC-AUC |
|---|---:|---:|
| Uncorrected Alpha radii | 83.6% | 0.924 |
| Within-site standardized radii | 100.0% | 1.000 |

The earlier 92.8% site score used logistic regression. The current before/after comparison uses matched gradient-boosting classifiers.
The standardized features remain separable by this nonlinear site classifier.

The diagnostic uses known site during preprocessing. It is not blind prediction of an unknown site.
Site-aware transformation can preserve or introduce distribution patterns. This test does not isolate their source.

Standardization equalizes each training site's feature means and variances. It does not force the full feature distributions to match.
We independently reproduced the transform and all 71 corrected site predictions. We found no appended site column or numerical scale failure.

The corrected site model made no errors in these saved predictions. Its empirical bootstrap interval therefore collapses to 100%.
That interval does not imply certainty for new patients or new sites.

## Permutation validation

We completed 1,000 shuffles for each of two schemes. Every new round refitted the corrected cognitive classifier.
The primary scheme preserves cognitive-category counts within each site and outer fold.
The sensitivity scheme preserves site counts only, matching the earlier shared protocol.

We reused the previous uncorrected reference null after checking its provenance, seeds, labels, classifier, and patient assignments.
The observed uncorrected predictions also reproduced the earlier baseline exactly.

| Arm | Scheme | Observed BA | Extreme shuffles | Raw p | Bonferroni p (35) |
|---|---|---:|---:|---:|---:|
| Uncorrected | Site + outer fold, primary | 69.1% | 11/1000 | 0.0120 | 0.4196 |
| Site standardized | Site + outer fold, primary | 60.0% | 115/1000 | 0.1159 | 1.0000 |
| Uncorrected | Site only, sensitivity | 69.1% | 4/1000 | 0.0050 | 0.1748 |
| Site standardized | Site only, sensitivity | 60.0% | 65/1000 | 0.0659 | 1.0000 |

An extreme shuffle reaches at least the observed balanced accuracy. We compute p as (extreme shuffles + 1) / 1,001.
This comparison adds one cognitive procedure to the previous family of 34. We therefore use a Bonferroni family size of 35.

The reference point score and raw p-value stay unchanged. Its adjusted p-value changes because the reported family expanded.
The correction concerns the reported family, not every adaptive decision in the broader project.

These tests assess association beyond the preserved groups. They do not test whether correction significantly beats the reference.
ROC-AUC remains descriptive. The complete 24-procedure selector did not rerun in these shuffles.

The corrected classifier fails both adjusted tests at 0.05. The reference also fails the specified primary correction.
This analysis does not establish a reliable cognitive gain from the correction.

## Limits and next steps

The comparison tests one correction method on the same 71 patients. It does not rule out other harmonization methods.
Correction can remove useful biological variation as well as unwanted site differences.
We did not run ComBat, leave-one-site-out testing, new encoder training, or E7-E10.

Keep this result as a controlled negative finding. Do not replace the shared preprocessing or claim a cognitive gain.
Future correction variants need a fixed plan and training-only fitting. Independent replication remains the stronger test of a selected classifier.

## Checks and saved evidence

- Five safety tests checked training-only fitting, constant features, unknown sites, input integrity, and held-out clinical-label separation.
- The short integration test passed restart checks. It reused all completed fits and shuffle records.
- The audit checked 20 observed fits, five correction parameter sets, and 2,000 permutation records.
- It independently replayed eight corrected null cross-validations and the clinical paired interval.
- Earlier results and the Aim 1 frozen source and inputs stayed unchanged.

The full E6 runner took about 5.1 minutes on this machine, using one CPU thread at lower priority.
Patient-level features, predictions, labels, and models remain under ignored `HGCN/results/aim2_site_correction/alpha_radii/`.
[Observed scores](../results/aim2_site_correction/alpha_radii/observed_summary.csv), [paired differences](../results/aim2_site_correction/alpha_radii/paired_differences.csv), and [permutation results](../results/aim2_site_correction/alpha_radii/permutation_summary.csv) support this report.

Settings are in [A2_E6_site_correction.yaml](../config/A2_E6_site_correction.yaml). Run `uv run python HGCN/scripts/A2_E6_site_correction.py status` for status.
