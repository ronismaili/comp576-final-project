# VCI FHNN decisions for the report and pipeline

Use this form to direct the fixes for Aim 1 (link prediction) and Aim 2 (MoCA prediction). The evidence below describes the completed runs. Your choices specify what to change next.

## Your decisions

Enter **A**, **B**, **Defer**, or a custom instruction in each row you want to act on. **A** is the recommended choice in each row. A blank row stays open. To accept all nine A choices, enter **All A** here: __________. An entry in a row overrides **All A** for that row.

| ID  | Decision                                     | A (recommended)                                                                                                | B                                                                                                                          | Your choice or instruction |
| --- | -------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| D1  | Aim 1 headline population                    | Lead with the VCI stroke cohort. Show the combined cohort second.                                              | Lead with the combined cohort. Show the VCI stroke cohort second.                                                          | B                          |
| D2  | How to handle encoder selection across folds | Document how the existing runs selected the encoder settings.                                                  | Add a new evaluation that selects encoder settings separately inside each outer training fold. **Requires new training.**  | A                          |
| D3  | Alpha versus theta at six months             | Report the paired difference and its uncertainty.                                                              | Report each band’s score and omit the claim that one band performs better.                                                 | A                          |
| D4  | Exploratory p-values                         | Report the correction across all classical models for the task. Show the model-family correction as secondary. | Show both corrections side by side and name the comparison set in each heading.                                            | A                          |
| D5  | Names for the two Aim 2 outcomes             | Use descriptive names in prose and retain the task IDs in tables and code.                                     | Use “Aim 2a” and “Aim 2b” with the outcome names and task IDs.                                                             | B                          |
| D6  | Graph settings for the methods section       | Document the completed runs and record the differences from both proposals.                                    | Also run a separate sensitivity analysis using theta and the revised 10%/10% split. **Requires new training.**             | A                          |
| D7  | Alpha sweep shortlist                        | Report the winner among the configurations actually tested.                                                    | Also test the omitted alpha configuration under the planned rule. **Requires five additional second-stage training runs.** | A                          |
| D8  | One-click runner                             | Fix the completion checks, task order, and recovery from incomplete outputs.                                   | Document the manual recovery steps and defer code changes.                                                                 | A                          |
| D9  | Six-month accuracy cutoffs                   | Show both accuracy values and label each predicted-score cutoff.                                               | Use 25.5 in the main report and show the cutoff of 26 in a sensitivity table.                                              | A                          |

**Optional limits or priorities** (for example, CPU hours for D2, D6, or D7): __________

## Evidence and completion checks

### D1. Aim 1 population

The revised proposal assigns MCI recordings to pretraining. The evaluation also includes them in the combined test result. Use the following values to check report text, tables, and figure captions. Both choices use existing results.

| Test population      | Recordings | Alpha ROC-AUC | Theta ROC-AUC |
| -------------------- | ----------:| -------------:| -------------:|
| VCI stroke cohort    | 151        | 0.9563        | 0.9609        |
| VCI and MCI combined | 257        | 0.9609        | 0.9661        |

[Revised proposal source](vci_meg_proposal_4page_revised.tex) · [Alpha results](../../results/aim1/aim1_fhnn_summary.csv) · [Theta results](../../results/aim1/theta/aim1_fhnn_summary.csv)

### D2. Independence of test subjects

Each fold excluded its own test subjects when fitting its encoder. The sweep used validation scores from all five folds to select one configuration per band. Of the 185 test subjects, 66 contributed validation data in another fold. The sweep did not score their test edges.

For A, check that the methods explain both encoder fitting and configuration selection. For B, exclude each outer test subject from every selection step for that fold. Verify subject IDs locally and report aggregate overlap counts. Label the new estimates separately from the original results. [Fold construction](../../scripts/step0_build_dataset.py) · [Sweep selection](../../scripts/run_sweep.py)

### D3. Comparison of alpha and theta

On the same 52 subjects, six-month M4 balanced accuracy was 0.681 for alpha and 0.608 for theta. The paired difference was +0.073. Its 95% interval was −0.076 to +0.236. For A, reproduce the interval by matching subjects across bands and resampling within impairment class 2,000 times with seed 0. For either choice, check that the conclusion allows an advantage for either band. [Band comparison](../../results/theta_vs_alpha_summary.md) · [Bootstrap method](../../scripts/aim2_classify.py)

### D4. Scope of the exploratory correction

For the one-month score task (`current_reg`), the alpha graph features with extra trees gave two adjusted p-values. The value was 0.0498 within the `new` family and 0.0796 across all 59 classical models. The choice changes how the report presents these two tests. For either choice, check the script descriptions, table headings, and figure labels against the comparison set used in the calculation. Keep this correction distinct from the Holm correction for the four pre-specified models. [Exploratory calculation](../../scripts/aim2_explore.py) · [Cross-family calculation](../../scripts/aim2_explore_wiki_build.py) · [Results overview](../wiki/results/results-overview.md)

### D5. Aim and outcome names

Reserve **Aim 1** for link prediction and **Aim 2** for MoCA prediction. Check each headline against the outcome, subject count, and model below. Apply the chosen names to the report, wiki templates, and figure captions. [Short report](../wiki/final-project/final-project-simplified-report.md) · [Alpha model results](../wiki/results/results-aim2-alpha.md)

| Task ID   | Outcome                                                              | Subjects | Alpha result to identify                                            |
| --------- | -------------------------------------------------------------------- | --------:| ------------------------------------------------------------------- |
| `current` | One-month impairment class                                           | 71       | Primary model M3. Balanced accuracy 0.560, Holm-adjusted p = 0.787. |
| `moca6m`  | Six-month MoCA score, then impairment class from the predicted score | 52       | Model M4. Balanced accuracy 0.681, Holm-adjusted p = 0.048.         |

### D6. Graph settings

The submitted proposal specifies theta with 5% of edges for validation and 10% for testing. The revised proposal specifies theta with 10% for each. The completed runs used alpha as primary and theta as an alternative. Both used 5% for validation and 10% for testing, leaving 170 of 200 edges visible to the encoder.

Check the final methods against the configuration for each reported result. For B, label the new theta result with its split and use separate output paths. [Submitted proposal](../../../docs/project_proposal.pdf) · [Revised proposal source](vci_meg_proposal_4page_revised.tex) · [Study configuration](../../config/study_config.yaml)

### D7. Winner of the alpha sweep

The implemented ranking rule advanced `cfg01`. The planned rule would have advanced `cfg97` instead. The five-fold alpha evaluation established `cfg36` as the winner among the configurations tested. The theta run of `cfg97` cannot resolve the alpha comparison.

For A, check that the overview and detailed results state the same limitation. For B, evaluate `cfg97` on all five original alpha folds with the original second-stage budget. Rank the planned shortlist using validation results and the planned tie rule. Record this retrospective comparison separately from the frozen winner. [Sweep audit](../wiki/results/results-aim1-alpha.md) · [Alpha sweep results](../../results/aim1/sweep/s2_summary_extended.csv)

### D8. Runner completion and recovery

The runner can skip embedding generation when a summary exists but the local embedding file is missing. It can also calculate threshold metrics before tuning produces the required predictions. A partial metrics CSV can then cause the runner to skip that step on the next run.

For A, test both cases in a temporary output location. Check that the runner rebuilds missing inputs, runs tuning before threshold metrics, and repairs a partial CSV. Verify that the completed CSV includes the pre-specified, nested, and grid-best estimates for both tasks and both bands. For B, check that the documented recovery commands produce the same complete tables. [Runner](../../run_all.py) · [Threshold metrics](../../scripts/aim2_threshold_metrics.py)

### D9. Predicted-score cutoff for accuracy

The two metrics intentionally use different cutoffs for the predicted six-month score. Seven alpha M4 predictions fall in the interval from 25.5 inclusive to 26 exclusive. Check that each reported value names its metric and cutoff. These values describe ordinary accuracy. The balanced accuracy in D3 and D5 is a different metric.

| Metric                | Predict impairment when | Alpha M4 accuracy |
| --------------------- | ----------------------- | -----------------:|
| `accuracy`            | Predicted score < 25.5  | 0.750             |
| `impairment_accuracy` | Predicted score < 26    | 0.654             |

[Metric definitions and results](../wiki/results/results-aim2-alpha.md) · [Threshold calculation](../../scripts/aim2_threshold_metrics.py)
