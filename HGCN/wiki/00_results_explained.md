# What we tested, why, and what the results mean

[Wiki home](index.md) | [Aim 1 final report](A1_04_final_evaluation_results.md) | [Aim 2 final report](A2_01_final_evaluation_results.md)

## 1. The project has two different questions

**Aim 1:** Can HGCN predict a missing connection in a brain graph?

**Aim 2:** Can the learned graph representation help predict a patient's cognitive category?

A model can answer the first question well and still answer the second poorly.
Most people share many brain-network connections. Predicting those common connections can be easier than identifying cognitive differences between patients.

```mermaid
flowchart TD
    A[MEG recordings] --> B[90 brain regions and a PLV matrix]
    B --> C[Keep the strongest connections]
    C --> D[HGCN encoder]
    D --> E[One embedding vector per brain region]
    E --> F[Aim 1: decoder scores region pairs]
    F --> G[Predict hidden connections]
    E --> H[Aim 2: summarize the regional embeddings]
    H --> I[RF, SVM, or another classifier]
    I --> J[Predict normal or impaired MoCA category]
```

The encoder learns its parameters during Aim 1. The decoder converts embeddings into edge scores.
Aim 2 normally freezes that encoder and trains a separate classifier.
E9 was an explicit exception: it tested supervised updates to the encoder.

## 2. What one graph contains

Each node represents one of the 90 AAL brain regions.
A PLV value measures phase coupling between a pair of regions during the recording.
The prepared matrix summarizes connectivity. It is not the original time series.

The main shared pipeline keeps the strongest 200 of 4,005 unique connections per recording.
This is approximately 5% density. The main adjacency matrix records retained edges as ones and other entries as zeros.
The encoder also receives one-hot region IDs. These identify regions, not patients or cognitive categories.

Alpha and Theta are separate frequency-band inputs. The team selected Alpha as the primary band.
Theta provides an alternative analysis. Each band requires its own encoder training and evaluation.

## 3. What the encoder produces

The original baseline learns two intrinsic hyperbolic dimensions. Its hyperboloid implementation stores three coordinates per region.
One patient therefore has 90 regional vectors, rather than one patient vector.
The extra stored coordinate enforces the geometry. It is not an extra independent dimension.

We need a readout before conventional patient classification.
A readout extracts information from the 90 regional embeddings in a consistent way across patients.

| Readout | What the classifier receives | Why we tested it |
|---|---|---|
| Regional radii | 90 distances from the hyperbolic origin | Compact regional summaries, motivated by the reference work |
| Tangent coordinates | 180 ordinary coordinates for the original two-dimensional model | Use more positional information with a conventional classifier |
| Product distance | A distance between two patients, summed across corresponding regions | Let an SVM use the hyperbolic geometry directly |
| Within-patient pair distances | Distances between pairs of regions inside one patient | Test relative geometry that radii omit |

For the distance-based SVM, the classifier uses a kernel rather than a conventional list of features.
The radius is a geometric feature. A radius difference alone does not prove a biological or cognitive change.

## 4. Why there are two kinds of splits

| Split | What it separates | What it tests |
|---|---|---|
| Patient split | Entire patients, including all their visits | Whether the fitted model works on an evaluation patient it did not use |
| Edge split | Visible and hidden connections inside each graph | Whether the model can predict connections absent from its input |

In the shared edge split, 5% of retained edges serve validation and 10% serve testing.
The encoder sees only the remaining training edges during link prediction.
The held-out positive edges and sampled negative pairs stay fixed for comparisons within a graph.
Each test graph contributes 20 hidden connections and 20 sampled non-edges. The scores describe that balanced evaluation.

Five-fold patient evaluation trains five separate encoders per band and configuration. The two-band baseline therefore contains ten encoders.
In each round, one patient group supplies the test cases. The other groups supply training and checkpoint-validation patients.
All visits of one person remain together.

```text
Round        Group 1   Group 2   Group 3   Group 4   Group 5
1             TEST     train*    train*    train*    train*
2             train*   TEST      train*    train*    train*
3             train*   train*    TEST      train*    train*
4             train*   train*    train*    TEST      train*
5             train*   train*    train*    train*    TEST

* The non-test patients also supply a separate checkpoint-validation subset.
```

Each patient receives an evaluation prediction once. Five models do not create five independent copies of the patient population.
We combine their held-out predictions to estimate performance across patients.

Aim 2 uses full first-visit graphs, because its target is the cognitive label rather than hidden graph edges.
Its evaluation patients still stay outside encoder fitting, checkpoint selection, and classifier fitting.

## 5. What we tested in Aim 1

| Test | Question | Finding |
|---|---|---|
| Common HGCN baseline | Does the basic implementation predict hidden edges? | Yes, it ranks held-out edges well |
| Hyperparameter sweep | Can different training settings improve that result? | Tuned ROC-AUC improved on both bands in the follow-up test comparison |
| Group template | Can shared connection frequencies explain much of the task? | Yes, this simple reference still performs better |
| Common neighbors | Do regions with shared neighbors tend to connect? | A useful non-neural reference, below tuned HGCN |
| Adamic-Adar | Does weighting rare shared neighbors help? | Another non-neural reference, below tuned HGCN |
| VCI-only versus VCI plus MCI | Do extra unlabeled graphs improve VCI edge prediction? | The controlled baseline comparison showed no clear benefit |

The simple graph references do not require neural-network training.
The template uses full binary graphs from training patients. It counts how often a region pair connects across those patients. It averages repeated visits within each patient first.
Example: a pair present in 80% of training patients receives a score of 0.8.
Every test patient in that fold receives that same template score for the pair.

Common neighbors counts shared neighbors. Adamic-Adar gives more weight to shared neighbors with fewer connections.

The sweep evaluated 150 settings separately on each band.
It screened on one fold, then trained nine finalists, including the baseline, across all five folds.
It selected cfg051 for Alpha and cfg032 for Theta using validation scores.
Only after that selection did the final evaluator score the saved test pairs.

### Final VCI edge-prediction scores

| Band | Common HGCN ROC-AUC | Tuned HGCN ROC-AUC | Tuned HGCN AP | Group-template ROC-AUC |
|---|---:|---:|---:|---:|
| Alpha | 0.9456 | 0.9617 | 0.9600 | 0.9894 |
| Theta | 0.9508 | 0.9575 | 0.9546 | 0.9866 |

These scores average recordings from the VCI test patients. They are not percentages of correctly classified patients.
The test partitions had already informed earlier development. This is a follow-up comparison, not a new independent clinical test set.

The MCI augmentation experiment used a separate controlled comparison with VCI-only validation and testing in both arms.
Its settings were the common baseline. It did not measure the augmentation effect after the later sweep.

## 6. What we tested in Aim 2

The primary classification population contains 71 VCI patients: 42 normal and 29 impaired under the study's MoCA cutoff.
The target is a one-month MoCA score below 26. It is not an independent clinical diagnosis.
The original score groups contain 42 normal, 25 mild, and four severe cases. These are study labels, not independent clinical diagnoses.
Four severe cases cannot supply that class to every test fold in five-fold evaluation.

The shared binary fallback combines mild and severe groups into 29 impaired cases.
MCI supplies pretraining graphs, not additional VCI cognitive labels.

This finalized HGCN analysis concerns one-month categories. It does not evaluate Yash's separate six-month forecasting task.

The original readouts are M3 geodesic SVM, M1 radii plus RF, M4 tangent plus logistic regression, and M2 radii plus RBF-SVM.
M1-M4 change the readout and classifier. They reuse the same HGCN encoder for a particular fold and band.
The final analysis retains those fixed procedures. The exploratory maximum from another experiment does not replace them.

| Experiment | Question | What we learned |
|---|---|---|
| E1: simpler classifiers | Was the original readout too complex for 71 patients? | No reliable classification improvement emerged |
| E2: training-only threshold selection | Would a different decision threshold improve class decisions? | No stable improvement emerged |
| E3: combine Alpha and Theta | Do the bands supply complementary information? | The tested combination did not establish an improvement |
| E4: PLV features and hybrids | Does ordinary connectivity match or complement the embeddings? | Some high point scores appeared, but selection and permutation checks limited their interpretation |
| E5: regional pair distances | Did the radius summary discard useful relative geometry? | The tested distance readout remained uncertain |
| E6: site diagnostics and correction | Could scanner/site differences explain apparent signal? | Site was predictable, and simple within-site correction did not improve cognition prediction |
| E7: weights and density | Did binary 5% graphs discard useful information? | Weighted Alpha and denser Theta produced uncertain leads |
| E8: 2, 4, or 8 dimensions | Did a small embedding lack capacity? | Larger dimensions did not improve Alpha classification |
| E9: supervised fine-tuning | Would cognitive labels improve the encoder's representation? | The tested final-layer update did not improve the matched classifier |
| E10: contrastive pretraining | Would distinguishing augmented patient graphs help? | It performed worse with the tested radii readout |
| E11: repeat the Theta density lead | Was the original gain stable across encoder-training seeds? | No: both densities averaged 48.7% balanced accuracy across the two new seeds |

These experiments tested different explanations for weak classification. They were not eleven independent confirmations on new patient cohorts.
We reported their outcomes and limits rather than selecting only the largest score.

### Why the final controls matter

Raw connectivity gives the classifier the 4,005 PLV values directly.
Binary degree gives it only each region's number of connections.
The majority reference predicts the most common training class.

These references ask whether HGCN adds information beyond simpler inputs.
The final analysis uses the same RF and RBF-SVM procedures for the embedding, raw, and degree inputs where applicable.
A lower RF/SVM score does not mean a method failed to run. It can be a valid negative result.

## 7. What the metrics and checks tell us

| Measure | Plain meaning |
|---|---|
| Link ROC-AUC | How well edge scores rank real hidden connections above non-edges |
| Link AP | Precision-recall ranking performance on the evaluated edge pairs |
| Clinical balanced accuracy | Average of the correct-classification rates for normal and impaired patients |
| Macro-F1 | Equal-weight average of each class's precision-recall F1 score |
| Confusion matrix | Counts of correctly and incorrectly predicted normal and impaired patients |
| Patient-bootstrap interval | Uncertainty from resampling evaluation patients with their saved predictions |
| Permutation test | Performance after shuffling labels and repeating the classifier procedure |

Always predicting normal reaches 59.2% ordinary accuracy here, but only 50% balanced accuracy.
That is why we do not use ordinary accuracy as the primary clinical measure.

The final permutation analysis shuffles labels within site and repeats the classifier's tuning for each shuffle.
This preserves site-specific class counts. It tests against a null that retains site associations.
The frozen label-free encoders do not require retraining during these shuffles.

We also adjust p-values for the 16 final procedure/band comparisons using Holm correction.
That correction does not cover the complete earlier adaptive exploration.
The final Aim 2 report states the inference scope explicitly.

## 8. What we can conclude

HGCN learned a useful representation for predicting graph connections. Tuning improved its follow-up ROC-AUC.
The stronger group-template result shows that much of this task reflects shared brain-network structure.

The classification experiments did not establish a stable HGCN cognitive predictor on this small reused population.
The E11 result shows why one encouraging point score needs a stability check.
These findings do not prove that brain connectivity contains no cognitive information.

We kept the original fold-specific baseline encoders for Aim 2.
The global Aim 1 selection combined validation information across folds, so its winners cannot automatically provide independent Aim 2 features.

The two final reports contain the exact test tables, controls, uncertainty, and methodological limits.
The team can compare methods on the agreed protocol without presenting exploratory maxima as confirmed clinical performance.

## 9. Later follow-ups: E12-E14

E12 tunes the patient classifiers while keeping the HGCN encoders frozen.
E13 predicts the six-month MoCA score using information available at one month.
It tests whether graph embeddings add information beyond the one-month MoCA score.
E14 tests functional-network means and selected regions after embedding.

Each sweep chooses parameters inside the outer training partition. No new permutation p-values accompany these expanded searches.
See the [follow-up findings](A2_E12_14_results_summary.md) for the completed results and clinical references.