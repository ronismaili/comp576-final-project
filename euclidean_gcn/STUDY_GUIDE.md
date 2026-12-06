# Study guide: brain-network embeddings for cognitive impairment after stroke

Purpose: build expert-level understanding of the whole project, with extra depth on the Euclidean GCN arm.
Each part ends with "check yourself" questions. Answers to the harder ones are in Part 9.
Suggested pace: one or two parts per day over about two weeks (plan in Part 10).

---

## Part 0. The project in one paragraph

We have brain recordings (MEG) from stroke patients (the VCI cohort) plus an extra group with mild cognitive impairment (MCI).
From each recording we build a **brain network**: 90 brain regions are the nodes, and the strongest synchronisation links between regions are the edges.
We then ask two questions.

- **Aim 1 (representation).** Can a neural network learn a compact coordinate for every brain region, such that regions that are connected end up close together? We test this by hiding some real edges and checking whether the model can predict them (link prediction).
- **Aim 2 (clinical).** Do those learned coordinates carry information about whether a patient is cognitively impaired, now or at 6 months?

The scientific twist is **geometry**. Teammates embed the networks in *hyperbolic* space, which is curved and suits tree-like or hierarchical structure.
My part embeds in ordinary *Euclidean* space with a GCN.
The Euclidean model is the control: if hyperbolic geometry really helps, it should beat a fair Euclidean model.

**Check yourself**
1. Why is a Euclidean model a necessary control for this project?
2. What is the difference between Aim 1 and Aim 2 in one sentence each?

---

## Part 1. The data and clinical background

**MEG (magnetoencephalography).** Sensors outside the head measure the tiny magnetic fields produced by neural activity. It has good time resolution (milliseconds), so we can look at oscillations (rhythms).

**Frequency bands.** Brain activity is split by oscillation speed. We use:
- **Alpha** (about 8-13 Hz), the primary band, prominent at rest.
- **Theta** (about 4-8 Hz), slower; abnormal theta is linked to cognitive decline.

**PLV (phase-locking value).** For two regions, it measures how consistently their oscillations keep a fixed phase difference. 0 = unrelated, 1 = perfectly locked.
So a PLV matrix is a 90 x 90 table of "how synchronised is region i with region j".

**AAL atlas.** A standard map that divides the brain into 90 regions. This is why every graph has 90 nodes.

**Cohorts.**
- VCI: stroke patients, studied for vascular cognitive impairment. 151 recordings from 79 subjects (some subjects have more than one visit).
- MCI: 106 recordings from 106 subjects. Used to augment training data.
- Total: 257 recordings, 185 subjects.

**MoCA (Montreal Cognitive Assessment).** A 30-point cognitive screening test. We treat a score below 26 (cut at 25.5) as impaired.
Aim 2 labels come from MoCA at 1 month and at 6 months after stroke.

**Check yourself**
1. What does one number in a PLV matrix mean?
2. Why do some subjects have multiple recordings, and why does that matter for how we split data? (Part 5)

---

## Part 2. From a recording to a graph

1. Compute the 90 x 90 PLV matrix for a band.
2. **Binarize**: keep only the strongest 200 edges per recording and set them to 1; everything else is 0.
   Because every graph has exactly 200 edges, graphs have the same density. That removes "overall connectivity strength" as a shortcut and focuses on the *pattern* of connections.
3. The result is an unweighted, undirected graph with 90 nodes and 200 edges.

Terms:
- **Node / edge / adjacency matrix**: regions / links / the 0-1 table of links.
- **Degree**: how many edges a node has.
- **Hub**: a node with high degree.
- **Density**: edges present divided by edges possible. Here 200 of 4005 possible (about 5%).

**Check yourself**
1. What do we lose by fixing 200 edges per graph? What do we gain?
2. How many possible undirected edges are there among 90 nodes?

---

## Part 3. Aim 1: link prediction with an embedding model

### 3.1 The task
For each graph, its 200 edges are split: **170 train, 10 validation, 20 test**.
The model only sees the 170 training edges. It must then score held-out true edges higher than fake edges (non-edges).
This is **link prediction**.

### 3.2 The model (GCN encoder)
- **Input features:** the identity matrix, so each region is a one-hot "ID". There is no signal data attached to nodes. The model learns purely from the graph's structure.
- **GCN (graph convolutional network) layer:** each node's new representation is a weighted average of its neighbours' representations, followed by a linear map and a nonlinearity. Stacking two layers lets information travel two hops.
- Our GCN: 90 -> hidden -> 3. The output is a **3-dimensional coordinate per region**.
- Hidden size 24 (2,259 parameters) matches the teammates' baseline size.
  Hidden size 128 (12,035 parameters) matches their tuned model.
  Matching size matters, otherwise a difference could just be "bigger model".

### 3.3 The decoder (Fermi-Dirac)
Given two regions' coordinates, the probability that they are connected is
`p = 1 / (exp((d^2 - r) / t) + 1)`
where `d` is the distance between them and `r`, `t` are learned. Close pairs get p near 1, far pairs near 0.
In the Euclidean model `d` is the ordinary straight-line distance. In the hyperbolic models it is the hyperbolic distance.
Only the geometry changes between the arms.

### 3.4 Training
- Loss: binary cross-entropy on training edges versus sampled non-edges.
- **Early stopping:** stop when validation score (0.5 x (AUC + AP)) stops improving. Budget up to 500 epochs, patience 50, minimum 100 epochs.
- One model is trained per fold (Part 5), per seed.

### 3.5 Metrics
- **ROC-AUC**: the probability that a random true held-out edge scores higher than a random non-edge. 0.5 = chance, 1.0 = perfect.
- **AP (average precision)**: how well true edges are ranked near the top. More sensitive when positives are rare.

**Check yourself**
1. Why are the node features an identity matrix, and what does that imply about what the model can learn?
2. What would an AUC of 0.97 mean in plain words?
3. Why do validation edges need to be separate from test edges?

---

## Part 4. The baselines (why a good AUC is not impressive by itself)

Always ask "compared to what?"

- **Group template**: predict an edge from how often that edge appears in the training subjects' graphs. AUC about 0.99. It is the strongest method, and it uses information across subjects that the per-graph models do not.
- **Common neighbours (CN)**: score a pair by how many neighbours they share. About 0.92.
- **Adamic-Adar (AA)**: like CN but shared low-degree neighbours count more. About 0.92.

Take-away: the learned models (about 0.96-0.97) beat simple local heuristics but lose to the group template.
So brain graphs are highly regular across people, and the template exploits that.
This is an honest finding to state, not hide.

**Check yourself**
1. Why can the group template win even though it is so simple?
2. What does it tell us that the GCN beats CN/AA but not the template?

---

## Part 5. Experimental design and statistics

### 5.1 Subject-level 5-fold cross-validation
Split the 185 subjects into 5 groups (folds). Train on 3 groups, validate on 1, test on 1, and rotate so every subject is tested once.
**Subject-level** means all recordings of one person stay in the same fold. Otherwise the model would see the same person's brain in train and test (leakage) and look better than it is.
Per fold in Aim 1: 133 train, 15 validation, 37 test subjects.

### 5.2 Seeds
A seed fixes the random initialisation. Different seeds give slightly different results.
We use 3 seeds and report the mean to separate real differences from luck of initialisation.

### 5.3 Paired differences and bootstrap
- **Paired difference** (A minus B): compare two methods on the *same* test graphs and average the per-graph differences. Graph difficulty cancels out.
- **Bootstrap**: resample the test graphs (or subjects) with replacement 2000 times, recompute the difference each time. The middle 95% is the confidence interval.
- Interval excludes 0: the difference is consistent. Includes 0: cannot claim a difference.
- This captures test-set sampling variation only, not seed variation (reported separately).

### 5.4 Multiple testing
Aim 2 runs several models per task and band. With many tests some come out "significant" by luck.
**Holm correction** adjusts p-values for this. A raw p of 0.008 may become 0.1 after correction.

### 5.5 Permutation test
Shuffle the labels many times (here 1000, within site) and see how often a random labelling does as well as the real one.
That frequency is the p-value. It is robust and makes few assumptions.

**Check yourself**
1. What would go wrong if we split by recording instead of by subject?
2. Why report paired differences instead of two separate means with error bars?
3. What is a p-value of 0.048 after Holm correction telling you?

---

## Part 6. Geometry: Euclidean versus hyperbolic

- **Euclidean space**: flat. Volume of a ball grows polynomially with radius.
- **Hyperbolic space**: constant negative curvature. Volume grows exponentially with radius, like the number of nodes in a tree growing with depth.
  So hierarchical or hub-and-spoke structure can be embedded with low distortion in few dimensions.
- **Why it might matter for brains**: brain networks have hubs and some hierarchy, so hyperbolic space may represent them better.
- **Models used by teammates**: HGCN (hyperbolic GCN on the Poincare ball or hyperboloid), FHNN (fully hyperbolic neural network), HyboNet.
- **Hyperbolic radius**: distance from the origin. It naturally encodes "how central or hub-like" a node is. That makes it a meaningful clinical feature in the hyperbolic arm.
  In Euclidean space "norm from origin" has no such built-in meaning, which is a known weakness of the Euclidean Aim 2 features.

**Unit-ball clipping.**
The upstream Euclidean code forces every embedding to lie inside a ball of radius 1. We removed it, because it squashes points onto the boundary and cost about 0.07 AUC (about 0.89 versus 0.97).
Only the main results use no clipping; the clipped runs are reported as a supplement.

**Check yourself**
1. Why would a tree fit better in hyperbolic than Euclidean space?
2. Why did removing clipping make the comparison fairer?

---

## Part 7. Aim 2: from embeddings to clinical prediction

**Setup.**
- Tasks: **current** (1-month MoCA class; 71 subjects, 29 impaired) and **moca6m** (predict impairment at 6 months; 52 subjects, 16 impaired).
- Notice the small sample sizes. That is the dominant fact about Aim 2.

**Feature sets (Euclidean analogues of the teammates' M1-M4).**
- **M1**: per-region norm (distance from origin), random forest.
- **M2**: same norms, RBF SVM or SVR.
- **M3**: summed per-region Euclidean distance (D), turned into a similarity with an exponential kernel, then SVM or SVR.
- **M4**: all 270 raw coordinates (90 regions x 3), logistic or ridge regression.

**Evaluation.** Nested cross-validation (inner 3-fold to tune), balanced accuracy (BA) as the metric, 1000 permutations for p-values, Holm correction across the 4 models per task and band.

**Balanced accuracy.** The average of sensitivity (impaired caught) and specificity (healthy correctly cleared). Chance is 0.5, which stops a model looking good by always predicting the majority class.

**Reference rows** (for calibration):
- 1-month MoCA alone predicts the 6-month class with BA about 0.81. This is the bar a brain-based model has to add value over.
- Raw graph metrics (strength, clustering, global measures) with HGB/RF.

**Our result.** All Euclidean models land at BA 0.43-0.62, none significant (smallest Holm p about 0.18).
The one significant hyperbolic result (alpha, 6 months, M4: BA 0.681, Holm p = 0.048) did not reproduce with Euclidean features (BA 0.490).
Be careful with the interpretation, see Part 8.

**Check yourself**
1. Why is a BA of 0.68 on 52 subjects weak evidence?
2. What does it mean that MoCA alone gets 0.81?

---

## Part 8. What we can and cannot claim

**Supported claims**
- On Aim 1, the untuned Euclidean GCN is at least as good as the hyperbolic models and slightly better (paired differences of about +0.01 AUC, intervals exclude 0).
  The tuned hyperbolic model closes most of the gap (+0.002 to +0.009).
- Adding the MCI cohort does not measurably change test AUC on VCI graphs (+0.001 to +0.002, indistinguishable from 0).
- Euclidean embeddings show no clinical signal under the protocol (Aim 2), and cannot reproduce the hyperbolic arm's single significant result.

**Not supported**
- "Hyperbolic geometry is better for brain networks." On Aim 1 the data say the opposite or nothing.
- "Hyperbolic embeddings predict impairment." One significant result out of many tests, small sample, unpaired comparison. Needs replication.
- "Euclidean cannot predict impairment." Low power: effects smaller than about 0.1 BA are not detectable.

**Known limitations (state them first, before anyone asks)**
- The GCN was not tuned.
- The hyperbolic references were retrained locally, so they are not bit-identical to the teammates' runs (differences up to about 0.007 AUC).
- Aim 2 sample sizes are tiny, and the hyperbolic-versus-Euclidean comparison is unpaired and based on one run each.
- Embedding dimension is 3 for both, but the hyperbolic tangent space has 2 free coordinates per region against 3 for the GCN.
- One cohort, one edge density, no repeated cross-validation.
- The group template beats every learned model.

---

## Part 9. Answers to the harder questions

**Part 0, Q1.** Without a Euclidean model of matched size and training, any hyperbolic advantage could be due to the architecture, the training procedure, or luck, rather than geometry.

**Part 3, Q1.** The identity input carries no information about a region other than which one it is. The model can only learn from edge structure, so each region's coordinate is a learned "position in the network".
Consequence: the model is effectively learning a layout of the 90 regions per graph, which is why group-level regularity (the template) is so predictive.

**Part 3, Q2.** If you pick one true held-out edge and one non-edge at random, the model scores the true edge higher 97% of the time.

**Part 3, Q3.** The validation edges are used to decide when to stop and what to select. If we also reported them as test results, the number would be optimistically biased.

**Part 4, Q1.** Brain graphs are very similar across people. The template averages many people's graphs, which gives a very precise edge frequency, while the per-graph models see only 170 edges from a single graph.

**Part 5, Q1.** The same person's brain would appear in train and test, so the model could memorise person-specific structure and report inflated accuracy.

**Part 5, Q2.** Both methods have large graph-to-graph variation, which would hide a small difference. Pairing removes that shared variation, so the interval on the difference is much tighter.

**Part 5, Q3.** After correcting for running four models, the chance of seeing a result this strong or stronger by luck alone is about 5%. It is borderline, and still a single result among many.

**Part 6, Q1.** In a tree the number of nodes at depth k grows exponentially. Hyperbolic space has exponentially growing room as you move away from the origin, so tree nodes spread out without crowding. Flat space grows polynomially, so you need many more dimensions to avoid distortion.

**Part 7, Q1.** With 52 subjects (16 impaired) the test set is small, so the random variation in BA is about plus or minus 0.10. A value of 0.68 is 0.18 above chance with that much uncertainty on it, and the permutation p-value is borderline after correction.

**Part 7, Q2.** The brain-network features have to beat or add to a simple clinical score taken one month after stroke. So far they do not: brain-network features alone are well below 0.81.

---

## Part 10. Two-week plan

| Days | Focus | Activity |
| :--- | :--- | :--- |
| 1-2 | Parts 0-2 | Read, answer check questions out loud, then I quiz you |
| 3-4 | Part 3 | Read the GCN code (`gcn_lib.py`, `train_fold.py`) with me explaining each piece |
| 5 | Part 4 | Look at figure 1 and explain why the template wins |
| 6-7 | Part 5 | Work a small example by hand: paired difference and bootstrap on 10 numbers |
| 8 | Part 6 | Read the hyperbolic wiki pages; compare distances in the two geometries |
| 9-10 | Part 7 | Walk through Aim 2 results tables and figure 5 |
| 11-12 | Part 8 | Rehearse the limitations; practise a 5 minute talk |
| 13-14 | Mock Q&A | I act as a sceptical examiner and ask harder questions |
