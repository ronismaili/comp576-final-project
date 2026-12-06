# Preliminary poster components: Abstract, Motivation, Introduction, Methods

Draft text for the poster, revised to follow the team's handwritten notes (`euclidean_gcn/DL Poster Summary.pdf`).
Each block can be pasted onto the poster as is. Numbers come from `euclidean_gcn/RESULTS.md`, the FHNN wiki (`VCI_FHNN/deep_learning_wiki`) and the HGCN wiki (`HGCN/wiki`).
Only the optional Abstract states results. The Motivation, Introduction and Methods do not.

**Suggested title:** *Does Hyperbolic Geometry Help? Euclidean vs. Hyperbolic Embeddings of MEG Brain Networks to Predict Cognitive Recovery After Minor Stroke*

---

## Before you paste: how the notes were used, and what to check

**Taken directly from the notes**
- Motivation: VCI = minor strokes; some patients recover and some do not; minor stroke is MRI-negative; MEG resting state is the tool.
- Introduction: MEG characterises resting-state activity; the target is the **6-month** MoCA; MoCA is a clinical cognitive measure; threshold **26** (>= 26 normal, < 26 impaired).
- Methods: graph construction (nodes = brain regions, edges = PLV, 90 x 90 matrix) with a PLV illustration; **three embedding spaces** (FHNN, HGCN, Euclidean GCN); the ML algorithm; Aim 1 and Aim 2 definitions.

**Confirmed by the team:** each method's figure has a description box (left) and a result box (right); Methods list all four readouts M1 to M4 with no "best algorithm" claim; the abstract reports both findings (Euclidean slightly better on Aim 1, hyperbolic FHNN the only significant Aim 2 result).

**How I read two unclear spots (correct me if wrong)**
- The handwritten threshold reads "26 up = Normal, 16(?) down = Impaired". I read the second number as 26, which matches the project's rule (impaired = MoCA below 26, i.e. cut at 25.5).
- "2 cohorts: recover / not recover" is written as the clinical motivation (patients who recover vs. do not). I did **not** present it as the dataset's cohorts. The dataset's cohorts are VCI and MCI, and MCI is used only as extra training graphs.

**Flags for the team**
1. **Band.** The notes do not mention it. The proposal said theta, but the runs use **alpha as primary** and theta as the alternative. The text below says both.
2. **Aim 2 target.** Following the notes, Aim 2 is the **6-month** MoCA (52 subjects). The 1-month task (71 subjects) is mentioned as secondary only.
3. **Conclusions page of the notes (not my sections, but the data matter).**
   - "Hyperbolic space helps predicting MoCA": supported only narrowly, and only for the 6-month alpha task. Same M4 readout: FHNN 0.681 (Holm p = 0.048), HGCN 0.622, Euclidean GCN 0.490. The FHNN result is one significant test among many, was already sensitive to the ridge grid, and was not paired with the others (different encoder tuning and width). It is still below the 1-month MoCA alone (0.806).
   - "Our classifier can predict significantly greater than chance": true only for the **FHNN** M4 alpha 6-month result. HGCN was not permutation-tested at 6 months. The Euclidean GCN is at chance (Holm p = 1.0). Name the model on the poster.
   - Aim 1 goes the other way: the Euclidean GCN scored slightly **higher** than the hyperbolic models. A headline of "hyperbolic helps" should say it applies to Aim 2 only.
4. **Figures.** Suggested existing images: `euclidean_gcn/figures/model_architecture.png` (GCN), `euclidean_gcn/figures/plain/plain0_how_it_works.png`, `plain2_flat_vs_curved.png`. The PLV illustration and the Aim 1 / Aim 2 result figures from the notes still need to be drawn.

---

## 0. Abstract (optional)

*(This is the only part of the file that states results. Keep it in sync with the Results section.)*

Some people recover cognitively after a minor stroke and others do not, yet their MRI scans can look normal. We asked whether resting-state MEG brain networks can predict who is impaired six months later, and whether hyperbolic geometry represents these networks better than flat space. We turned 257 MEG recordings (185 subjects) into 90-region phase-locking graphs and learned a 3-D embedding of each region with three graph encoders: two hyperbolic (FHNN, HGCN) and one Euclidean (GCN) of matching size. All used identical graphs, subject-level folds, loss and decoder.

**Aim 1 (link prediction).** On held-out edges from unseen subjects, the untuned Euclidean GCN reached a test ROC-AUC of 0.969 (alpha) and 0.970 (theta). The FHNN reached 0.957 to 0.965 and the HGCN 0.949 to 0.965. Against the FHNN, the GCN's lead of 0.004 to 0.013 had paired 95% intervals that excluded zero. A group-template baseline (0.992 / 0.991) beat every learned model.

**Aim 2 (MoCA prediction).** Impairment at 6 months was predicted from the first-visit graph (52 subjects, 16 impaired). With the same readout (alpha band), the FHNN reached a balanced accuracy of 0.68 and was the only model to pass a permutation test with Holm correction (p = 0.048). The HGCN reached 0.62 and the Euclidean GCN 0.49 (chance is 0.50). No embedding predicted the 1-month class above chance.

The hyperbolic advantage is small against the uncertainty (about +/-0.10 with 52 subjects), rests on one significant result, and stays below the 1-month MoCA score alone (0.81). Replication is needed.

---

## 1. Motivation

**Cognitive recovery after a minor stroke is hard to predict.**

- **VCI** (vascular cognitive impairment) follows **minor strokes**. After the same kind of stroke, some patients **recover** cognitively and some **do not**.
- Minor strokes are **MRI-negative**: the scan shows no lesion that explains who will do well and who will not.
- **MEG** measures brain activity directly. A 5-minute **resting-state** recording shows how brain regions work together, which MRI cannot.
- A marker from that recording could identify early who is at risk of impairment.
- Brain networks have **hubs and hierarchy**, which curved (**hyperbolic**) space may represent better than flat space. This has not been tested fairly on stroke MEG data.

**Why it matters:** if hyperbolic geometry really helps, it should beat a fair, size-matched flat model. If it does not, the simpler model is the better tool.

---

## 2. Introduction

### Background

- **MEG** records the brain's magnetic activity. We use it to characterise **resting-state** activity in patients.
- **Brain network.** Each recording becomes a graph. Nodes are 90 brain regions. An edge means two regions' rhythms are tightly synchronised (phase-locking value, PLV).
- **Embedding.** A model places every region at a point in a low-dimensional space so that linked regions sit close together. The points can then be used as features by a classifier.
- **Geometry.**
  - *Euclidean* space is flat. Room grows slowly with distance from the centre.
  - *Hyperbolic* space is curved. Room grows exponentially, like the branches of a tree, so hubs and hierarchies fit with little distortion.
- **Prior work.** Hyperbolic embeddings of MEG networks have been used for subjective cognitive decline (Baker 2024) and aging (Ramirez 2025). Recent work finds that Euclidean models of the **same size** often match hyperbolic ones (Katsman & Gilbert 2025).

### What we predict

- **MoCA** (Montreal Cognitive Assessment) is a 30-point clinical measure of cognition.
- We predict each patient's MoCA **at 6 months**, from the MEG recording at the first visit (about 1 month after stroke).
- **Threshold: MoCA >= 26 = normal; MoCA < 26 = impaired.**

### Gap

No learned graph embedding has been tested on MEG after stroke, and no study here compares the two geometries at matched model size.

### Our two aims

| | Aim 1: Link prediction | Aim 2: MoCA prediction at 6 months |
|---|---|---|
| Question | Which embedding space best represents these brain networks? | Do the embeddings predict who is cognitively impaired at 6 months? |
| Test | Train a graph model on the networks. Hide some real edges. Can it recover them in graphs from **unseen subjects**? Try different embedding spaces. | Use the frozen embeddings from Aim 1 as features for a classifier |

*The embeddings learned in Aim 1 are the input to Aim 2.*

### Central question

> **Does hyperbolic geometry give better brain-network embeddings than a size-matched Euclidean model, and do the embeddings predict cognitive impairment at 6 months?**

*Design principle: only the geometry (and the model's own tuning) changes between encoders. The graphs, folds, loss, decoder and statistics are shared.*

---

## 3. Methods

### 3.1 Data

| | |
|---|---|
| Recordings | **257** resting-state MEG recordings (eyes closed, 5 min), 185 subjects |
| Cohorts | **VCI** (minor stroke): 151 recordings, 79 subjects. **MCI**: 106 recordings, 106 subjects (extra training graphs only) |
| Sites | VCI: UTHealth Houston and Johns Hopkins. MCI: UTHealth Houston and UT Southwestern |
| Outcome | **MoCA** at 6 months. Normal >= 26, impaired < 26 |
| Aim 2 subjects | **52** VCI subjects with a first-visit graph and a 6-month MoCA (16 impaired). A secondary 1-month task uses 71 subjects (29 impaired) |

### 3.2 Graph construction

1. **Resting-state MEG** (5 minutes, eyes closed). The signal is source-imaged onto **90 brain regions** (AAL atlas, "n-ROI = 90").
2. **Nodes = brain regions.** **Edges = PLV** between each pair of regions.
3. **PLV (phase-locking value).** For two regions, how consistently their oscillations keep the same phase offset. 0 = unrelated, 1 = perfectly locked.
4. Result: a **90 x 90 adjacency matrix** of PLV scalars (example entries: 0.2 = weakly coupled pair, 0.9 = strongly coupled pair). One matrix for each frequency band: **alpha (8-12 Hz, primary)** and **theta (4-8 Hz)**.
5. **Keep the strongest 200 edges (top 5% of 4,005 pairs)** and set them to 1. Every graph has the same density, so the models see the *pattern* of links, not the overall strength.
6. Node input: a one-hot region ID (no signal features).

*Figure (from the notes): three regions' oscillations (BR I, II, III) with their phase markers, leading to a 90 x 90 matrix with example values 0.2 and 0.9. Could be combined with `plain0_how_it_works.png`.*

### 3.3 Three embedding spaces

| | **FHNN** | **HGCN** | **Euclidean GCN (eGCN)** |
|---|---|---|---|
| Space | Hyperbolic (hyperboloid) | Hyperbolic (hyperboloid, fixed curvature -1) | Flat 3-D space |
| Layers | 2 graph-convolution layers, 90 -> hidden -> 3 | 2 graph-convolution layers, 90 -> hidden (24 in the baseline) -> 3 | 2 graph-convolution layers, 90 -> hidden -> 3 |
| Free dimensions per region | 2 (3 stored coordinates) | 2 (3 stored coordinates) | 3 |
| Sizes (parameters) | 2,287 (baseline), 12,169 (tuned) | 2,283 (baseline), 6,085 (tuned) | **2,259 (hidden 24)** and **12,035 (hidden 128)**, matched to the FHNN sizes |
| Tuning | Tuned (150 settings screened, then the best 8 on all folds) | Tuned (150 settings screened per band, then 9 on all folds) | **Not tuned**: baseline settings only |

- **Shared decoder:** edge probability from a Fermi-Dirac function of squared distance, p = 1 / (exp((d^2 - r) / t) + 1). Close pairs get p near 1. Only the distance (hyperbolic or straight-line) changes.
- **Shared training:** margin loss on edges vs sampled non-edges, up to 500 epochs, early stopping on a validation score.
- The Euclidean GCN's flat-space "unit-ball clipping" step hurt link prediction (validation AUC about 0.90 with it, 0.97 without), so it is turned off.

*Figure (from the notes): one row per encoder (FHNN, HGCN, Euclidean GCN). The left box is the model description or diagram (the GCN can use `euclidean_gcn/figures/model_architecture.png`). The right box is that model's result.*

### 3.4 Aim 1: link prediction

- For every graph, split its 200 edges into **170 train / 10 validation / 20 test**. The encoder sees only the 170 training edges.
- Each held-out edge is paired with a non-edge. Metrics: **ROC-AUC** and average precision, averaged over graphs.
- **Subject-level 5-fold cross-validation:** all recordings of one person stay in one fold, so test graphs come from subjects the model has never seen.
- Reference scores: common neighbours, Adamic-Adar, and a **group template** (how often each edge appears across training subjects).

### 3.5 Aim 2: predicting MoCA at 6 months

- Freeze each fold's encoder. Embed each VCI subject's **first-visit** graph (the encoder never saw that subject).
- Four **readouts** (the features the classifier gets) with their **ML algorithms**, all tuned in **nested cross-validation**:

| Readout | Features | ML algorithm |
|---|---|---|
| M1 | Distance of each region from the origin (90 values) | Random forest |
| M2 | Distance of each region from the origin (90 values) | RBF-kernel SVM / SVR |
| M3 | Distance between two subjects, summed over regions | Kernel SVM / SVR |
| M4 | All region coordinates, flattened | Logistic / ridge regression |

- The 6-month MoCA score is predicted by regression. A predicted score **below 25.5** counts as **impaired**.
- Metrics: **balanced accuracy** (chance = 0.5). Sensitivity, specificity, F1 and AUC are reported as well.
- The four readouts and the tests were **fixed before the full run**.

### 3.6 Statistics

- **Paired differences** between methods on the same test graphs, with **bootstrap 95% confidence intervals** (2,000 resamples).
- **Permutation tests** (1,000 within-site label shuffles) for Aim 2, with **Holm correction** across models.
- Three random seeds for the Euclidean GCN; differences below about 0.003 AUC are not treated as real.

---

## 4. Short versions (if space is tight)

### Motivation

After a minor stroke some patients recover cognitively and others do not, and the MRI is negative. MEG measures resting-state brain activity directly. Brain networks have hubs and hierarchy, which hyperbolic space may represent better than flat space. We test whether it does, in a fair, size-matched comparison.

### Introduction

We turn resting-state MEG recordings into 90-region brain graphs and learn a 3-D position for each region. **Aim 1:** can the model recover hidden links in graphs from unseen subjects? **Aim 2:** do the positions predict MoCA at 6 months (>= 26 normal, < 26 impaired)? Hyperbolic (FHNN, HGCN) and Euclidean (GCN) encoders differ in geometry.

### Methods

257 MEG recordings (185 subjects) -> 90-region PLV graphs, alpha and theta, strongest 5% of edges. A 2-layer graph convolutional network embeds each region in 3-D: hyperbolic (FHNN, HGCN) or Euclidean (GCN, parameter-matched to the FHNN). Aim 1 hides 20 edges per graph and scores recovery (ROC-AUC) on unseen subjects. Aim 2 predicts 6-month MoCA impairment from the frozen first-visit embeddings. Subject-level 5-fold CV, paired bootstrap, permutation tests, Holm correction.

---

## 5. Likely questions at the poster

| Question | Short answer |
|---|---|
| Why a Euclidean model? | It is the control. Without a matched flat model, any hyperbolic gain could come from architecture or training, not geometry. |
| Why match parameter counts? | Otherwise a difference could just mean "bigger model". Note that the tuned HGCN (6,085) is not matched to the large GCN (12,035). |
| Why predict at 6 months, from the first visit? | The goal is early identification of who will not recover. The first-visit scan is the earliest recording. |
| Why split by subject? | Several subjects have more than one visit. Splitting by recording would put the same person in train and test. |
| Why top 5% of edges? | Every graph has 200 edges, so overall connectivity strength cannot be a shortcut. |
| Why are there no node features? | The recordings give no per-region features beyond the connections. The model learns only from graph structure. |
| Why balanced accuracy? | Most subjects are normal. Always guessing "normal" gives 0.5 on balanced accuracy but looks good on plain accuracy. |
| Why Holm correction? | Several models are tested for each task and band. Some would look significant by luck. |
| Does the hyperbolic result hold up? | It is one significant test (FHNN, alpha, Holm p = 0.048) on 52 subjects, with an interval of about +/-0.10. It needs replication. |
| Was the GCN tuned? | No. The hyperbolic models were. This favours the hyperbolic side. |
| Does the brain data beat MoCA alone? | No. The 1-month MoCA alone predicts the 6-month class with balanced accuracy 0.81. |

---

## 6. References for the poster

1. Baker, C., et al. (2024). Hyperbolic graph embedding of MEG brain networks to study brain alterations in individuals with subjective cognitive decline. *IEEE J. Biomed. Health Inform., 28*(12), 7357.
2. Ramirez, H., et al. (2025). Fully hyperbolic neural networks: A novel approach to studying aging trajectories. *IEEE J. Biomed. Health Inform., 29*(6), 4463.
3. Chen, W., et al. (2022). Fully hyperbolic neural networks. *ACL 2022* (HyboNet / FHNN).
4. Chami, I., Ying, R., Re, C., & Leskovec, J. (2019). Hyperbolic graph convolutional neural networks. *NeurIPS 32* (HGCN).
5. Kipf, T. N., & Welling, M. (2016). Variational graph auto-encoders. *NeurIPS Workshop on Bayesian Deep Learning*.
6. Katsman, I., & Gilbert, A. (2025). Shedding light on problems with hyperbolic graph learning. *TMLR*.

*The proposal wiki says it checked references 1, 2, 3, 4 and 6 against publisher or arXiv listings. Confirm reference 5 and all page numbers before the final report.*
