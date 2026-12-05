---
title: "Final Model Report, Concise: FHNN Embeddings Predict the 6-Month MoCA Class (M4, 52 Subnetwork ROIs)"
type: results
sources: [fhnn-vci-code, baker-2024-hyperbolic-meg-scd]
tags: [final-project, results, final, aim1, aim2, moca, alpha, subnetworks, reproduction]
updated: 2026-12-05
---

# Final model report (concise): FHNN hyperbolic embeddings predict the 6-month MoCA class

This page is a short copy of [[final-model-report]]. It keeps only the final pipeline and the final model. It leaves out the hyperparameter search, the comparison methods and the other models.

> [!important] Machine learning model and features
> - **Model: ==M4, ridge regression==** (scikit-learn `StandardScaler` → `Ridge`, that is, linear regression with an L2 penalty). It predicts the 6-month MoCA score. A subject is *impaired* if the predicted score is below 25.5.
> - **Features: ==104 FHNN tangent-space features==** = 2 tangent coordinates × **52 brain regions** in the Baker 2024 functional subnetworks.
>   - The frozen Aim 1 encoder **==FHNN `cfg36`==** (HyboNet, Lorentz model) embeds the subject's 1-month alpha-band MEG graph on a hyperboloid.
>   - The log map at the origin of the hyperboloid gives the 2 tangent coordinates of each region. Their length is the region's hyperbolic distance from the origin. Their direction is the region's direction in the embedding.
> - **Not used:** the 1-month MoCA, age, site, any other clinical variable, and the other 38 regions.

**Final model.** Model **M4** on the **52 subnetwork ROIs**, alpha band:
frozen Aim 1 FHNN encoder (`cfg36`) → tangent-space coordinates of the 52 regions that are in at least one Baker 2024 functional subnetwork (104 features) → standardisation → ridge regression of the 6-month MoCA score → *impaired* when the predicted score is below 25.5.

**Task.** From one resting-state MEG recording at the 1-month visit, predict whether the MoCA at 6 months is impaired (MoCA ≤ 25). Brain data only: the model does not use the 1-month MoCA or any other clinical variable.

**Main result (52 subjects, 16 impaired; pooled out-of-fold test predictions, 5 subject-level folds).**

| Metric | Estimate [95% CI] | Chance |
|---|---|---|
| Balanced accuracy | **0.729 [0.590, 0.861]** | 0.500 |
| ROC-AUC | **0.759 [0.602, 0.892]** | 0.500 |
| F1, impaired class | **0.625 [0.414, 0.800]** | 0.308 |
| Permutation p (BA) / Holm p | 0.004 / 0.016 | |

![Final model bar chart](final-model-bars-concise.png)

*Figure 1. A: test metrics of the final model. Whiskers: 95% CI from 2000 class-stratified subject bootstraps. Dashed line: the expected value by chance with the same number of impaired calls. B: link-prediction test metrics of the Aim 1 encoder that makes the features. Source figure: `figures/aim2_final_model_bars_concise.png` and `.pdf`, made by `scripts/aim2_final_model.py` (which also writes this copy).*

All numbers are aggregate. Read § 11 (limitations) before you cite these numbers. The model was chosen as "final" after all results were known (§ 11.1). All 10 true positives are from one site (§ 9.5).

---

## The MoCA classifier: model and features

The classifier has two parts. A frozen Aim 1 encoder turns the brain graph into features. A ridge regression model turns the features into a predicted 6-month MoCA score. A fixed cut turns the score into a class. Full details are in § 8.

### Model
- **Type:** **==ridge regression==**, that is, linear regression with an L2 penalty on the weights (scikit-learn `Ridge`, with an intercept). Its name in the study is **==M4==**.
- **Pipeline:** `StandardScaler` → `Ridge`. The scaler z-scores each feature with the mean and SD of the training subjects.
- **Target:** the 6-month MoCA **score**, not the class. The target is standardised with the training mean and SD for the fit. The prediction is converted back to MoCA points.
- **Class rule:** *impaired* if the predicted score is below 25.5, that is, if it rounds to 25 or less. This cut comes from the MoCA definition (impaired = MoCA ≤ 25). It is not tuned.
- **Score for the ROC-AUC:** minus the predicted score, so a lower predicted MoCA means a higher risk of impairment.
- **Hyperparameter:** the ridge penalty $\alpha \in \{0.1, 1, 10, 100\}$. An inner 3-fold CV on the training subjects of each outer fold chooses it, with the mean absolute error as the criterion. Then the model is refitted on all training subjects of that fold.
- **Number of models:** one per outer fold (5 in total). Each model predicts only the test subjects of its own fold.
- **Size:** 104 weights and 1 intercept.
- **Why regression and then a cut:** the study decided before any Aim 2 result to predict the 6-month score and compare the rounded prediction with the true 6-month class.

### Features
Each subject gives **==104 FHNN tangent-space features==**: 2 tangent coordinates for each of 52 brain regions. All of them come from one brain recording.

1. **Input graph:** the subject's 1-month (visit 1) resting-state MEG recording, alpha band (8–12 Hz). The graph has 90 AAL regions and the 200 strongest phase-locking edges (§ 5). All 200 edges are input.
2. **Encoder:** the frozen FHNN `cfg36` encoder of the same outer fold (encoder *k* for the fold-*k* test subjects). Aim 1 trained it without labels and it never saw the graphs of the fold-*k* test subjects. It puts each of the 90 regions on a 2-D hyperboloid (3 coordinates per region).
3. **==Tangent coordinates==:** the log map at the origin of the hyperboloid gives 2 numbers per region. The length of this 2-D vector is the hyperbolic distance of the region from the origin (its radius). The direction of the vector is the direction of the region in the embedding.
4. **Region selection:** keep only the **52 regions** that are in at least one of the 8 functional subnetworks of Baker et al. 2024 (pDMN, aDMN, DAN, FPN, VN, VAN, SN, SMN; list in § 8.2). 52 regions × 2 coordinates = 104 features.
5. **Scaling:** z-score each feature inside the training part of the fold.

All subjects of one fold get their features from the same encoder, so they share one coordinate frame. Features from different encoders are never mixed in one model.

The model does **not** use the 1-month MoCA, age, site or any other clinical variable. It does not use the other 38 regions.

---

## Contents
1. [[#1. Pipeline in one page|Pipeline in one page]]
2. [[#2. Software and environment|Software and environment]]
3. [[#3. Raw data|Raw data]]
4. [[#4. Labels|Labels]]
5. [[#5. Graph construction|Graph construction]]
6. [[#6. Subject-level folds|Subject-level folds]]
7. [[#7. Aim 1 the FHNN encoder (link prediction)|Aim 1: the FHNN encoder (link prediction)]]
8. [[#8. Aim 2 embeddings, features and the M4 model|Aim 2: embeddings, features and the M4 model]]
9. [[#9. Testing framework for Aim 1 and Aim 2|Testing framework for Aim 1 and Aim 2]]
10. [[#10. Results|Results]]
11. [[#11. Limitations|Limitations]]
12. [[#12. Reproduction checklist|Reproduction checklist]]
13. [[#13. Files|Files]]

---

## 1. Pipeline in one page

```
PLV .mat files (257 recordings, 185 subjects, 4 cohort-site groups)
  │  step0_build_dataset.py: alpha band (8–12 Hz), 90 AAL ROIs, keep the 200 strongest edges per recording
  ▼
binary graphs  adj_top5_alpha.npy  (257 × 90 × 90)   +  subject-level 5-fold split (splits.csv)
  │
  ├── AIM 1 (label-free): train an FHNN (HyboNet, Lorentz model, 3-D) per fold for link prediction.
  │     Settings: cfg36.
  │     Output: 5 frozen encoders  logs/fhnn/fold{k}/best_model.pth
  │     Test: ROC-AUC 0.961 on held-out edges of 257 test graphs.
  │
  └── AIM 2 (labels used only here):
        aim2_embed.py: encoder k embeds the full visit-1 graph of every Aim 2 subject → 90 points on the hyperboloid
        aim2_classify.py --task moca6m --features subnet_regions:
            for outer fold k (test = fold-k subjects, features from encoder k):
              tangent coordinates of the 52 subnetwork ROIs (104 values)
              → StandardScaler → Ridge(alpha by inner 3-fold CV, MAE) on the standardised 6-month MoCA
              → predicted score; impaired if < 25.5
        pooled out-of-fold predictions of 52 subjects → metrics, bootstrap CIs, permutation test
```

Key protections against leakage:
- All splits are by **subject**. All recordings of one subject are in one fold.
- The Aim 1 encoders never see a label. Encoder *k* never saw the graphs of the fold-*k* test subjects (asserted in `aim2_embed.py`).
- Aim 2 uses the **same fold assignment** as Aim 1. The fold-*k* Aim 2 test subjects are embedded by encoder *k*.
- Every scaler, grid search and target standardisation is fitted on the training part of the outer fold only.

## 2. Software and environment

| Item | Value |
|---|---|
| Repository root | `VCI_FHNN/` (all paths below are relative to it) |
| Conda environment | `vci-fhnn` (`environment.yml`) |
| Python / NumPy / pandas / SciPy | 3.10.22 / 1.26.4 / 2.3.0 / 1.10.1 |
| scikit-learn / PyTorch | 1.7.0 / 2.5.1+cpu |
| FHNN code | `fhnn_vci_public/` (original HyboNet code, used **unmodified**; the corrected training loop is in `scripts/aim1_train_fold.py`) |
| Frozen settings | `config/study_config.yaml` |
| Hardware | CPU only (`--cuda -1`). One Aim 1 fold trains in about 5–8 minutes. |

Run every command from `VCI_FHNN/` with `conda run -n vci-fhnn python <script> ...`. The scripts resolve paths from their own location.

## 3. Raw data

- **Folder:** `data/PLV mats/{VCI,MCI}/<site>/[ses-0N/]*.mat`. VCI files sit in `ses-01` … `ses-04` folders (visit months 1, 6, 12, 24). MCI subjects have one recording.
- **File name:** starts with `vci`, `vc` or `mci`, then the subject number, then `_` (regex `^(vci|vc|mci)(\d+)_`). Subject key = `<cohort>_<site>_<number>`.
- **MAT content:** a struct array `band` of shape (5, 1). The pipeline uses only the alpha band (index 2, 8–12 Hz): `plv_rms` (90 × 90 phase-locking value matrix) and `label` (90 AAL names).
- **Counts (alpha):** all recordings train the Aim 1 encoders. Only VCI subjects are in Aim 2.

| Cohort | Site | Subjects | Recordings |
|---|---|---|---|
| VCI | JHU | 45 | 93 |
| VCI | UTH | 34 | 58 |
| MCI | UTH | 60 | 60 |
| MCI | UTSW | 46 | 46 |
| **Total** | | **185** | **257** |

- **ROIs:** the 90 AAL1 regions, left and right alternating (`data/interim/roi_labels.txt`, written by step 0).

## 4. Labels

- **Source:** the VCI REDCap export `data/PLV mats/VCI/JHU VCI REDCap deID.csv` (clinical data, local only).
- `scripts/make_labels.py` reads only 3 columns: `VC number`, `redcap_event_name`, `moca`. It pivots to one row per subject and joins on the subject number of the MEG file. Output: `data/labels/labels.csv` (git-ignored). Never copy it into a report.
- **Aim 2 set:** VCI subjects with a 1-month recording and a 1-month MoCA = 71 subjects (`splits.csv: in_aim2 = 1`). All 71 are embedded.
- **6-month task set:** the 52 of these 71 subjects that also have a 6-month MoCA. The final model uses these 52.
- **Class:** impaired = MoCA ≤ 25 (that is, `moca < 26`), normal = MoCA ≥ 26. 6-month set: 16 impaired, 36 normal (prevalence 0.308).

## 5. Graph construction

`scripts/step0_build_dataset.py` (run twice: once before `make_labels.py` to write `manifest.csv`, once after with `--write-target` so that the folds are stratified by the MoCA class).

For each recording:
1. Load `band(alpha).plv_rms` (90 × 90, float64).
2. Set the diagonal to 0. Check that every off-diagonal value is finite. Symmetrise: `x = (x + x.T) / 2`.
3. Take the 4005 upper-triangle weights. Keep the **200 strongest** (`np.argsort(-w, kind="stable")[:200]`, top 5% of the edges, per recording, not a global threshold).
4. Binary symmetric adjacency, uint8, exactly 200 edges.

Outputs used by the pipeline: `data/interim/adj_top5_alpha.npy` (257 × 90 × 90), `manifest.csv` (one row per recording; `row` = array index), `splits.csv`, `roi_labels.txt`. Step 0 stops if it does not find 257 recordings and 185 subjects.

## 6. Subject-level folds

Made once in step 0 and shared by Aim 1 and Aim 2 (`make_splits`):
- **Stratum** = `cohort_site_mocaclass`, where `mocaclass` is the 1-month class for Aim 2 subjects and `unlabelled` for every other subject.
- **Outer folds:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=0)` on the 185 subjects by stratum → 37 subjects per fold.
- **Early-stopping subjects (Aim 1 only):** inside the training subjects of fold *k*, `train_test_split(test_size=0.10, random_state=0 + k, stratify=stratum)` picks the validation subjects (fallback stratum: `cohort_site`).
- 6-month task, subjects per fold (impaired): fold 1: 8 (2), fold 2: 13 (4), fold 3: 11 (2), fold 4: 11 (5), fold 5: 9 (3).

## 7. Aim 1: the FHNN encoder (link prediction)

Aim 1 trains the model that makes the Aim 2 features. It never uses a MoCA score.

### 7.1 Task and edge split
For each graph, `split_edges` (in `src/fhnn_data.py`) shuffles the 200 edges and the 3805 non-edges with `numpy.random.default_rng([1234, row])`. Then:
- validation edges = the first 5% (10 edges), test edges = the next 10% (20 edges), training edges = the other 170 edges;
- validation and test non-edges: the same numbers (10 and 20), fixed;
- training negatives are drawn from the remaining non-edges only.

The encoder input contains only the 170 training edges. The held-out edges are hidden.

### 7.2 Graphs per fold
For outer fold *k*: test graphs = all recordings of the fold-*k* subjects; validation graphs = the recordings of the early-stopping subjects; training graphs = all other recordings (both cohorts, all visits).

| Fold | Train graphs | Validation graphs | Test graphs |
|---|---|---|---|
| 1 | 187 | 19 | 51 |
| 2 | 188 | 19 | 50 |
| 3 | 178 | 21 | 58 |
| 4 | 187 | 18 | 52 |
| 5 | 188 | 23 | 46 |

### 7.3 Model (HyboNet, Lorentz model, curvature −1)
- **Input:** node features = the 90 × 90 identity matrix (row-normalised, so it stays the identity). `LPModel.encode` adds a zero time coordinate (91 columns) and applies `expmap0`, so the input points lie on the hyperboloid.
- **Adjacency:** `A_hat = rownorm(A + I)` (row normalisation, `utils.data_utils.process`).
- **Layers:** 2 `LorentzGraphConvolution` layers, dims 91 → 128 → 3 (output = a point on the 2-D hyperboloid in $\mathbb{R}^3$, $\langle x, x \rangle_L = -1$).
  - `LorentzLinear`: optional activation (none on layer 1, ReLU on layer 2), dropout, linear map W x + b; then time = sigmoid(first output) · exp(s) + 1.1 (s learned, initial exp(s) = 10); the space part is rescaled so that the point is on the hyperboloid.
  - `LorentzAgg` (no attention): $s = \hat{A} h$; output $= s / \sqrt{\lvert \langle s, s \rangle_L \rvert}$.
- **Decoder (Fermi–Dirac):** $p(\text{edge } i\text{–}j) = 1 / \left(\exp\left((d^2 - r) / t\right) + 1\right)$, with $d^2 = -2 - 2 \langle h_i, h_j \rangle_L$. `cfg36` learns r and t (t = softplus(t_raw)).
- **Parameters:** 12169.
- `scripts/aim1_train_fold.py` patches the hidden width (original code hard-codes 24) and adds the learned r, t. It does not edit `fhnn_vci_public/`.

### 7.4 Training loop
- Optimiser: `RiemannianAdam(lr, stabilize=10)`. Weight decay on weights only (not on biases, scales, the decoder or manifold parameters).
- Batches of 64 graphs, graph order from `default_rng([seed, epoch])`. For each graph: encode, decode the 170 training edges and `170 × neg_ratio` sampled non-edges.
- Loss (margin): mean of relu(margin − p_pos + p_neg) over each positive paired with its `neg_ratio` negatives.
- Gradient clipping per parameter tensor (`clip_grad_norm_` with max norm `grad_clip`) in every batch. No learning-rate decay.
- **Early stopping:** after each epoch, score the held-out validation edges of the validation graphs. Criterion = mean over graphs of (ROC-AUC + AP) / 2. Keep the best-epoch weights. Stop when there is no gain for 50 epochs and epoch > 100. Maximum 500 epochs.
- Check: every embedding must satisfy $\lvert \langle x, x \rangle_L + 1 \rvert \le 10^{-3}$ (observed $\le 3.1 \times 10^{-5}$).
- Seed 0 (`torch.manual_seed(0)`, `np.random.seed(0)`).

### 7.5 Encoder settings (`cfg36`)
A search on the validation edges chose these settings. It never scored test edges. The settings are frozen in the `fhnn_tuned:` block of `config/study_config.yaml`.

| Setting | `cfg36` |
|---|---|
| lr | 0.005 |
| dropout | 0.1 |
| weight decay | 1e-3 |
| loss | margin |
| margin | 0.25 |
| r, t (start values) | 1.0, 0.5 |
| learn r, t | 1 |
| grad clip | 1.0 |
| LR decay | none |
| negatives per training edge | 5 |
| hidden width | 128 |
| activation | relu |
| fixed | HyboNet, Lorentz, c = −1, dim 3, 2 layers, bias 1 |

### 7.6 Final encoders (Stage A)
`scripts/aim1_stageA_run.py --band Alpha` trains `cfg36` on each fold. Output: `logs/fhnn/fold{k}/best_model.pth`, `result.json`.

| Fold | Best epoch | Epochs run | Test ROC-AUC | Test AP | Learned r / t |
|---|---|---|---|---|---|
| 1 | 115 | 165 | 0.963 | 0.964 | 1.23 / 0.68 |
| 2 | 26 | 101 | 0.964 | 0.962 | 1.21 / 0.61 |
| 3 | 113 | 163 | 0.957 | 0.957 | 1.27 / 0.70 |
| 4 | 43 | 101 | 0.959 | 0.956 | 1.17 / 0.62 |
| 5 | 69 | 119 | 0.963 | 0.956 | 1.18 / 0.65 |

### 7.7 Aim 1 test metrics (all 257 test graphs, 185 subjects)
These are the results of the Aim 1 testing framework (§ 9.1), from `scripts/aim1_eval.py` and `scripts/aim1_threshold_metrics.py`. CI = 2000 bootstraps over graphs.

| Metric | `cfg36` [95% CI] |
|---|---|
| ROC-AUC (mean per graph) | **0.961 [0.957, 0.965]** |
| AP (mean per graph) | **0.959 [0.954, 0.964]** |
| Sensitivity at edge probability 0.5 | 0.744 [0.729, 0.757] |
| Specificity | 0.966 [0.961, 0.971] |
| Precision | 0.958 [0.952, 0.964] |
| F1 | 0.832 [0.822, 0.842] |
| Accuracy | 0.855 [0.847, 0.862] |

## 8. Aim 2: embeddings, features and the M4 model

### 8.1 Embeddings (`scripts/aim2_embed.py`)
- Subjects: the 71 Aim 2 subjects, sorted by site, then subject key. Each subject's **visit-1 recording**.
- Encoder input: **all 200 edges** of the graph (no edge is hidden, unlike Aim 1), identity features, `rownorm(A + I)`.
- For each encoder *k* = 1…5 (`logs/fhnn/fold{k}/best_model.pth`, rebuilt by `aim1_eval.load_model` from `result.json`), in eval mode, no gradient:
  - Z = encoder output, shape (71, 90, 3), points on the hyperboloid.
  - tangent = `logmap0(Z)[..., 1:]`, flattened region-major: for region i, the two values $\operatorname{arccosh}(z_0) \cdot z_s / \lVert z_s \rVert$. Shape (71, 180).
- Checks: constraint error ≤ 1e-3; finite values; fold-*k* test subjects were neither training nor validation subjects of encoder *k*.
- Output: `data/interim/aim2_embeddings_alpha.npz` (local only; first axis = encoder fold) and `results/aim2/aim2_embed_summary.json` (aggregate checks).

### 8.2 The 52 subnetwork ROIs (`src/subnetworks.py`)
Eight functional subnetworks from Baker et al. 2024 (supplementary list), both hemispheres of each named region, overlap allowed:

| Subnetwork | AAL regions (left and right) |
|---|---|
| pDMN | Cingulate gyrus, Posterior part · Hippocampus · Parahippocampus · Angular gyrus · Precuneus |
| aDMN | Superior Frontal gyrus, Medial · Superior Frontal gyrus, Medial Orbital · Cingulate gyrus, Anterior part |
| DAN | Precentral gyrus · Inferior Parietal gyrus · Superior Parietal gyrus |
| FPN | Inferior Frontal gyrus, Triangular · Superior Occipital lobe · Inferior Parietal gyrus · Supramarginal gyrus · Angular gyrus |
| VN | Calcarine fissure and surrounding cortex · Cuneus · Lingual gyrus · Middle Occipital lobe · Inferior Occipital lobe |
| VAN | Precentral gyrus · Inferior Frontal gyrus, Opercular · Inferior Frontal gyrus, Triangular · Insula · Supramarginal gyrus · Angular gyrus · Middle temporal gyrus |
| SN | Inferior Frontal gyrus, Orbital · Olfactory cortex · Cingulate gyrus, Anterior part · Hippocampus · Parahippocampus · Amygdala |
| SMN | Supplementary Motor area |

Each name must match exactly one `Left <name>` and one `Right <name>` line of `roi_labels.txt`. The union is **52 distinct ROIs** (38 ROIs are in no subnetwork). 0-based AAL indices, in feature order:

`0, 1, 10, 11, 12, 13, 14, 15, 18, 19, 20, 21, 22, 23, 24, 25, 28, 29, 30, 31, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 84, 85`

The names and subnetworks of each index are in `results/aim2/final_model/subnet_rois.csv`.

The subnetwork selection is applied to the encoder output. The encoders saw all 90 regions.

### 8.3 Features of M4
For encoder *k*: `X_k = tangent_k.reshape(n, 90, 2)[:, idx52].reshape(n, 104)`. Order: ROI 0 (2 values), ROI 1 (2 values), … The 6-month task keeps the 52 subjects with a 6-month MoCA (the rows of the 71 in the same order).

### 8.4 Model M4 (`scripts/aim2_classify.py`, `fit_predict`, model "M4", task `moca6m`)
For each outer fold *k* (test = the fold-*k* subjects of the 52; train = the other subjects; features = X_k):
1. Target: y = the 6-month MoCA score (float). Standardise with the training mean $\mu$ and SD $\sigma$ (`numpy.std`, ddof 0): $y_\text{std} = (y - \mu) / \sigma$.
2. `GridSearchCV(Pipeline([("s", StandardScaler()), ("m", Ridge())]), {"m__alpha": [0.1, 1, 10, 100]}, cv=KFold(3, shuffle=True, random_state=0), scoring="neg_mean_absolute_error")`, fitted on the training rows. Refit on all training rows with the best alpha (scikit-learn default `refit=True`). Ridge defaults: `fit_intercept=True`, solver "auto".
3. Prediction for the test rows: ŷ = σ · model.predict(X_test) + μ.
4. Class: impaired if ŷ < 25.5 (a prediction that rounds to ≤ 25). Continuous score for the AUC: −ŷ (higher = more likely impaired).

The chosen alpha of each fold is not saved. The code recomputes it deterministically.

Command:
```
conda run -n vci-fhnn python scripts/aim2_classify.py --task moca6m --features subnet_regions --jobs 20
```
It writes `results/aim2/subnet_regions/`. The same run also fits 3 other pre-specified models. The Holm correction of M4 (§ 9.4) needs their permutation p-values.

## 9. Testing framework for Aim 1 and Aim 2

The two aims use different tests:
- **Aim 1** tests link prediction on held-out edges. It uses no label.
- **Aim 2** tests the prediction of the 6-month MoCA class with nested cross-validation by subject.

Both aims use the same 5 subject-level folds (§ 6). A subject is a test subject in the same fold for both aims.

### 9.1 Aim 1: link prediction on held-out edges

**Three levels of held-out data.** Each graph has its own edge split (§ 7.1).

| Level | Data | Used for |
|---|---|---|
| Training edges | 170 of the 200 edges of each training graph, plus sampled non-edges | fitting the encoder weights |
| Validation edges | 10 held-out edges and 10 fixed non-edges of each validation graph (the early-stopping subjects) | early stopping (§ 7.4) and the choice of the settings (§ 7.5) |
| Test edges | 20 held-out edges and 20 fixed non-edges of each test graph (all recordings of the fold-*k* subjects) | the test metrics, scored one time |

**Rules that keep the test clean.**
- The test graphs of encoder *k* come from subjects that were neither training nor validation subjects of encoder *k*.
- In a test graph, the encoder gets only the 170 training edges as input. The 20 test edges are hidden.
- The edge split of a graph depends only on its manifest row (`default_rng([1234, row])`). So training and evaluation use the same pairs.
- The choice of the settings and early stopping never score test edges. `scripts/aim1_eval.py` scores the test edges one time, after the settings and the best epochs are frozen. It changes no choice.

**Procedure (`scripts/aim1_eval.py`).**
1. For each fold *k*, rebuild encoder *k* from its `result.json` and load the best-epoch weights.
2. Encode each test graph from its training edges only. Score the test edges and the test non-edges with the Fermi–Dirac decoder.
3. Compute the ROC-AUC and the AP of each graph (20 edges against 20 non-edges). Then average over the graphs. Each recording is a test graph in exactly one fold, so the 5 folds give 257 test graphs.
4. **Bootstrap CIs:** 2000 resamples, seed 0. The primary interval resamples whole graphs. A check interval resamples subjects with all their visits, because the visits of one subject are correlated. The two intervals agree closely.
5. **Threshold metrics (`scripts/aim1_threshold_metrics.py`):** edge = positive class. The threshold is 0.5 on the edge probability. Sensitivity, specificity, precision, F1 and accuracy are computed per graph and averaged. The CI comes from the graph bootstrap.
6. **Reproduction check:** compute the mean test AUC and AP of each fold again from the saved model. They must equal `result.json` within 1e-4. All 20 values matched (largest difference 0).

**Limit.** Each graph counts once, so subjects with more recordings count more. The subject bootstrap checks this.

### 9.2 Aim 2: nested cross-validation by subject

**Outer loop (5 folds).**
- The folds come from `splits.csv` (§ 6). A subject and all of their visits are in one fold. The folds are stratified by cohort × site × 1-month MoCA class.
- For outer fold *k*, the model trains on the 6-month-task subjects outside fold *k* and predicts the fold-*k* subjects. The features come from encoder *k*, which never saw the fold-*k* subjects.
- Each subject is predicted one time. The metrics use the **pooled** 52 out-of-fold predictions, not the mean over folds. The SD of the BA over the folds is 0.153.

**Inner loop (3 folds).**
- `KFold(3, shuffle=True, random_state=0)` inside the training part of each outer fold. It is not stratified, because the target is a score. It chooses the ridge penalty $\alpha$.
- Every fitted step (scaler, target standardisation, grid search) sees only the training part of the outer fold.

**Seen and unseen subjects.** In fold *k*, the training subjects of the model were training or validation subjects of encoder *k*. The encoder saw their graphs, but never their labels. The fold-*k* test subjects were not seen. The inner CV does not copy this difference. The mean radius is almost the same for the two groups (1.967 against 1.968 in fold 1), so the effect seems small.

**Rules for a small, imbalanced sample.** With 16 impaired subjects in 52, a model that calls every subject normal gets an accuracy of 0.69. So the test follows these rules:
- The primary metric is the balanced accuracy, which is 0.5 for any constant predictor. Macro-F1 is used instead of support-weighted F1. The ROC-AUC does not depend on the prevalence.
- The report gives the confusion matrix and the chance level of each metric.
- The CIs come from a class-stratified subject bootstrap of the pooled predictions.
- The p-value comes from a permutation test that runs the whole nested CV again. So the p-value includes the effect of the class imbalance and of the CV variance (Ojala & Garriga 2010).

**Limits of the design.**
- **One split, no repeats.** Each encoder belongs to one fold, so another split would need new encoders. A repeated CV of the ridge model alone would use encoders that saw some of the test subjects.
- **Less balanced folds for the 6-month task.** The stratification used the 1-month class, not the 6-month class. Folds 1 and 3 have only 2 impaired subjects (§ 6).
- **Small inner CV.** Each outer fold has 39–44 training subjects, of which 11–14 are impaired. So each inner fold has about 4–5 impaired subjects, and the choice of $\alpha$ is noisy.

### 9.3 Aim 2 metric definitions
Impaired = positive class. TP, FP, TN, FN come from the pooled predictions.

| Metric | Definition |
|---|---|
| Sensitivity | TP / (TP + FN) |
| Specificity | TN / (TN + FP) |
| Balanced accuracy (BA) | (sensitivity + specificity) / 2 |
| PPV (precision) | TP / (TP + FP) |
| NPV | TN / (TN + FN) |
| Accuracy | (TP + TN) / n |
| F1, impaired | 2 TP / (2 TP + FP + FN) |
| Macro-F1 | mean of the F1 of the impaired class and the F1 of the normal class (2 TN / (2 TN + FN + FP)) |
| ROC-AUC | `roc_auc_score(class, −ŷ)` |
| MAE | mean $\lvert \hat{y} - y \rvert$ in MoCA points |
| R² | `r2_score(y, ŷ)` (0 = no better than the mean of the 52 true scores) |
| Spearman | rank correlation of ŷ and y |
| Per-site BA / AUC | the same metrics inside each site |

### 9.4 Aim 2 statistics
- **95% CI (all metrics):** 2000 class-stratified bootstrap resamples of subjects. Generator `numpy.random.default_rng(0)`. In each resample: draw 36 normal subjects with replacement from the 36 normal subjects, then 16 impaired subjects from the 16 impaired subjects (`np.r_[rng.choice(i0, 36), rng.choice(i1, 16)]`). Compute every metric on the resample. CI = 2.5th and 97.5th percentiles. The predictions are not refitted. It is one model's sampling uncertainty. It does not correct for model selection.
- **Permutation test (BA):** 1000 permutations (seeds 10000–10999). In each, shuffle the 6-month scores **within site**, then refit the **whole** pipeline (outer folds, inner CV, scaler, target standardisation) and compute the BA against the shuffled class. p = (1 + #(null BA ≥ observed BA)) / (1 + 1000). The encoders are label-free, so they are not refitted. The same permutations give a p for the MAE (null MAE ≤ observed MAE).
- **Holm correction** over the 4 pre-specified models of this task and feature set, which were fitted in the same run.
- **Chance level of each metric:** the expected value when the same number of impaired calls (here 16 of 52) goes to random subjects: BA 0.5; AUC 0.5; sensitivity q; specificity 1 − q; PPV π; NPV 1 − π; accuracy qπ + (1 − q)(1 − π); F1 2qπ / (q + π), with q = 16/52 (fraction called impaired) and π = 16/52 (prevalence). F1 has no fixed chance level: it depends on q.
- **Exact test of the true positives:** one-sided hypergeometric p of ≥ TP true positives among the 16 impaired calls (no correction for model selection).

### 9.5 Aim 2 per-site results
Sites have different impairment rates, so a model could score well by learning the site. The within-site permutation test keeps each site's class rate, so it controls a pure site effect. The per-site results are:

| Site | n | Impaired | TN | FP | FN | TP | Impaired calls | BA | AUC |
|---|---|---|---|---|---|---|---|---|---|
| JHU | 32 | 12 | 14 | 6 | 2 | 10 | 16 | 0.767 | 0.792 |
| UTH | 20 | 4 | 16 | 0 | 4 | 0 | 0 | 0.500 | 0.531 |

**All 16 impaired calls and all 10 true positives are at JHU.** At UTH the model calls no subject impaired, and its ranking is near chance (AUC 0.53, only 4 impaired subjects). The model discriminates inside JHU (AUC 0.79), so the result is not only a site effect, but there is no evidence that it transfers to UTH.

## 10. Results

Source: `results/aim2/final_model/final_model_metrics.csv` (made by `scripts/aim2_final_model.py`).

| Metric | Final model [95% CI] | Chance |
|---|---|---|
| Balanced accuracy | **0.729 [0.590, 0.861]** | 0.500 |
| ROC-AUC | **0.759 [0.602, 0.892]** | 0.500 |
| F1, impaired | **0.625 [0.414, 0.800]** | 0.308 |
| Macro-F1 | 0.729 [0.594, 0.853] | |
| Sensitivity | 0.625 [0.375, 0.875] (10 / 16) | 0.308 |
| Specificity | 0.833 [0.694, 0.944] (30 / 36) | 0.692 |
| PPV | 0.625 [0.444, 0.846] (10 / 16) | 0.308 |
| NPV | 0.833 [0.744, 0.933] (30 / 36) | 0.692 |
| Accuracy | 0.769 [0.654, 0.885] (40 / 52) | 0.574 |
| MAE (MoCA points) | 2.61 [1.93, 3.38] | |
| R² | 0.094 [−0.100, 0.266] | 0 |
| Spearman | 0.438 [0.176, 0.651] | 0 |

Confusion matrix (rows = true class): normal: 30 called normal, 6 called impaired. Impaired: 6 called normal, 10 called impaired.

Tests of the final model:

| Test | Value |
|---|---|
| Permutation p of BA (1000 within-site shuffles, full refit) | 0.004 |
| Holm p over the 4 pre-specified models | **0.016** |
| Null BA: mean / 95th percentile | 0.507 / 0.625 |
| Permutation p of MAE | 0.010 |
| Hypergeometric p of 10 true positives in 16 calls | 0.002 |

## 11. Limitations

1. **Post hoc choice of the final model.** M3 was the pre-registered primary model. M4 on the 52 ROIs was named "final" on 2026-12-05, after about 129 brain-only models for this task had been evaluated. The Holm p (0.016) corrects only over the 4 models of this task and feature set. Over the 24 pre-specified alpha tests, Bonferroni gives 0.004 × 24 = 0.096. Read the result as the strongest pre-specified signal in the study, which an independent sample must confirm.
2. **Site.** All true positives come from JHU (§ 9.5). The model has no demonstrated value at UTH.
3. **Small sample.** 16 impaired subjects. The CIs are wide (F1 from 0.41 to 0.80).
4. **Classification, not score prediction.** R² is 0.09 [−0.10, 0.27]. The model ranks subjects (Spearman 0.44) but does not predict the 6-month score accurately.
5. **Subnetwork map.** The SN list follows the Baker 2024 supplement (6 regions = 12 ROIs). The main text says 10 ROIs. This discrepancy is not resolved.
6. **Single seed.** The encoders use seed 0 only. The variation between seeds is not measured.
7. **Fixed cut.** The cut 25.5 is fixed by the MoCA definition, not tuned. The CIs do not include threshold uncertainty.

## 12. Reproduction checklist

Run from `VCI_FHNN/`, in this order. Prefix each command with `conda run -n vci-fhnn`.

| # | Command | Expected check |
|---|---|---|
| 1 | `python scripts/step0_build_dataset.py` | `manifest.csv` with 257 rows |
| 2 | `python scripts/make_labels.py` | `data/labels/labels.csv`; 71 subjects in the Aim 2 set |
| 3 | `python scripts/step0_build_dataset.py --write-target` | 37 subjects per fold; `aim2_target = binary_normal_vs_impaired` |
| 4 | Write the `cfg36` values of § 7.5 into the `fhnn_tuned:` block of `config/study_config.yaml` | the block equals § 7.5 |
| 5 | `python scripts/aim1_stageA_run.py --band Alpha --workers <N>` | 5 runs with status `ok`; best epochs 115, 26, 113, 43, 69 |
| 6 | `python scripts/aim1_eval.py` and `python scripts/aim1_threshold_metrics.py` | `cfg36` test ROC-AUC 0.9609 |
| 7 | `python scripts/aim2_embed.py` | constraint error ≤ 1e-3 |
| 8 | `python scripts/aim2_classify.py --task moca6m --features subnet_regions --jobs <N>` | M4: BA 0.729 [0.590, 0.861], AUC 0.759 [0.602, 0.892], MAE 2.61, Holm p 0.016 |
| 9 | `python -X utf8 scripts/aim2_final_model.py` | `final_model_metrics.csv`, `figures/aim2_final_model_bars_concise.png`; F1 0.625 [0.414, 0.800] |

With the same data, seeds and package versions, steps 5–9 are deterministic on CPU. The permutation p can change slightly with another scikit-learn version.

## 13. Files

| File | Content |
|---|---|
| `config/study_config.yaml` | all frozen settings (`fhnn_tuned:` = `cfg36`) |
| `scripts/step0_build_dataset.py`, `scripts/make_labels.py` | graphs, folds, labels |
| `src/fhnn_data.py` | loading, folds, edge split, encoder input |
| `scripts/aim1_train_fold.py`, `scripts/aim1_stageA_run.py`, `scripts/aim1_eval.py`, `scripts/aim1_threshold_metrics.py` | Aim 1 |
| `scripts/aim2_embed.py` | Aim 2 embeddings |
| `src/subnetworks.py` | Baker 2024 map and subnetwork features |
| `scripts/aim2_classify.py` | M4, CV, permutation test, Holm |
| `scripts/aim2_final_model.py` | final-model metrics with CIs, per-site table, ROI list, Figure 1 |
| `logs/fhnn/fold{1..5}/` | frozen encoders (`best_model.pth`, `result.json`) |
| `results/aim1/aim1_fhnn_summary.csv`, `aim1_threshold_metrics.csv` | Aim 1 test metrics |
| `results/aim2/subnet_regions/aim2_fhnn_summary_moca6m.csv` | Aim 2 summary (M4 row) |
| `results/aim2/final_model/` | `final_model_metrics.csv`, `final_model_by_site.csv`, `subnet_rois.csv` |
| `figures/aim2_final_model_bars_concise.png`, `.pdf` | Figure 1 |

Local only, never shared: `data/PLV mats/`, `data/labels/labels.csv`, `data/interim/aim2_embeddings_alpha.npz` and every `*_predictions_*.csv` (they contain subject keys or scores). This report contains aggregate numbers only.

## Related
[[final-model-report]] · [[results-overview]]

## Sources
[[fhnn-vci-code]] · [[baker-2024-hyperbolic-meg-scd]]
