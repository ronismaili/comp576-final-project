# Euclidean GCN: results for Aim 1 (link prediction) and Aim 2 (MoCA classification)

> **New to this? Start with [`SUMMARY_PLAIN.md`](SUMMARY_PLAIN.md)**: the same results in plain English, with a glossary and figures that need no machine-learning background (`figures/plain/`).
> This page is the technical record for readers who know the terms (ROC-AUC, bootstrap, Holm correction, etc.).
>
> In one paragraph: we turned each patient's brain recording into a network of 90 regions, and trained an AI to place the regions on a map so that linked regions sit close together.
> The hyperbolic models use a curved map; the Euclidean model is the flat-map control. On guessing hidden links, flat was slightly *better* (about 1 point out of 100). On predicting cognitive impairment,
> neither map beat chance after correcting for the number of methods tried. The group-average of all patients' networks beats every AI on link guessing.

A Euclidean graph convolutional network (GCN) replaces the hyperbolic encoder (FHNN) and
is run through the same data, folds, metrics and statistics. All numbers are group-level; no subject-level data are in this file.

## Summary

- **Aim 1.** On held-out edges the Euclidean GCN reaches a test ROC-AUC of 0.969 (alpha) and 0.970 (theta), 3-seed mean.
  That is 0.01-0.013 above the size-matched hyperbolic baseline and 0.004-0.010 above the tuned hyperbolic model, with
  paired 95% intervals that exclude zero (the theta comparison with the large GCN only just: p = 0.047). It is about 0.02-0.03 below a group-template prior
  (0.992 / 0.991), which beats every learned model.
- **Aim 2.** No Euclidean model predicts the 1-month or the 6-month MoCA class better than chance after correction
  (smallest Holm p = 0.18 in the 1-month task, 0.33 in the 6-month task). The one significant pre-specified hyperbolic result
  (alpha, 6-month, M4, Holm p = 0.048) does not appear with Euclidean features. The 1-month MoCA alone predicts the 6-month class better than any brain-based model.
- **Hyperbolic geometry did not help.** For link prediction the Euclidean model is better, and for MoCA both geometries are at or near chance.
- **Unit-ball clipping.** The upstream Euclidean decoder rescales embeddings into the unit ball. This lowers validation AUC in every fold, so it is
  off for all main results (supplementary numbers below).

## 1. Data and protocol (shared with the hyperbolic models)

| Item | Value |
|---|---|
| Recordings | 257 MEG PLV graphs: 151 VCI (79 subjects) and 106 MCI (106 subjects); 185 subjects in total |
| Graph | 90 AAL regions; per-recording top 200 edges (5% density), alpha or theta band |
| Folds | 5 subject-level folds (all visits of a subject stay together); every recording is a test graph in exactly one fold |
| Edge split (Aim 1) | per graph: 170 training, 10 validation, 20 test edges; the same number of fixed non-edges for validation and test |
| Encoder input | the training edges only; held-out edges are never seen by the encoder |
| Training | up to 500 epochs, patience 50, at least 100 epochs; the best epoch is chosen by 0.5 x (validation AUC + AP); test edges never influence a choice |
| Metric | per-graph ROC-AUC and AP, averaged over graphs |
| Aim 2 subjects | 71 VCI subjects with a visit-1 recording and a 1-month MoCA (29 impaired); 52 of them have a 6-month MoCA (16 impaired) |

**Euclidean GCN.** The upstream 2-layer GCN (90 -> hidden -> 3) with the Fermi-Dirac decoder, the same loss, decoder and training
hyperparameters as the hyperbolic baseline (lr 0.05, dropout 0.25, weight decay 0.001, margin 0.5, r = 2, t = 1). Two sizes:

| Model | Hidden units | Parameters | Matches |
|---|---|---|---|
| GCN small | 24 | 2259 | hyperbolic baseline (2287) |
| GCN large | 128 | 12035 | hyperbolic tuned model (12169) |

Deviations from the upstream code:
- The upstream Euclidean GCN uses a fixed hidden size (285 parameters). It was patched to the sizes above.
- The in-place unit-ball rescaling of the upstream decoder is disabled for the main results (section 4).
- Embedding dimension 3, to match the 3 ambient coordinates of the hyperbolic model.
- Both GCN sizes use baseline hyperparameters. They were not tuned (the hyperbolic tuned models were).

Hyperbolic reference models were retrained locally with the hyperbolic models' own trainer and frozen settings (tuned = cfg36 for alpha, cfg97 for theta; baseline = cfg00),
3 seeds each. They follow the same recipe but are not bit-identical to the original hyperbolic runs.

## 2. Aim 1: link prediction

### 2.1 Test ROC-AUC, mean over the 257 test graphs, [95% graph-bootstrap CI], 3-seed mean

| Method | Parameters | Alpha | Theta |
|---|---|---|---|
| Common neighbours | - | 0.917 [0.912, 0.922] | 0.922 [0.916, 0.928] |
| Adamic-Adar | - | 0.918 [0.913, 0.923] | 0.923 [0.918, 0.929] |
| Hyperbolic baseline | 2287 | 0.958 [0.955, 0.962] | 0.957 [0.953, 0.961] |
| Hyperbolic tuned | 12169 | 0.959 [0.956, 0.963] | 0.965 [0.962, 0.969] |
| **Euclidean GCN small** | 2259 | **0.969** [0.966, 0.972] | **0.970** [0.967, 0.973] |
| **Euclidean GCN large** | 12035 | 0.968 [0.965, 0.972] | 0.968 [0.964, 0.971] |
| Group template | - | 0.992 [0.989, 0.995] | 0.991 [0.987, 0.994] |

The group template is the fraction of training subjects that have each edge. All methods are scored on the same test pairs. Seed 0 only (the seed the
hyperbolic report used): GCN small 0.967 / 0.967, hyperbolic tuned 0.963 / 0.964 (alpha / theta).

### 2.2 Paired differences in test ROC-AUC (A - B), 3-seed mean, [95% graph-bootstrap CI]

| A - B | Alpha | Theta |
|---|---|---|
| GCN small - hyperbolic baseline | +0.010 [+0.008, +0.013] | +0.013 [+0.011, +0.015] |
| GCN small - hyperbolic tuned | +0.010 [+0.008, +0.012] | +0.004 [+0.003, +0.006] |
| GCN large - hyperbolic tuned | +0.009 [+0.007, +0.011] | +0.002 [0.000, +0.004] (p = 0.047) |
| GCN small - group template | -0.023 [-0.027, -0.019] | -0.021 [-0.025, -0.017] |
| GCN small - GCN large | +0.001 [-0.001, +0.002] | +0.002 [+0.001, +0.004] |
| Hyperbolic tuned - hyperbolic baseline | +0.001 [-0.001, +0.003] | +0.009 [+0.007, +0.011] |

Subject-level bootstrap intervals (resampling subjects with all their visits) are within 0.001 of these. With seed 0 only the GCN-minus-tuned differences are
+0.005 (alpha) and +0.003 (theta), both with intervals that exclude zero.

### 2.3 Variation between seeds (pooled test ROC-AUC per seed)

| Model | Alpha (seeds 0 / 1 / 2) | Theta (seeds 0 / 1 / 2) |
|---|---|---|
| GCN small | 0.967 / 0.970 / 0.969 | 0.967 / 0.972 / 0.970 |
| GCN large | 0.967 / 0.968 / 0.969 | 0.967 / 0.967 / 0.968 |
| Hyperbolic baseline | 0.958 / 0.961 / 0.957 | 0.956 / 0.961 / 0.953 |
| Hyperbolic tuned | 0.963 / 0.955 / 0.960 | 0.964 / 0.966 / 0.967 |

The seed standard deviation of the pooled test AUC is 0.001-0.002 for the GCN (at most 0.0024) and 0.001-0.004 for the hyperbolic models. The bootstrap intervals above cover only the
sampling of test graphs, so differences below about 0.003 should not be read as real. The hyperbolic tuning gain in alpha (+0.005 at seed 0) is +0.001 over 3 seeds.

### 2.4 Effect of the MCI graphs in training

The MCI-augmented models were scored on the 151 VCI test graphs only and compared with models trained on VCI alone (paired, 3-seed mean):

| A - B (VCI test graphs) | Alpha | Theta |
|---|---|---|
| GCN small trained with MCI - VCI only | +0.001 [-0.001, +0.002] | +0.001 [-0.001, +0.003] |
| GCN large trained with MCI - VCI only | +0.002 [0.000, +0.004] | +0.001 [-0.001, +0.002] |

Adding the MCI graphs changes the VCI test AUC by 0.001-0.002, which is not distinguishable from zero (the large GCN in alpha is borderline, p = 0.049, and its interval touches zero).
The pooled test AUCs of the two training sets in `results/aim1_gcn_matrix_by_model.csv` are on 257 and 151 graphs, so they are not comparable with each other.

### 2.5 Training behaviour

Training AUC reaches about 0.993 while validation levels off near 0.97-0.98 (validation AUC 0.972-0.980, depending on band, size and cohort). The best epoch is
between epoch 9 and epoch 285 across the 120 runs of the matrix; none peaks in the first five epochs.

## 3. Aim 2: MoCA classification from the embeddings

**Pre-specified before the full run** (recorded in the docstring of `scripts/aim2_classify_gcn.py`). The Euclidean analogues of the four hyperbolic models,
run through the hyperbolic pipeline's own classification code: same subjects, folds (fold k uses encoder k, which never saw a test subject), nested CV and grids, 1000 within-site
permutations of the whole pipeline with the same shuffle seeds, and Holm correction over the 4 models of each task and band. No further correction is made across bands or tasks.

| Model | Features | Classifier |
|---|---|---|
| M3 (primary) | Euclidean distance between subjects, summed over regions | exponential kernel, SVM / SVR |
| M1 | norm of each region embedding (90 values) | random forest |
| M4 | the embedding coordinates, flattened (270 values) | logistic regression / ridge |
| M2 | norm of each region embedding | RBF SVM / SVR |

Primary encoders: the large GCN (matches the tuned hyperbolic encoders), seed 0. The 1-month task classifies the class (impaired = MoCA <= 25). The 6-month task
regresses the 6-month score from the visit-1 graph and calls a prediction below 25.5 impaired.

### 3.1 Results (balanced accuracy [95% CI], AUC, Holm p)

| Band | Task | M3 | M1 | M4 | M2 |
|---|---|---|---|---|---|
| alpha | 1-month | 0.432 [0.31, 0.55], 0.47, 1.00 | 0.594 [0.48, 0.70], 0.58, 0.18 | 0.445 [0.33, 0.56], 0.48, 1.00 | 0.532 [0.42, 0.65], 0.54, 0.76 |
| alpha | 6-month | 0.500 [0.50, 0.50], 0.61, 1.00 | 0.611 [0.47, 0.75], 0.67, 0.36 | 0.490 [0.36, 0.64], 0.53, 1.00 | 0.472 [0.43, 0.50], 0.49, 1.00 |
| theta | 1-month | 0.441 [0.33, 0.56], 0.45, 1.00 | 0.480 [0.41, 0.56], 0.48, 1.00 | 0.465 [0.35, 0.58], 0.43, 1.00 | 0.501 [0.39, 0.62], 0.51, 1.00 |
| theta | 6-month | 0.500 [0.50, 0.50], 0.47, 1.00 | 0.545 [0.42, 0.68], 0.58, 0.98 | 0.618 [0.49, 0.75], 0.52, 0.33 | 0.486 [0.46, 0.50], 0.45, 1.00 |

No model passes the correction. A balanced accuracy of 0.500 [0.50, 0.50] means the model predicted "normal" for everyone (the regression stays near the mean).

**Stability.** The same models on seeds 0, 1 and 2, and on the small GCN, have mean balanced accuracy between 0.44 and 0.58, and no single run exceeds 0.62. M1 and M4 move by up to
0.1 between seeds, so their larger values are not stable.

### 3.2 Comparison with the hyperbolic models (their published pre-specified results)

| Band, task, model | Euclidean | Hyperbolic (Holm p) |
|---|---|---|
| alpha, 6-month, M4 | 0.490 | 0.681 (0.048) |
| alpha, 6-month, M1 | 0.611 | 0.653 (0.105) |
| alpha, 1-month, M3 | 0.432 | 0.560 (0.787) |
| theta, 6-month, M4 | 0.618 | 0.608 (0.384) |

Both geometries are at or near chance and the intervals overlap. With 71 and 52 subjects the 95% interval on balanced accuracy is about +/-0.10, so a difference below about
0.1 cannot be detected. The one significant hyperbolic result (alpha, 6-month, M4) was already sensitive to the ridge grid and rested on one seed; it does not appear with the Euclidean features.
The Euclidean values are from one encoder seed, the hyperbolic values from one training run; the comparison is not paired.

### 3.3 Reference rows (descriptive; not in the Holm family)

| Reference | Task | Alpha | Theta |
|---|---|---|---|
| 1-month MoCA alone (linear regression) | 6-month | 0.806 [0.68, 0.91] | 0.806 |
| Raw graph metrics (strength, weighted clustering, 4 global values), gradient boosting | 1-month | 0.702 [0.59, 0.81], uncorrected p = 0.008 | 0.470 |
| Raw graph metrics, gradient boosting | 6-month | 0.622 [0.49, 0.76] | 0.618 |

- The 1-month MoCA alone beats every brain-based model for the 6-month class.
- The raw graph-metric row for the 1-month class is the best brain result. It was picked after the fact from 51 models (corrected p = 0.104), so the
  uncorrected p-value here is optimistic. It is chance-level in theta. Treat it as a hint, not a finding. These rows reproduce the published hyperbolic-pipeline values exactly (checks the shared pipeline).

## 4. Supplementary: unit-ball clipping

The upstream Euclidean decoder rescales embeddings into the unit ball (in place) before decoding. With this on (small GCN, 5 folds):

| Band | Cohorts | Val AUC (clipped) | Val AUC (not clipped) | Test AUC (clipped) | Test AUC (not clipped) |
|---|---|---|---|---|---|
| alpha | VCI+MCI | 0.900 | 0.976 | 0.894 | 0.967 |
| theta | VCI+MCI | 0.905 | 0.972 | 0.898 | 0.967 |
| alpha | VCI | 0.909 | 0.975 | 0.886 | 0.967 |
| theta | VCI | 0.908 | 0.976 | 0.885 | 0.964 |

In 12 of the 20 clipped runs the best validation epoch is within the first five epochs. The clipping removes the distance information the decoder needs, so it was turned off for all main results
(`figures/fig3_unit_ball_clipping.png`).

## 5. Limitations

- The GCN was not tuned; the hyperbolic tuned models were. A tuned GCN could score higher, so the Aim 1 gap is a lower bound on what a tuned GCN would show, not a ceiling.
- The hyperbolic reference models were retrained locally and are not bit-identical to the original hyperbolic runs. Per-fold test scores differ by up to about 0.007.
- Aim 2 has low power (71 and 52 subjects). The hyperbolic versus Euclidean Aim 2 comparison is unpaired and rests on one run of each.
- Embedding dimension is 3 for both models, but the hyperbolic tangent space has 2 free coordinates per region and the GCN has 3.
- The Euclidean "norm from the origin" features (M1, M2) are less meaningful than the hyperbolic radius because the origin is arbitrary. They are the direct analogue.
- One cohort, one scanner setting per site, one density (5%). Results do not show whether either geometry generalizes to other data.

## 6. Reproduce

Run from the repository root with the project environment (`euclidean_gcn/requirements.txt`; Python 3.10, PyTorch 2.5.1 CPU). All runs are CPU, deterministic for a given seed, and resumable.

**Prerequisite.** The data are not in the repository. Put the MEG `.mat` files and the clinical spreadsheet in `data/` (git-ignored), then build the shared inputs with the hyperbolic pipeline's
scripts: `VCI_FHNN/scripts/step0_build_dataset.py` (once with its default band, alpha, and once with `--band Theta`) and `VCI_FHNN/scripts/make_labels.py`. They write the graphs, folds and labels to
`VCI_FHNN/data/interim/` and `VCI_FHNN/data/labels/` (also git-ignored). These scripts and the hyperbolic pipeline's configuration (`VCI_FHNN/config/study_config.yaml`) are used unchanged,
so the Euclidean scripts depend on them.

| Step | Command |
|---|---|
| Check the setup | `scripts/phase1_smoke.py`, `scripts/test_equivalence.py`, `scripts/test_integrity.py` |
| Original grid (40 runs, with and without clipping) | `scripts/run_gcn_aim1.py`, then `scripts/summarize_aim1.py` |
| Matrix (2 sizes x 3 seeds x 2 bands x 2 cohorts, 120 runs) | `scripts/run_gcn_matrix.py`, then `scripts/summarize_matrix.py` |
| Retrain the hyperbolic references (60 runs) | `scripts/run_fhnn_repro.py` |
| Paired Aim 1 comparison | `scripts/aim1_compare.py` |
| Aim 2 embeddings and classification | `scripts/aim2_embed_gcn.py`, then `scripts/aim2_classify_gcn.py --band <Alpha/Theta> --task <current/moca6m>` |
| Aim 2 summary and figures | `scripts/summarize_aim2.py`, `scripts/plot_aim1.py`, `scripts/plot_aim2.py` |

Results are in `results/`, figures in `figures/`. Each run's `result.json` records the code commit, package versions and data fingerprints. The
embeddings and per-subject predictions stay in `runs/` (git-ignored) because they contain subject keys.
