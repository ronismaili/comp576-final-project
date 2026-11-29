---
title: "Final Project: Literature and Code Search (Nov 2026)"
type: project
sources: [baker-2024-hyperbolic-meg-scd, ramirez-2025-fhnn-aging, net-sci-pd-eeg-fhnn, fhnn-vci-code, project-readme]
tags: [final-project, literature-search, code, gnn, hyperbolic, spd, ssl, baselines, small-data]
updated: 2026-11-18
---

# Final Project: Literature and Code Search (Nov 2026)

On 2026-11-18, four parallel searches looked for ideas with **working public code** for the [[final-project]]: Hugging Face, PubMed, Papers with Code (via its successors) and the top ML venues (NeurIPS/ICLR/ICML/MICCAI). The input is 5 bands × 90×90 PLV per subject, 53 labelled subjects, about 106 unlabelled MCI subjects and CPU/Colab compute. Each repo was checked through the GitHub API for stars, last push, license and framework.

The searches agree on three things:
1. No published GNN applies to MEG or EEG connectivity for post-stroke cognitive impairment, which supports the novelty claim.
2. On small connectome datasets, classical features such as tangent space and tabular models often match or beat GNNs. That makes them the bar to report.
3. Euclidean-vs-hyperbolic comparisons should be matched in size, because published critiques find that HGNN gains shrink once sizes are matched.

The section **How easy is each one to implement?** rates every method for first-year CS master's students and proposes a 3-person split. Everything on this page comes from web search, not from course sources, so the whole page is *(background)*. Repo stats are as of 2026-11-18.

## How the search was done
- **Hugging Face:** Papers API, Models and Datasets hubs.
- **PubMed:** E-utilities, plus PMC full text for code-availability statements.
- **Papers with Code:** the site has redirected to HF Trending Papers since 2025. The searchable remnant is the HF org `pwc-archive` (evaluation tables, last updated 2025-09). Brain graph classification barely appears there (HIV-fMRI-77, BP-fMRI-97), and plain GIN scores near chance on those boards.
- **Venues:** proceedings.neurips.cc, OpenReview, PMLR, MICCAI papers and arXiv.
- **Limits:** the GitHub search API hit its rate limit during the Papers with Code and venue passes, so some awesome-lists were only partly scanned. The Katsman & Gilbert code, the BrainGB/NeuroGraph paper numbers, and the Brain-HGCN and BrainHTF code were not found or not verified.

## Headline findings
- **EEG/MEG foundation models need raw time series.** That covers LaBraM, CBraMod, EEGPT, BIOT, Brant, BENDR, BrainOmni and MEG-GPT on HF, plus BrainLM, Brain-JEPA and BrainMass for fMRI. None reads PLV matrices. They become relevant only if parcellated or sensor time series turn up.
- **Only one pretrained model takes connectivity matrices: BrainGFM (ICLR 2026).** It was pretrained on fMRI and AAL116 is one of its atlases (AAL90 + cerebellum), so the MEG-PLV domain shift is large.
- **"Do GDL models help?"** RethinkingBCA (npj AI 2026) finds that message passing *degrades* performance relative to classical ML on ABIDE, ABCD, HCP and PNC. ContrastPool reports ±15–17 points of fold variance at n ≈ 40 and ties logistic regression. Plan the poster for a possible null result.
- **Hyperbolic critique:** Katsman & Gilbert (TMLR 2025, arXiv 2411.06688) find that equal-parameter Euclidean models match or beat HGNNs. *HGNNs Under the Microscope* finds an advantage mainly for link prediction on tree-like graphs. The current pipeline trains with hyperbolic link prediction and then predicts a graph-level label, which is exactly that task mismatch.
- **No hyperbolic repo does graph classification out of the box.** HGCN, FHNN/HyboNet and Hypformer cover only node classification and link prediction. You add a Lorentz-centroid readout yourselves. One exception is ACTION's HKGCN/HKGAT (TPAMI 2026), which is graph-level but has no license.
- **PLV as an SPD matrix.** Raw PLV is not guaranteed to be positive semidefinite. Its elementwise square **PLV∘PLV is PSD**: PLV = |C| with $C=\mathbb E[zz^{H}]$ Hermitian PSD, so $|C|^{\circ 2}=C\circ\bar C$ is PSD by the Schur product theorem. Use $\text{PLV}^{\circ2}+\varepsilon I$ or shrinkage as the SPD input. Set the NaN diagonal to 1 first. This holds only if all pairs were averaged over the same samples, so check against the project's PLV code.

## Recommended stack, mapped to the plan

| Planned experiment ([[final-project]]) | Use | Why |
|---|---|---|
| Baselines / "is there signal?" | **pyRiemann** tangent space + L2-LR per band; **TabPFN** on node strengths (90×5 = 450) or PCA-reduced edges | Both run on CPU and take about an hour each. Strongest small-n connectome floor. |
| Evaluation harness | **julearn** nested CV + the **Rosenblatt 2024** leakage checklist (thresholding, edge selection and scaling inside folds) | Makes a near-chance result defensible ([[small-sample-evaluation]]) |
| End-to-end Euclidean classifier | **Brain Network Transformer** repo (BNT + BrainNetCNN + FBNetGen + vanilla TF from one config), or **BrainGB** recipes | Takes dense N×N directly. Gives the matched-size Euclidean arm. |
| Hyperbolic arm | **geoopt** `Lorentz` + `RiemannianAdam`, the existing FHNN `LorentzLinear`/aggregation layers, and a Lorentz-centroid readout. Optionally compare ACTION HKGCN. | Keeps the current encoder and adds graph-level classification with an auxiliary link-prediction loss |
| SSL pretraining (~106 MCI + all sessions) | **PyGCL** (GraphCL/InfoGraph/BGRL) or the **MaskGAE** masked-edge objective. PTGB if you want a ready `adj: k×n×n` loader. | MaskGAE reuses the link-prediction pretext and PyGCL gives contrastive views |
| Augmentation | **Log-Euclidean mixup** (R-Mixup): $\exp(\lambda\log A+(1-\lambda)\log B)$, a few lines. ACTION graph augmentations. | Tests whether augmentation helps at n = 53 |
| Interpretability | BNT OCRead cluster assignments; gradient attributions; ContrastPool/IBGNN only if time allows | ROI importance panel, checked against BCT findings ([[brain-network-graph-metrics]]) |

## How easy is each one to implement?
Ratings assume **first-year CS master's students** who know Python, scikit-learn and basic PyTorch, but who have not used PyTorch Geometric (PyG), Riemannian or hyperbolic geometry, or MEG before. **Difficulty** runs from ★ (copy a few lines from the docs) to ★★★★★ (research code you must debug). **Hours** is the time for one person to get a first correct number inside the shared CV loop, not a polished experiment. Install notes come from each repo's `pyproject`/`setup`/README, checked 2026-11-18.

| Method | Difficulty | Hours | Install | New concepts to learn | Main gotchas |
|---|---|---|---|---|---|
| Degree / node-strength + LR/SVM | ★ | 1–2 | sklearn only | none | Compute on the same matrices and folds as everything else |
| Tangent-space + LR (pyRiemann) | ★ | 2–4 | `pip install pyriemann` | "Riemannian mean" can be a black box | PLV is not SPD: set the NaN diagonal to 1, square, add $\varepsilon I$. Put `TangentSpace` *inside* the sklearn `Pipeline` so its reference mean is fit per fold |
| TabPFN | ★ | 1–3 | `pip install tabpfn`; Python ≥ 3.10, torch ≥ 2.5; CPU fine at n = 53 | none (sklearn API) | Weights download on first use. v2 handles about 500 features, so use node strengths (450) or PCA. Check the weight license for the version you use |
| Shared CV + permutation harness (sklearn; julearn optional) | ★★ | 4–8 | sklearn; julearn needs Python ≥ 3.12 | Nested CV, leakage | Hard part is discipline, not code: **one fixed split file** used by every model; thresholding, scaling and feature selection inside folds. Plain sklearn `Pipeline` + `RepeatedStratifiedKFold` + `permutation_test_score` is enough if julearn's install fights you |
| Log-Euclidean mixup | ★★ | 2–4 | numpy/scipy | Matrix log/exp | Only mix **training-fold** matrices. Use eigendecomposition (`eigh`), not `scipy.linalg.logm`, for speed and symmetry |
| Matched-size Euclidean GCN (PyG) | ★★ | 6–10 | `pip install torch_geometric`, no compiled extensions needed | Message passing, `Data`/`DataLoader`, graph pooling | Node features = PLV rows (connection profile). Match parameter counts with `sum(p.numel() for p in model.parameters())`. Tiny data, so use early stopping on an inner validation fold |
| Gromov δ-hyperbolicity of the graphs | ★★ | 3–5 | numpy + `scipy.sparse.csgraph` | Gromov product | $O(n^4)$ = about 65 M quadruples per 90-node graph. Vectorize per base point or sample quadruples. Report δ relative to graph diameter |
| Saliency / ROI attribution | ★★ | 4–6 | `captum` (has a PyG helper) | Integrated gradients | Average attributions over folds and seeds, and compare against a shuffled-label model |
| BNT / BrainNetCNN | ★★★ | 8–16 | Repo pins Python 3.9 + torch 1.12 + Hydra + wandb | Transformer on nodes; Hydra configs | Do **not** run its scripts as-is. They hard-code `.cuda()`, log to wandb, and use their own single 70/10/20 split. Copy the model classes (`source/models/`) into your own loop on modern torch. Its loader expects a `.npy` dict with keys `timeseires` (sic), `corr`, `label`, `site` |
| SPDNet (spd_learn) | ★★★ | 8–16 | `pip install spd_learn`; Python ≥ 3.11, torch ≥ 2.3, numpy ≥ 2 | SPD manifold, BiMap/ReEig/LogEig layers | Use float64. Eigen-gradients go unstable when eigenvalues are nearly equal (keep ReEig's threshold). Start with BiMap 90→20 on one band |
| Graph SSL pretraining (PyGCL: GraphCL / InfoGraph) | ★★★ | 12–20 | `pip install PyGCL`: Python ≥ 3.10, torch ≥ 2.0, PyG ≥ 2.5 (clean) | Contrastive losses, augmentations, linear probe | Adapt `examples/` from TU datasets to a list of PLV `Data` objects. With about 160 graphs, keep batches large enough to give negatives. Pretrain once per outer fold or on unlabelled data only, never on test subjects' labels |
| Masked-edge pretraining (MaskGAE idea) | ★★★ | 8–12 (reimplement) | Repo pins torch 1.12 + compiled `torch-scatter`/`torch-sparse` | Masked autoencoding | **Reimplement** about 100 lines on top of the existing link-prediction code ([[fhnn-vci-code]]) rather than installing the repo |
| Hyperbolic graph classifier (geoopt + FHNN layers + Lorentz-centroid readout + auxiliary link-prediction loss) | ★★★★ | 20–35 | `pip install geoopt` (torch ≥ 2.0.1) | Lorentz model, exp/log maps, Riemannian optimizers | Manifold parameters need `RiemannianAdam`. NaNs come from `arccosh` near 1, so clamp and use float64. Check that points stay on the hyperboloid. Best done by the team member who already knows the FHNN code |
| BrainGFM frozen probe | ★★★★ | 16–30 | Research repo, 40 MB checkpoint, no LICENSE file | Foundation-model probing | Map AAL90 onto its AAL116 node slots. Large fMRI→MEG shift. Non-commercial license. Stretch only |
| ACTION HKGCN / HKGAT | ★★★★ | 16–30 | No license, research code | Hyperbolic kernels | Unclear reuse terms. Skip unless the geoopt route fails |

### Starter code for the ★ baselines
A minimal, leakage-safe version that one person can have running on day 1 *(sketch; not run on project data)*:

```python
import numpy as np
from pyriemann.tangentspace import TangentSpace
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, permutation_test_score

def plv_to_spd(A, eps=1e-3):
    A = np.nan_to_num(A, nan=1.0).copy()
    np.fill_diagonal(A, 1.0)
    return A**2 + eps * np.eye(len(A))          # PLV∘PLV is PSD; eps makes it SPD

X = np.stack([plv_to_spd(m) for m in theta_mats])  # (n_subjects, 90, 90)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0)
pipe = make_pipeline(TangentSpace(metric="riemann"),
                     LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
print(cross_val_score(pipe, X, y, cv=cv, scoring="balanced_accuracy").mean())
score, perms, p = permutation_test_score(pipe, X, y, cv=cv, scoring="balanced_accuracy", n_permutations=500)
```

For TabPFN, swap the pipeline for `TabPFNClassifier()` on node strengths (`np.nansum(mats, axis=2)`, concatenated across bands). Keep the same `cv` object. For multiple bands, either loop over bands and concatenate tangent vectors, or build one block-diagonal 450×450 SPD matrix (`scipy.linalg.block_diag`).

### Suggested split for a 3-person team (≈ 20 days to the Dec 8 poster)

| Role | Owns | Difficulty mix | First milestone |
|---|---|---|---|
| **Data + evaluation** (CS student) | Export one de-identified array file (`X`: subjects × 5 × 90 × 90, `y`, site, hashed subject IDs) kept **out of GitHub**. Fixed split file, CV/permutation harness, degree, tangent-space and TabPFN baselines. Results table and error-bar figures | ★–★★ | Baseline table by **Nov 24** |
| **Euclidean deep models** (CS student) | PyG matched-size GCN, BNT/BrainNetCNN classes in the shared loop, log-Euclidean mixup, then PyGCL pretraining if time allows. Captum saliency | ★★–★★★ | GCN + BrainNetCNN numbers by **Dec 1** |
| **Hyperbolic arm** (member who knows FHNN and the data) | Band-bug fix, per-subject threshold, Lorentz-centroid readout with auxiliary loss, matched parameter count with the GCN, δ-hyperbolicity | ★★★★ | FHNN graph classifier by **Dec 1**; figures Dec 2–7 |

Thanksgiving (Nov 26–27) falls in week 2, so plan on about 2.5 working weeks. If the hyperbolic classifier is not stable by Dec 1, fall back to the existing frozen FHNN radii/embeddings plus a probe for the comparison. That still answers "does geometry matter?" at matched size.

### Learning resources (one sitting each)
- PyG: "Introduction by Example" and the graph-classification Colab in the PyG docs (pytorch-geometric.readthedocs.io).
- pyRiemann: "Tangent space" examples gallery (pyriemann.readthedocs.io).
- geoopt: `Lorentz`/`Stereographic` manifolds and `RiemannianAdam` docs (geoopt.readthedocs.io). Course-side theory: [[hyperbolic-geometry]], [[hyperbolic-neural-networks]].
- PyGCL: the `examples/` folder (GraphCL, InfoGraph on TU datasets).
- Evaluation pitfalls: [[small-sample-evaluation]], Varoquaux 2018, Rosenblatt 2024.

## Verified code (deduplicated)

| Method | Paper | Repo | Health (2026-11-18) | Dense N×N? | Verdict |
|---|---|---|---|---|---|
| Tangent-space SPD features | Barachant 2012; Dadi 2019 | pyRiemann/pyRiemann (also nilearn `ConnectivityMeasure(kind="tangent")`) | 786★, push 2026-11, BSD-3 | Yes (needs SPD) | **Adopt (baseline)** |
| SPDNet / TSMNet layers | Huang & Van Gool 2017; Kobler NeurIPS 2022 | spdlearn/spd_learn | 42★, push 2026-11, BSD-3, torch ≥2, Py ≥3.11 | Yes (SPD) | **Adopt (stretch: SPDNet)** |
| TabPFN | Hollmann, Nature 2025 | PriorLabs/TabPFN | 8.5k★, push 2026-11, Apache-2.0 code. v2 weights need attribution; v2.5+ weights are non-commercial. | Vectorized | **Adopt (baseline)**. v2 handles about 500 features; v3.5 up to 20k. |
| TabICLv2 | arXiv 2602.11139 | soda-inria/tabicl | 1.5k★, push 2026-11 | Vectorized | Optional robustness check |
| Brain Network Transformer | Kan et al., NeurIPS 2022 | Wayfear/BrainNetworkTransformer | 154★, push 2022-12, MIT, torch 1.12, Hydra/wandb | Yes | **Adopt**. ABIDE AUROC 80.2 (BrainNetCNN 74.9). |
| BrainGB | Cui et al., IEEE TMI 2023 (PMID 36318557) | HennyJie/BrainGB | 219★, push 2024-04, MIT, old torch 1.8 pins | Yes | Reference / Euclidean recipes |
| RethinkingBCA | npj AI 2026, arXiv 2501.17207 | LearningKeqi/RethinkingBCA | 7★, push 2026-02, no license | Yes | **Adopt (framing + classical scripts)** |
| PyGCL | GraphCL / InfoGraph / BGRL | PyGCL/PyGCL | 967★, push 2026-02, Apache-2.0, PyG | Via PyG | **Adopt (SSL)** |
| MaskGAE | KDD 2023 | EdisonLeeeee/MaskGAE | 90★, push 2024-10, no license | Via PyG | Adopt (component) |
| GraphMAE | KDD 2022 | THUDM/GraphMAE (`pyg` branch) | 595★, push 2023-04, no license, DGL main | Via PyG branch | Alternative to PyGCL |
| PTGB (brain-graph pretraining) | Yang et al., CHIL 2023 | Owen-Yang-18/BrainNN-PreTrain | 20★, push 2023-09, no license | Yes (`adj` k×n×n) | Adopt / stretch |
| geoopt | Kochurov 2020 | geoopt/geoopt | 1.1k★, push 2026-11 | Own code | **Adopt (hyperbolic arm)** |
| ACTION (HKGCN/HKGAT + augmentations) | Yang et al., IEEE TPAMI 2026 (PMID 41418009) | mxliu/ACTION-Software | 29★, push 2025-11, **no license** | Yes | Adopt parts (check license) |
| hyperBrain (MEG hyperbolic + classifier) | Baker et al., JBHI 2024 ([[baker-2024-hyperbolic-meg-scd]]) | ColeSBaker/hyperBrain | 6★, push 2023-10, MIT | Yes | Cite / reference |
| age_prediction (FHNN on MEG) | Ramirez et al., JBHI 2025 ([[ramirez-2025-fhnn-aging]]) | Hramir/age_prediction | 1★, push 2025-01, no license | Yes | Already used; cite |
| Hypformer | Yang et al., KDD 2024 | Graph-and-Geometric-Learning/hyperbolic-transformer | 45★, push 2025-08, MIT, torch 2.2 / PyG 2.5 | Node-level only | Optional (cleanest Lorentz layers) |
| BrainGFM | Wei et al., ICLR 2026 | weixinxu666/BrainGFM | 21★, push 2026-09, README says CC BY-NC-SA but no LICENSE file; 40 MB checkpoint | Yes (`node_feat` N×N, adjacency FC > 0.3) | Stretch (frozen probe; fMRI→MEG shift) |
| julearn | Hamdan et al., GigaByte 2024 (PMID 38496213) | juaml/julearn | 33★, push 2026-11, AGPL-3.0 | n/a | **Adopt (CV harness)** |
| Leakage demos | Rosenblatt et al., Nat Commun 2024 (PMID 38418819) | mattrosenblatt7/leakage_neuroimaging | 2★, no license | n/a | Checklist / cite |
| G-Mixup | Han et al., ICML 2022 | ahxt/g-mixup | 105★, push 2024-02, no license | Graphon-based | Prefer R-Mixup formula |
| ContrastPool | Xu et al., IEEE TMI 2024 | AngusMonroe/ContrastPool | 29★, push 2025-03, GPL-3.0, DGL | Yes | Cite (variance evidence) |

## Three "novel but feasible" project ideas
1. **Geometry shoot-out on the native matrix.** Compare the thresholded graph (FHNN radii), the SPD manifold (tangent-space LR → SPDNet on $\text{PLV}^{\circ2}+\varepsilon I$) and Euclidean (BNT/BrainNetCNN). Use one shared nested CV with permutation p-values. This makes a "which geometry fits PLV?" panel, and the SPD arm needs no threshold.
2. **Matched-parameter Euclidean vs Lorentz encoder, framed by Katsman & Gilbert.** Use the same 2-layer GCN backbone and the same tuning budget. Train each two ways: (a) link-prediction pretrain → probe, and (b) end-to-end classification with an auxiliary link-prediction loss. Report the **Gromov δ-hyperbolicity** of the PLV graphs next to the accuracy differences. This tests the "geometry helps link prediction, not graph labels" claim on this data, and a null result is still a finding.
3. **Self-supervised pretraining with a label-efficiency curve.** Pretrain on all unlabelled and labelled graphs with MaskGAE or GraphCL, adding log-Euclidean mixup as augmentation. Then probe at 10–100% of the labelled training set and compare pretrained vs scratch vs tangent-space LR.

These overlap with candidate directions 1–3 on [[final-project]]. Per [[final-project-deliverables]], **do not add more methods than the team can evaluate cleanly**. The minimum viable set is: tangent-space + TabPFN floor, BNT/BrainNetCNN Euclidean arm, FHNN arm with a graph readout, and one SSL pretext.

## Avoid
- **HGCN (HazyResearch/hgcn):** pins torch 1.1, has no license and does node/link tasks only. Reuse its layers, not its scripts. The same applies to the FHNN repo's training scripts.
- **ann4brains** (Caffe, 2020), **brainnetcnnVis_pytorch** (2018), **facebookresearch/hgnn** (archived) and **LGCN** (2021): dead. Use BNT's BrainNetCNN instead.
- **BrainGNN_Pytorch:** no license, old PyG API, and only 62.4 AUROC on ABIDE in BNT's table.
- **HypLL:** MIT and maintained, but it has no graph layers.
- **GraphCL original repo:** its `num_nodes` errors break with newer PyG, so use PyGCL. **DGL-only code** (ContrastPool, GraphMAE main) risks missing wheels for current torch.
- Reported accuracies above 90% on small EEG/MEG sets usually come from segment-level splits. Cite their design, not their numbers (e.g., MF-MGCN, PMID 40672873; one-class MEG GCN, PMID 41337313).

## Background citations (PubMed, no code)
- **PMID 41351547:** minor-stroke resting MEG (n = 49, 2 visits). Rising contralesional frontoparietal **beta** connectivity tracked cognitive improvement. **It may be the same cohort; check before citing it as independent.**
- **PMID 37842126:** acute-stroke EEG theta global efficiency and clustering correlated with 3-month MoCA (n = 87). Supports the theta focus and graph-metric baselines.
- **PMID 33402437:** fMRI FC ridge regression predicted 36-month cognition after minor stroke, with permutation tests and external validation. A rigor template.
- **PMID 41845449:** systematic review finding that EEG FC biomarkers of stroke recovery are inconsistent. Frames modest results.
- **PMID 33400645:** graph Gaussian embeddings of MEG networks → classifiers for AD progression. The closest analogue of embed-then-classify.
- **PMID 40411061:** hyperbolic-disk embedding localizes AD-disrupted regions. Supports hyperbolic ROI interpretability.
- **PMID 28655633** (Varoquaux 2018): CV error bars are about ±10% at n ≈ 100. Report CIs.
- **PMID 35247546, 40153923:** MEG for MCI and MCI→AD on BioFIND. Realistic MEG accuracy ranges, plus a spectral baseline.
- Hyperbolic brain-graph papers without code, useful for related work: Brain-HGCN (arXiv 2509.14965), HKC (MICCAI 2025), HLBG (arXiv 2607.07077), Hyperbolic Brain Representations (arXiv 2409.12990).

## Related
[[final-project]] · [[final-project-deliverables]] · [[graph-neural-networks]] · [[hyperbolic-neural-networks]] · [[hyperbolic-geometry]] · [[link-prediction]] · [[small-sample-evaluation]] · [[transfer-learning]] · [[meg-functional-connectivity]] · [[brain-network-graph-metrics]]

## Sources
Web search 2026-11-18 (no raw file). Project context: [[baker-2024-hyperbolic-meg-scd]] · [[ramirez-2025-fhnn-aging]] · [[net-sci-pd-eeg-fhnn]] · [[fhnn-vci-code]] · [[project-readme]]
