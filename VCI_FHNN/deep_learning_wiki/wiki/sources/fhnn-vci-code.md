---
title: "fhnn_vci_public: FHNN code for VCI MEG"
type: source
raw: "VCI_FHNN/fhnn_vci_public (git: github.com/dimitriospantazis/fhnn_vci_public, 2 commits)"
sources: [fhnn-vci-code]
tags: [final-project, code, fhnn, hgcn, link-prediction]
updated: 2026-11-25
---

# fhnn_vci_public: FHNN Code for VCI MEG

The code base for the [[final-project]]. It is a fork of the HGCN and FHNN repositories (Chami 2019; Chen 2022), adapted by the Pantazis group to train one link-prediction model over **many subject graphs**. It follows [[ramirez-2025-fhnn-aging]]. The pipeline has 3 steps: import PLV → train → visualize. About a third of the repo is left over from the Cam-CAN aging project (360 ROIs, cortical thickness, age labels) and is never called for VCI. This page maps the structure (read in full on 2026-11-25) and records what the code actually does, because several defaults differ from what the papers and the [[vci-meg-report-draft]] state. The fix list and the new scripts are on [[final-project-implementation-plan]].

## Where it lives
- **Code:** `H:\My Drive\Courses\deep_learning\comp576-final-project\VCI_FHNN\fhnn_vci_public` (WSL `/mnt/h/My Drive/Courses/deep_learning/comp576-final-project/VCI_FHNN/fhnn_vci_public`).
- **Full data:** `H:\My Drive\Courses\deep_learning\comp576-final-project\VCI_FHNN\data\PLV mats` (257 recordings, VCI + MCI). Layout and file-name patterns: [[final-project]] § Code and data locations.
- **All paths in the code are relative to `os.getcwd()`**, so run every step from the repo root. Inputs: `data_matlab/phaseconnectivity_rois/*.mat` (step 1). Intermediate: `data/vci/` (`utils/constants_utils.py` `DATAPATH`; `utils/data_utils.py` loads `vci_plv_rms.npy`; step 2 reads `vci_threshold.txt`). Outputs: `logs/lp/<date>/<run>/` (read back by `utils/access_embeddings_utils.py` and `threshold_utils.py`).
- **Shipped data is a 29-subject subset.** `data/vci/vci_plv_rms.npy` is 29 × 90 × 90 float64, built from the 29 JHU visit-1 files in `data_matlab/`. `vci_labels.txt` holds the **90 AAL ROI names**, not class labels. `vci_threshold.txt` = 0.490 (pooled 95th percentile of that subset).
- Last code change: 2026-11-11 (no edits since the 2026-11-16 ingest). The local git index is empty (`git status` shows every tracked file as a staged deletion, though the files are on disk), likely a Drive-sync artefact. Run `git reset` before committing anything.

## Repository map
Line counts are approximate. **Bold** = on the VCI execution path.
```
fhnn_vci_public/
├── step1_ import_plv_matrices.py   79   MAT → data/vci/{vci_plv_rms.npy, vci_labels.txt, vci_threshold.txt}
├── step2_train_graph_iteration.py 571   main trainer: multi-graph link prediction (the one to run)
├── step3_vci_visualization.py     107   Poincaré-disk plot of one subject (hard-coded F:\ log path)
├── train.py                       194   original single-graph HGCN/FHNN trainer (legacy; imports geoopt)
├── config.py                       72   argparse flags: training / model / data groups
├── visualization.py              1811   plotting library (mostly Cam-CAN age/cortex plots)
├── environment.yml                121   conda env "vci_cpu" (UTF-16 file)
├── models/
│   ├── base_models.py             794   BaseModel, NCModel, **LPModel** (decode, loss, metrics, evaluation)
│   ├── encoders.py                267   Shallow, LorentzShallow, MLP, HNN, GCN, GAT, HGCN, **HyboNet**
│   ├── decoders.py                110   node-classification decoders only (unused for lp)
│   └── centroid_regression_model.py 41  centroid-distance regression head (off: use_centroid_loss = False)
├── layers/
│   ├── hyp_layers.py              304   **LorentzGraphConvolution = LorentzLinear + LorentzAgg**; HGCN layers; get_dim_act_curv
│   ├── layers.py                   88   GraphConvolution, Linear, **FermiDiracDecoder**
│   └── att_layers.py              144   GAT attention
├── manifolds/                           Euclidean, Hyperboloid, PoincareBall (HGCN-style, take c);
│   ├── lorentz.py                 265   **Lorentz** (subclass of geoopt's Lorentz, k = 1)
│   └── lmath.py                   737   Lorentz math: inner, dist, dist0, cdist, expmap0, logmap0, lorentz_to_poincare
├── optim/                               **RiemannianAdam** (radam.py), RiemannianSGD; sparse/line-search variants unused
├── utils/
│   ├── data_utils.py             1261   **load_data → load_data_lp → load_data_vci; mask_edges; process**
│   ├── train_utils.py             193   flag parser (add_flags_from_config, "None" → None), run-dir naming
│   ├── eval_utils.py               20   **MarginLoss**, acc_f1
│   ├── constants_utils.py         417   Cam-CAN constants, subnetwork maps, colours (NUM_ROIS = 360 here)
│   ├── access_embeddings_utils.py 290   load saved embeddings into DataFrames by log date
│   ├── graph_measure_utils.py     182   hyperbolic degree / betweenness centrality, HTLC
│   ├── hyperbolicity.py, math_utils.py, threshold_utils.py, correlation_utils.py   helpers; correlation = Cam-CAN
├── hyperbolic_clustering/               hyperbolic k-means (hkmeans.py) + cluster radii/cohesion metrics;
│                                        demo graphs (Enron, football, polblogs, WordNet …)
├── old_code_unused/                     age predictor, statistics and graph-theory notebooks (Cam-CAN)
├── data/vci/, data_matlab/              29-subject subset (see above)
└── logs/lp/2025_6_16/12/                one saved run (see "Saved run")
```

## How step 2 runs (call graph)
1. **Flags.** `config.py` defaults are for Cora node classification (`--task nc`, `--dataset cora`, `--model GCN`), so every VCI run must pass `--task lp --dataset vci --model HyboNet --manifold Lorentz`. Step 2 then hard-codes `use_margin_loss = True`, `use_batch_learning = True` and turns off super node, thickness and myelin features.
2. **Data** (`utils/data_utils.py`): `load_data` → `load_data_lp('vci')` → `load_data_vci(threshold, NUM_SBJS_VCI = 29)` → `get_adj_mat_dataset_splits_with_features_and_subj_labels_and_indices_vci`:
   - binarize each PLV at the global threshold after zeroing the diagonal (`get_adjacency_matrix_vci`);
   - split the **recordings** 70/20/10 with `train_test_split(random_state=42)`: 20 / 5 / 4 graphs for 29;
   - node features = `np.eye(90)` (one-hot region IDs); the "age_label" field just holds the index.
3. **Per graph:** `mask_edges(adj, val_prop, test_prop, split_seed)` shuffles the upper-triangle edges and builds `adj_train` without the first 5% (val) and next 10% (test) edges. It then **overwrites `train_edges` with all edges and `train_edges_false` with all non-edges**. `load_data` stores these as `graph_data['edges']` / `['edges_false']`. `process` row-normalizes `adj_train + I` into `adj_train_norm`.
4. **Model** `LPModel(args)` (see below), then `RiemannianAdam(lr, stabilize=10)` with weight decay on Euclidean weights only (not bias, scale or manifold parameters), and `StepLR(step_size = lr_reduce_freq or epochs, gamma 0.5)`.
5. **Epoch loop:** `batch_learning_for_index_to_embeddings_dict` encodes training graphs in batches of 64 (so with 20 graphs, **one gradient step per epoch**). It sums the loss over graphs, then backprop, `optimizer.step()`, `lr_scheduler.step()`. Then `evaluate_graph_data_dicts_and_get_index_to_embeddings_dict` on val and test graphs (`no_grad`) logs ROC, AP and accuracy. Early stopping uses mean(ROC, AP) on validation, with `patience` and `min-epochs`.
6. **Save** (`--save 1`) to `logs/lp/<Y_M_D>/<n>/`: `log.txt`, `config.json`, `model.pth`, `best_embeddings.npy` (val embeddings at the best epoch), `embeddings/embeddings_{train,val,test}_<index>.npy` (one 90 × (dim+1) hyperboloid array per graph).

## Model internals (HyboNet on the Lorentz manifold)
- **Input lift** (`BaseModel.encode`): prepend a zero time coordinate to the 90-d one-hot, then `expmap0` → a 91-d point on the hyperboloid.
- **Layers** (`get_dim_act_curv`, lp task): dims = `[91, 24, dim]` (`HIDDEN_LAYER_DIM = 24` hard-coded), so there are **2 `LorentzGraphConvolution` layers**. Each one:
  - `LorentzLinear`: dropout → `nn.Linear` → time coordinate = sigmoid(·)·e^{scale} + 1.1, then the space part is rescaled onto the hyperboloid (FHNN's "Lorentz linear" with a learnable scale);
  - `LorentzAgg`: `spmm(adj_norm, h)`, then divide by $\sqrt{|\langle s,s\rangle_{\mathcal L}|}$ = the **Lorentzian centroid** of the neighbours (attention only if `--use-att 1`).
  - There is no activation on layer 1; `--act` applies only before layer 2's linear map.
- **Decoder** (`LPModel.decode`): `Lorentz.sqdist` = $-2-2\langle x,y\rangle_{\mathcal L}$, the **squared Lorentzian distance**, not the geodesic. The Fermi–Dirac decoder gives $p=1/(e^{(d^2-r)/t}+1)$ with $r=2$, $t=1$ fixed.
- **Loss** (`MarginLoss`): for the stacked `[pos, neg]` scores, `relu(margin − pos + [pos, neg]).mean()`. Negatives are resampled at random to match the positives (`get_edges`). With probabilities in [0, 1] and margin 2 the hinge is never inactive, so the loss is linear in neg − pos.
- **Curvature:** the `Lorentz` manifold has k = 1 built in, and its `sqdist` ignores `c`, so **`--c` has no effect for HyboNet**. `c` matters only for the HGCN-style `Hyperboloid` and `PoincareBall` manifolds.
- **Size:** 2287 parameters at `dim 3` (from the saved run).
- **Euclidean / other encoders:** the same `LPModel` path works with `--model GCN --manifold Euclidean` (embeddings L2-normalized before `sqdist`), `HGCN --manifold PoincareBall|Hyperboloid`, `HNN`, `MLP` and `Shallow`. This is the matched comparison Aim 1 needs.

## Configuration (`config.py`)
- **Encoders:** `Shallow, MLP, HNN, GCN, GAT, HGCN, HyboNet`. **Manifolds:** `Euclidean, Hyperboloid, PoincareBall, Lorentz`.
- **Defaults:** lr 0.01, epochs 150, patience 100, min-epochs 100, RAdam, `dim` 128, `c` 1.0 (`None` = learned), Fermi–Dirac $r=2$, $t=1$, margin 2, **val-prop 0.05, test-prop 0.1** edges, normalize-feats 1, normalize-adj 1, split-seed 1234, seed 1234.
- **README / `.vscode/launch.json` command:** `--task lp --act None --dataset vci --model HyboNet --manifold Lorentz --dim 3 --num-layers 2 --bias 1 --lr 0.05 --dropout 0.25 --weight-decay 1e-3 --grad-clip 0.1 --patience 50 --log-freq 5 --cuda -1 --seed 1234 --save 1`. The README's notebook example calls `train_graph_iteration.py` (the file is `step2_train_graph_iteration.py`).

## Environment
**Use this for the 576 project:**
- **Conda env `vci-fhnn`** (Windows Anaconda, created 2026-11-25) from `environment_576.yml` in this repo. Rebuild: `conda env create -f environment_576.yml`, then `conda activate vci-fhnn`. Run a script without activating: `conda run -n vci-fhnn python <script>`.
- Versions: Python 3.10.22, torch 2.5.1 (CPU), geoopt 0.5.0, NumPy 1.26.4, SciPy 1.10.1, scikit-learn 1.7.0, pandas 2.3.0, statsmodels 0.15.0, neuroHarmonize 2.5.2 (+ neuroCombat), plus matplotlib, seaborn, networkx, pyyaml, tqdm, ipykernel.
- `gensim` (`hyperbolic_clustering/utils/embed.py`) and `apex` (`optim/mix.py`) are left out because those modules are unused. The older `fhnn` env has the same core versions.
- Smoke test passed: Lorentz constraint, `dist0` = tangent norm, `logmap0` inverts `expmap0`, `cdist` symmetric, neuroHarmonize learn/apply. TabPFN is not installed (dry-run check first).

**Original repo environment:** `environment.yml` (UTF-16 LE; re-save as UTF-8 if conda rejects it): env `vci_cpu`, Python 3.10.18, PyTorch 2.5.1 (CPU), geoopt 0.5.0, numpy 1.26.4, scikit-learn 1.7.0, networkx 3.4.2. CPU only (`--cuda -1`); no PyTorch Geometric. Graphs are scipy/torch sparse matrices.

## Saved run (`logs/lp/2025_6_16/12/`)
The README configuration on the 29-subject subset: 20 / 5 / 4 graphs, global threshold 0.490, alpha band (see issues). Best epoch 78: val ROC 0.957 / AP 0.916; test ROC 0.951 / AP 0.895. These numbers are **inflated**, because they are scored on all edges, 85% of which are in the encoder input (issue below). Do not cite them as held-out link prediction.

**Reproduced 2026-11-25** (Run 0, env `vci-fhnn`; [[final-project-implementation-plan]] § Run 0):
- With the repo's saved `data/vci/vci_plv_rms.npy`, the split is identical (test recordings [0, 16, 9, 27], 1486 test edges). Best epoch 82; val ROC/AP 0.955/0.914; test 0.940/0.875.
- **The split depends on file order.** `step1` lists files with `os.listdir`, which gives a different order on Google Drive (28 of 29 positions change). The seed-42 split then selects other test recordings, and test ROC/AP becomes 0.973/0.942.
- **Training metrics are not logged.** `reset_epoch_stats` at each validation discards them. Run 0 adds one log line to a working copy to plot them, and the best metrics do not change.
- The loss stays near 1.65 because margin 2.0 keeps the margin loss ≥ 1. One run on 29 graphs takes about 25 s on the CPU.

## Issues
Found on ingest (2026-11-16):
- **Wrong band.** `step1` reads `mat_data['band'][2]`. In the MAT files `band` loads as a 5×1 array ordered Delta, Theta, **Alpha**, Beta, Gamma, so Python index 2 is **alpha, not theta**. This was verified on a file in `data_matlab/` and on a file in `VCI_FHNN/data/PLV mats/`. Either the reported "theta" results in [[vci-meg-report-draft]] were alpha, or a different script was used. **Check before reusing the embeddings.** Use index 1 for theta.
- **Global threshold.** The pooled 95th percentile gives each subject a different density. This is Problem 4 in [[final-project]]; [[project-readme]] specifies a per-subject top 5%.
- **Only 29 MAT files** are in `data_matlab/`, and `TOTAL_SBJS_VCI = 29` is hard-coded in `utils/data_utils.py`. The full set is in `VCI_FHNN/data/PLV mats/` (257 files).
- The README's lr (0.05) differs from Ramirez's best (0.025) and from the config default (0.01).

Found in the full read (2026-11-25), beyond the 10-item audit on [[final-project-implementation-plan]] (recording-level split, margin 2, no grad clip / curvature clamp in the batch path, scheduler stepped twice, last-epoch save, no per-pair scores, `cdist`/`dist0` ignore `k`):
- **Logged val/test metrics score visible edges.** `mask_edges` hides 15% of each graph's edges from `adj_train` but then sets `train_edges` = all edges. Training, validation, test and early stopping all score `graph_data['edges']`, i.e. every edge, most of which the encoder sees as input. The masked val/test edge sets are built but **never scored**. Held-out link prediction needs a new scorer that uses `test_edges` / `test_edges_false` (the plan's `aim1_eval.py`).
- **Masked edges are training negatives.** The original `mask_edges` line puts val/test positives into `train_edges_false`. It is overwritten, so it is harmless now, but do not restore it.
- **Validation is noisy.** Negatives are resampled with `np.random` at every evaluation, so the early-stopping metric changes between epochs even with fixed weights.
- `--c` is ignored for `Lorentz` (k = 1 fixed); `--grad-clip` is ignored, because `use_batch_learning` is hard-coded.
- **`--use-att 1` crashes** (found 2026-11-25): `LorentzAgg.forward` calls `self.att`, which `__init__` never creates (`AttributeError`). Hyperbolic attention is therefore unusable in this repo.
- **`MarginLoss` has a constant term.** It applies the hinge to both columns of [p(edge), p(non-edge)], so column 0 always adds the margin: loss = ½·[m + max(0, m − p(edge) + p(non-edge))]. The gradients are not affected, but the logged loss is never below m/2.
- `step3` hard-codes `F:\MYPROJECTS17\…\logs\lp\2025_6_16\12\embeddings\embeddings_train_2.npy` and splits paths on `\\`.
- `utils/constants_utils.py` sets `NUM_ROIS = 360` (Cam-CAN), while `data_utils.py` sets 90. `visualization.py`'s per-ROI radius plots loop over 360 regions, so they need editing before use on VCI (`base_models.py` imports the constant but does not use it).

## Related
[[hyperbolic-neural-networks]] · [[hyperbolic-geometry]] · [[link-prediction]] · [[final-project-implementation-plan]] · [[project-readme]] · [[final-project]] · [[net-sci-pd-eeg-fhnn]]

## Sources
[[fhnn-vci-code]] · [[ramirez-2025-fhnn-aging]]
