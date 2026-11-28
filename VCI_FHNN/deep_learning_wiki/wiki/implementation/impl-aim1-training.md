---
title: "Implementation: Aim 1 FHNN Training (aim1_train_fold.py)"
type: implementation
sources: [fhnn-vci-code, ramirez-2025-fhnn-aging]
tags: [final-project, implementation, fhnn, link-prediction, training]
updated: 2026-11-25
---

# Implementation: Aim 1 FHNN Training

`scripts/aim1_train_fold.py` trains FHNN (HyboNet on the Lorentz manifold) on one subject-level fold, with all code-audit fixes. It uses the **original model classes** and a **new training loop**. `src/fhnn_data.py` holds the shared data helpers. The sweep ([[impl-aim1-sweep]]) and Stage A call this script. Part of [[impl-overview]].

## `src/fhnn_data.py`

| Function | What it does |
|---|---|
| `load_config()`, `band_tag()` | Read `config/study_config.yaml`; band name from `data.band_index` (alpha) or `--band` |
| `load_dataset()` | `adj_top5_<band>.npy`, `manifest.csv`, `splits.csv`; checks that the row counts agree |
| `fold_graphs(man, spl, k)` | Manifest rows for fold k: **test** = fold-k subjects (all visits); **val** = `val_for_fold_k` subjects; **train** = the rest (VCI all visits + MCI). Asserts that no subject is in two sets |
| `split_edges(adj, row, val_prop, test_prop, split_seed)` | Per-graph edge split with RNG seed `[split_seed, row]`, so the split depends on the manifest row, not on list order. 5% val edges, 10% test edges, the same number of non-edges each (fixed). The rest are training edges. Training non-edges come from a pool without the val/test non-edges. A fixed set of non-edges (`train_eval_neg`) is for the train curve |
| `build_graph(adj, row, ecfg)` | Encoder input = **training edges only** (held-out edges hidden), row-normalised with the original `process()`; features = 90 × 90 identity |

## The training script, fix by fix

| Fix ([[final-project-implementation-plan]] § Code audit) | Implementation |
|---|---|
| 4, 5 | Step 0 graphs (200 edges each) and `splits.csv` folds |
| 6 | `--margin` from the config; the script refuses a margin ≥ 1 |
| 7 | Gradient clipping in **every batch** (per parameter, as in the original non-batch path); `StepLR` (γ 0.5, period `--lr-reduce-freq`) steps **once per epoch** |
| 8 | The `state_dict` of the best epoch is kept, saved as `best_model.pth`, and used for the final metrics |
| 11, 12 | Validation scores the stored held-out `val_pos` and the fixed `val_neg` of the validation subjects |
| 14 | `--hidden-dim`: `patch_hidden_dim()` replaces `layers.hyp_layers.get_dim_act_curv` at run time, so every hidden layer gets the width (original: 24 hard-coded, only the last one replaced) |
| 15 | `--loss {margin,bce}`, `--neg-ratio`, `--learn-rt` (a decoder with learned `r` and `t = softplus(t_raw)`) |

## How one run works
1. **Arguments.** Defaults come from `fhnn:` in the config, overridden by the frozen block of the band: `fhnn_tuned:` for alpha, `fhnn_tuned_<band>:` with `--band` (both written by the sweep freeze). Fixed 2026-11-27: before, `--band Theta` took its defaults from the alpha block. The sweep and Stage A give every setting on the command line, so no saved run was affected (all 5 theta `result.json` files hold the `cfg97` settings). The original `config.parser` builds the namespace for `LPModel` (`--c 1.0`, `--act None` as a string, `cuda -1`).
2. **Model.** `LPModel(args)` (2 layers, 91 → hidden → `dim` = 3; the Lorentz model adds one coordinate to the 90 one-hot features; 2287 parameters at hidden 24). With `--learn-rt 1`, `model.dc` is replaced.
3. **Optimizer.** `RiemannianAdam(stabilize=10)`. No weight decay for bias, scale, decoder (`dc.`) and manifold parameters, as in the original.
4. **Epoch.** Training graphs in a random order (RNG `[seed, epoch]`), batches of 64 graphs. Per graph: encode, decode the training edges and `n × neg-ratio` sampled non-edges. One loss for the batch, backward, clip, step. A non-finite loss ends the run with status `nan`.
5. **Loss.** Margin: the same formula as the original `MarginLoss`, ½·[m + max(0, m − p(edge) + p(non-edge))], with each edge repeated `neg-ratio` times. BCE: BCE(p(edge), 1) + BCE(p(non-edge), 0), with clamping.
6. **Evaluation** (evaluation mode, every epoch). Per graph: loss, accuracy (p ≥ 0.5), precision at 0.5, AP, ROC-AUC. Then the **mean over graphs**, so each graph counts once. Splits: `val` (held-out pairs), `train` (training edges + fixed non-edges; `--train-eval-every`), `test` only with `--with-test` (alias `--log-test-curve`). Test metrics never change any choice.
7. **Early stopping.** The original criterion: ½·(val ROC-AUC + val AP). Stop when there is no improvement for `--patience` epochs and the epoch is after `--min-epochs`.
8. **End.** Load the best state. Check the hyperboloid constraint on the validation embeddings: if max |⟨x,x⟩_L + 1| > **1e-3**, the status is `failed_constraint` (float32 gives about 1e-4 at radius about 3).

## Output (run folder)

| File | Content |
|---|---|
| `result.json` | fold, seed, band, status (`ok`, `nan`, `failed_constraint`), settings, budget, graph counts, parameter count, best epoch, epochs run, val metrics, val ROC SD over graphs, constraint error, test metrics (if computed), learned r and t, minutes. Written by write-then-rename, so a reader never sees half a file |
| `curves.csv` | `epoch, split, loss, accuracy, precision_05, ap, roc_auc, lr` |
| `curves.png` | [[impl-learning-curves]] |
| `best_model.pth`, `args.json` | the best weights and the `LPModel` namespace |

Exit code 0 only when the status is `ok`.

## Options for checks
`--overfit N` (train and score N graphs' training edges; no early stopping), `--max-train-graphs N`, `--threads`, `--no-plot`. `--use-att 1` is refused: it crashes in the original code (`LorentzAgg` has no `att` module).

## Checks and timing (2026-11-25)

| Check | Result |
|---|---|
| Overfit, 5 graphs, 150 epochs | Training-edge AUC 0.986 |
| Fold-1 dry run, baseline settings, 60 epochs, 3 threads | 191 training and 20 validation graphs (folds before the labels; the current fold 1 has 187 training, 19 validation and 51 test graphs); **held-out val ROC-AUC 0.972** (epoch 55); constraint error 9e-5; **about 1.7 s per epoch** |
| New options (bce, neg-ratio 5, learn-rt, hidden 128, relu) | Run; 12 169 parameters; r and t move from their start values |
| LR schedule, r = 3, t = 0.5 | Run |

## Command
```
conda run -n vci-fhnn python scripts/aim1_train_fold.py --fold 1 --out logs/fhnn/checks/dryrun_fold1 --epochs 60 --threads 3
```

## Related
[[impl-overview]] · [[impl-aim1-sweep]] · [[impl-step0-dataset]] · [[impl-learning-curves]] · [[hyperbolic-neural-networks]] · [[link-prediction]] · [[fhnn-vci-code]]

## Sources
[[fhnn-vci-code]] · [[ramirez-2025-fhnn-aging]]
