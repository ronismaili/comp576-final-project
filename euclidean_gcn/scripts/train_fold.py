"""Aim 1: train the Euclidean GCN link-prediction model on one fold of one band.

Same protocol as the FHNN training script (VCI_FHNN/scripts/aim1_train_fold.py): subject-level folds, per-graph
edge split (5% validation, 10% test, encoder input = training edges only), fixed validation/test non-edges,
margin loss, per-parameter gradient clipping, early stopping on 0.5 * (validation ROC-AUC + AP), best-epoch weights.
The only intended difference is the encoder: an Euclidean GCN (90 -> hidden -> dim), size-matched to the FHNN.
The upstream Euclidean decoder rescales embeddings into the unit ball; that is OFF by default here (--unit-ball 0)
because with it validation ROC-AUC peaks at epoch 1 and then falls (about 0.90 vs 0.975 without it, 5-fold mean).

Defaults = the FHNN baseline setting "cfg00" (study_config.yaml: sweep.baseline) and the S2 budget (sweep.s2).
`--cohorts VCI` trains and evaluates on VCI graphs only (the MCI-augmentation ablation).
Test edges are scored ONCE, for the best-epoch model (--with-test); they never affect any choice.

Output (--out): result.json, curves.csv, best_model.pth (all git-ignored).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gcn_lib as L   # noqa: E402


def parse_args(cfg: dict, argv=None) -> argparse.Namespace:
    b, s2 = cfg["sweep"]["baseline"], cfg["sweep"]["s2"]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--band", default="Alpha", help="Alpha or Theta")
    ap.add_argument("--cohorts", default="VCI,MCI", help="VCI,MCI (augmented) or VCI (ablation)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dim", type=int, default=3, help="embedding size (the FHNN uses 3 ambient coordinates)")
    ap.add_argument("--seed", type=int, default=cfg["fhnn"].get("seeds", [0])[0])
    ap.add_argument("--lr", type=float, default=b["lr"])
    ap.add_argument("--dropout", type=float, default=b["dropout"])
    ap.add_argument("--weight-decay", type=float, default=b["weight_decay"])
    ap.add_argument("--margin", type=float, default=b["margin"])
    ap.add_argument("--r", type=float, default=b["r"])
    ap.add_argument("--t", type=float, default=b["t"])
    ap.add_argument("--grad-clip", type=float, default=b["grad_clip"])
    ap.add_argument("--lr-reduce-freq", type=lambda x: None if str(x).lower() == "none" else int(float(x)),
                    default=b.get("lr_reduce_freq"))
    ap.add_argument("--loss", choices=["margin", "bce"], default=b["loss"])
    ap.add_argument("--neg-ratio", type=int, default=int(b["neg_ratio"]))
    ap.add_argument("--learn-rt", type=int, default=int(b["learn_rt"]))
    ap.add_argument("--hidden-dim", type=int, default=int(b["hidden_dim"]))
    ap.add_argument("--act", default=str(b["act"]))
    ap.add_argument("--epochs", type=int, default=s2["epochs"])
    ap.add_argument("--patience", type=int, default=s2["patience"])
    ap.add_argument("--min-epochs", type=int, default=s2["min_epochs"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--unit-ball", type=int, choices=[0, 1], default=0,
                    help="0 (default, main results) = unconstrained Euclidean embeddings; 1 = keep the upstream "
                         "decoder's in-place rescaling into the unit ball (supplementary only: it breaks training)")
    ap.add_argument("--with-test", action="store_true", help="score the test edges once, at the best epoch")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    a.cohorts = tuple(c.strip() for c in a.cohorts.split(",") if c.strip())
    if not set(a.cohorts) <= {"VCI", "MCI"} or "VCI" not in a.cohorts:
        ap.error("--cohorts must be VCI or VCI,MCI")
    if a.loss == "margin" and not a.margin < 1:
        ap.error("--margin must be < 1")
    return a


def main(argv=None) -> int:
    cfg = L.load_config()
    a = parse_args(cfg, argv)
    import torch
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    adj, man, spl = L.load_dataset(cfg, a.band)
    fg = L.fold_graphs(man, spl, a.fold, a.cohorts)
    build = lambda rows: [L.build_graph(adj, r, cfg["edges"]) for r in rows]   # noqa: E731
    train_g, val_g = build(fg.train), build(fg.val)
    test_g = build(fg.test) if a.with_test else []

    s = {k: getattr(a, k.replace("-", "_")) for k in ("lr", "dropout", "weight_decay", "margin", "r", "t", "grad_clip",
                                                       "lr_reduce_freq", "loss", "neg_ratio", "learn_rt", "hidden_dim", "act")}
    model, args = L.build_model(s, adj.shape[1], a.dim, a.seed, unit_ball=bool(a.unit_ball))
    L.add_fhnn_to_path()
    from manifolds.base import ManifoldParameter
    from optim.radam import RiemannianAdam
    loss_fn = L.make_loss(a.loss, a.margin)
    n_params = int(sum(p.numel() for p in model.parameters()))
    no_decay = ("bias", "scale", "dc.")
    groups = [
        {"params": [p for n, p in model.named_parameters()
                    if p.requires_grad and not any(k in n for k in no_decay) and not isinstance(p, ManifoldParameter)],
         "weight_decay": a.weight_decay},
        {"params": [p for n, p in model.named_parameters()
                    if p.requires_grad and (any(k in n for k in no_decay) or isinstance(p, ManifoldParameter))],
         "weight_decay": 0.0},
    ]
    opt = RiemannianAdam(params=groups, lr=a.lr, stabilize=10)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=a.lr_reduce_freq or a.epochs, gamma=0.5)

    curves, best, best_state, best_epoch, counter, status = [], -math.inf, None, 0, 0, "ok"
    epoch = 0
    for epoch in range(1, a.epochs + 1):
        lr_now = opt.param_groups[0]["lr"]
        model.train()
        rng = np.random.default_rng([a.seed, epoch])
        order = rng.permutation(len(train_g))
        for i in range(0, len(order), a.batch_size):
            opt.zero_grad()
            pos_all, neg_all = [], []
            for j in order[i:i + a.batch_size]:
                g = train_g[j]
                h = model.encode(g["features"], g["adj_train_norm"])
                pool = g["neg_pool"]
                n_neg = len(g["train_pos"]) * a.neg_ratio
                neg_idx = pool[torch.as_tensor(rng.integers(0, len(pool), n_neg))]
                pos_all.append(L.decode(model, h, g["train_pos"]))
                neg_all.append(L.decode(model, h, neg_idx))
            loss = loss_fn(torch.cat(pos_all), torch.cat(neg_all))
            if not torch.isfinite(loss):
                status = "nan"
                break
            loss.backward()
            if a.grad_clip:
                for p in model.parameters():
                    torch.nn.utils.clip_grad_norm_(p, a.grad_clip)
            opt.step()
        if status != "ok":
            break
        sched.step()

        val_m, _ = L.evaluate(model, loss_fn, val_g, "val_pos", "val_neg")
        if any(not math.isfinite(val_m[k]) for k in ("roc_auc", "ap", "loss")):
            status = "nan"
            break
        curves.append({"epoch": epoch, "split": "val", **val_m, "lr": lr_now})
        tm, _ = L.evaluate(model, loss_fn, train_g, "train_pos", "train_eval_neg")
        curves.append({"epoch": epoch, "split": "train", **tm, "lr": lr_now})

        score = 0.5 * (val_m["roc_auc"] + val_m["ap"])
        if score > best:
            best, best_epoch, counter = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            counter += 1
            if counter >= a.patience and epoch > a.min_epochs:
                break

    result = {"model": "GCN", "manifold": "Euclidean", "dim": a.dim, "unit_ball": bool(a.unit_ball),
              "fold": a.fold, "seed": a.seed,
              "band": L.band_tag(cfg, a.band), "cohorts": list(a.cohorts), "status": status, "settings": s,
              "budget": {"epochs": a.epochs, "patience": a.patience, "min_epochs": a.min_epochs},
              "n_graphs": {"train": len(train_g), "val": len(val_g), "test": len(test_g)},
              "n_parameters": n_params, "epochs_run": epoch, "best_epoch": best_epoch,
              "stopped_early": epoch < a.epochs, "threads": torch.get_num_threads()}
    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, a.out / "best_model.pth")
        result["val"], vdf = L.evaluate(model, loss_fn, val_g, "val_pos", "val_neg")
        result["val_roc_sd_over_graphs"] = float(vdf["roc_auc"].std())
        result["train"], _ = L.evaluate(model, loss_fn, train_g, "train_pos", "train_eval_neg")
        if test_g:
            result["test"], _ = L.evaluate(model, loss_fn, test_g, "test_pos", "test_neg")
    result["minutes"] = round((time.time() - t0) / 60, 3)
    result["provenance"] = L.provenance()
    pd.DataFrame(curves).to_csv(a.out / "curves.csv", index=False)
    (a.out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    msg = f"[{result['band']} fold {a.fold} {'+'.join(a.cohorts)}] {status}  params {n_params}  best epoch {best_epoch}/{epoch}"
    if "val" in result:
        msg += f"  val AUC {result['val']['roc_auc']:.4f} AP {result['val']['ap']:.4f}"
    if "test" in result:
        msg += f"  test AUC {result['test']['roc_auc']:.4f}"
    print(msg + f"  ({result['minutes']} min)", flush=True)
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
