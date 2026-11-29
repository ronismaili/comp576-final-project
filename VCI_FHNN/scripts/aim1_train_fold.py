"""Aim 1: train FHNN (HyboNet, Lorentz) on one subject-level fold with the corrected training loop.

Uses the ORIGINAL model classes from fhnn_vci_public/ (LPModel, RiemannianAdam, process) without
modifying that repository. The training loop is rewritten here and applies the code-audit fixes
(deep_learning_wiki/wiki/final-project/final-project-implementation-plan.md, "Code audit"):

  fix 4   per-subject top-5% graphs from step0 (adj_top5_<band>.npy)
  fix 5   subject-level folds from data/interim/splits.csv (no random split over recordings)
  fix 6   margin from the config (must be < 1)
  fix 7   gradient clipping in every batch; the LR scheduler steps once per epoch
  fix 8   the best-epoch weights are kept and saved (not the last epoch)
  fix 11  early stopping scores each validation graph's HELD-OUT val edges (hidden from the encoder input)
  fix 12  validation non-edges are stored and fixed (not resampled at every evaluation)
  fix 14  --hidden-dim sets every hidden width (the original hard-codes 24 and replaces only the last one)
  fix 15  --loss {margin,bce}, --neg-ratio, --learn-rt (learned Fermi-Dirac r and t)

Early stopping keeps the original criterion: mean of validation ROC-AUC and AP (LPModel.has_improved).
Test edges are scored only with --with-test (Stage A onward, after the sweep freeze); test metrics never
change the training or the best epoch.

Usage (from anywhere):
    conda run -n vci-fhnn python scripts/aim1_train_fold.py --fold 1 --out logs/fhnn/dry_run/fold1
Output in --out:
    result.json     settings, graph counts, best epoch, validation (and test) metrics, constraint error, status
    curves.csv      epoch, split (train/val/test), loss, accuracy, precision_05, ap, roc_auc, lr
    curves.png      2 x 2 learning curves (scripts/plot_curves.py)
    best_model.pth  best-epoch state_dict
    args.json       the argument namespace passed to LPModel
Exit code 0 only when status == "ok".
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fhnn_data import (ROOT, add_fhnn_to_path, band_tag, build_graph, fold_graphs,   # noqa: E402
                           load_config, load_dataset, tuned_block)

CONSTRAINT_TOL = 1e-3     # |<x,x>_L + 1|; float32 gives ~1e-4 for points at radius ~3 (dry run: 9e-5)


def to_none(x):
    return None if x is None or str(x).lower() == "none" else x


# ----------------------------------------------------------------------------- arguments
def parse_args(cfg: dict, argv=None) -> argparse.Namespace:
    # read --band first: the defaults come from the frozen winner of THIS band
    # (fhnn_tuned for the primary band, fhnn_tuned_<band> for an alternative band)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--band", default=None)
    band = pre.parse_known_args(argv)[0].band
    f = dict(cfg["fhnn"])
    f.update(tuned_block(cfg, band))                          # the sweep winner of this band, once frozen
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True, help="run directory (relative paths: from VCI_FHNN/)")
    ap.add_argument("--band", default=None, help="override the config band (e.g. Theta)")
    ap.add_argument("--seed", type=int, default=f.get("seeds", [0])[0])
    # swept settings (defaults = config fhnn block, overridden by fhnn_tuned / fhnn_tuned_<band>)
    ap.add_argument("--lr", type=float, default=f["lr"])
    ap.add_argument("--dropout", type=float, default=f["dropout"])
    ap.add_argument("--weight-decay", type=float, default=f["weight_decay"])
    ap.add_argument("--margin", type=float, default=f["margin"])
    ap.add_argument("--r", type=float, default=f.get("r", 2.0))
    ap.add_argument("--t", type=float, default=f.get("t", 1.0))
    ap.add_argument("--grad-clip", type=float, default=f["grad_clip"])
    to_freq = lambda x: None if to_none(x) is None else int(float(x))   # noqa: E731
    ap.add_argument("--lr-reduce-freq", type=to_freq, default=to_freq(f.get("lr_reduce_freq")),
                    help="StepLR period in epochs (gamma 0.5); None = constant")
    ap.add_argument("--use-att", type=int, default=f.get("use_att", 0))
    ap.add_argument("--loss", choices=["margin", "bce"], default=f.get("loss", "margin"))
    ap.add_argument("--neg-ratio", type=int, default=int(f.get("neg_ratio", 1)))
    ap.add_argument("--learn-rt", type=int, default=int(f.get("learn_rt", 0)))
    ap.add_argument("--hidden-dim", type=int, default=int(f.get("hidden_dim", 24)))
    ap.add_argument("--act", default=str(f.get("act", "None")), help="None or a torch.nn.functional name (relu)")
    # budget
    ap.add_argument("--epochs", type=int, default=f["epochs"])
    ap.add_argument("--patience", type=int, default=f["patience"])
    ap.add_argument("--min-epochs", type=int, default=f["min_epochs"])
    # run options
    ap.add_argument("--with-test", "--log-test-curve", dest="with_test", action="store_true",
                    help="also score test edges (only after the sweep freeze)")
    ap.add_argument("--train-eval-every", type=int, default=1, help="epochs between train-curve evaluations (0 = never)")
    ap.add_argument("--max-train-graphs", type=int, default=None, help="dry run: use only the first N training graphs")
    ap.add_argument("--overfit", type=int, default=None,
                    help="sanity check: train on N graphs and report their TRAIN-edge AUC (no early stopping)")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--no-plot", action="store_true", help="do not write curves.png")
    a = ap.parse_args(argv)
    if a.loss == "margin" and not a.margin < 1:
        ap.error("--margin must be < 1 (differences of probabilities never exceed 1)")
    if a.use_att:
        ap.error("--use-att 1 is broken in fhnn_vci_public (LorentzAgg has no 'att' module); use 0")
    if a.neg_ratio < 1:
        ap.error("--neg-ratio must be >= 1")
    if not a.out.is_absolute():
        a.out = ROOT / a.out
    a.fhnn = f
    return a


def fhnn_namespace(a: argparse.Namespace, n_nodes: int):
    """Build the argument namespace the original LPModel expects, via the original config parser."""
    add_fhnn_to_path()
    from config import parser                                 # fhnn_vci_public/config.py
    f = a.fhnn
    args = parser.parse_args([
        "--task", "lp", "--dataset", "vci", "--model", f["model"], "--manifold", f["manifold"],
        "--dim", str(f["dim"]), "--num-layers", str(f["num_layers"]), "--act", str(a.act),
        "--bias", str(f["bias"]), "--dropout", str(a.dropout), "--weight-decay", str(a.weight_decay),
        "--lr", str(a.lr), "--margin", str(a.margin), "--r", str(a.r), "--t", str(a.t),
        "--use-att", str(a.use_att), "--cuda", "-1", "--seed", str(a.seed), "--c", "1.0",
    ])
    args.device = "cpu"
    args.n_nodes, args.feat_dim = n_nodes, n_nodes
    args.nb_edges = args.nb_false_edges = 0                    # stored by LPModel, not used here
    args.use_margin_loss = True
    args.use_batch_learning = True
    args.hidden_dim = a.hidden_dim
    return args


def patch_hidden_dim() -> None:
    """Fix 14: every hidden layer gets args.hidden_dim (original: hard-coded 24, only the last one replaced)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import layers.hyp_layers as hl

    def get_dim_act_curv(args):
        act = (lambda x: x) if not args.act else getattr(F, args.act)
        acts = [act] * (args.num_layers - 1)
        dims = [args.feat_dim] + [args.hidden_dim] * (args.num_layers - 1)
        if args.task in ["lp", "rec"]:
            dims += [args.dim]
            acts += [act]
            n_curv = args.num_layers
        else:
            n_curv = args.num_layers - 1
        if args.c is None:
            curvatures = [nn.Parameter(torch.Tensor([1.0])) for _ in range(n_curv)]
        else:
            curvatures = [torch.tensor([args.c]) for _ in range(n_curv)]
        return dims, acts, curvatures

    hl.get_dim_act_curv = get_dim_act_curv


class LearnedFermiDirac:
    """Fix 15 (--learn-rt 1): Fermi-Dirac decoder with learned r and t (t kept positive via softplus)."""

    @staticmethod
    def build(r0: float, t0: float):
        import torch
        import torch.nn as nn

        class _FD(nn.Module):
            def __init__(self):
                super().__init__()
                self.r = nn.Parameter(torch.tensor(float(r0)))
                self.t_raw = nn.Parameter(torch.tensor(math.log(math.expm1(t0))))   # softplus^-1(t0)

            def forward(self, dist):
                t = nn.functional.softplus(self.t_raw)
                return 1.0 / (torch.exp(((dist - self.r) / t).clamp_max(50.0)) + 1.0)

        return _FD()


# ----------------------------------------------------------------------------- loss and metrics
def make_loss(kind: str, margin: float):
    import torch
    import torch.nn.functional as F

    def loss_fn(pos, neg):
        """pos: (n,), neg: (n * ratio,), negatives grouped per positive."""
        if kind == "bce":
            eps = 1e-7
            return F.binary_cross_entropy(pos.clamp(eps, 1 - eps), torch.ones_like(pos)) + \
                F.binary_cross_entropy(neg.clamp(eps, 1 - eps), torch.zeros_like(neg))
        ratio = len(neg) // len(pos)
        preds = torch.stack([pos.repeat_interleave(ratio), neg], dim=-1)
        return F.relu(margin - preds[..., 0:1] + preds).mean()    # = original MarginLoss (column 0 adds margin/2)
    return loss_fn


def pair_metrics(loss_fn, pos, neg):
    """Metrics for one graph from edge / non-edge probabilities (equal counts)."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    loss = float(loss_fn(pos, neg))
    p, n = pos.detach().cpu().numpy(), neg.detach().cpu().numpy()
    y = np.r_[np.ones(len(p)), np.zeros(len(n))]
    s = np.r_[p, n]
    tp, fp = int((p >= 0.5).sum()), int((n >= 0.5).sum())
    return {"loss": loss, "accuracy": float(((p >= 0.5).sum() + (n < 0.5).sum()) / len(s)),
            "precision_05": float(tp / (tp + fp)) if tp + fp else float("nan"),
            "ap": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s))}


def decode(model, h, idx):
    out = model.decode(h, idx)
    return out[:, 0] if out.dim() > 1 else out


def evaluate(model, loss_fn, graphs, pos_key, neg_key):
    """Mean over graphs (each graph counts once) of the per-graph metrics, plus the per-graph table."""
    import torch
    model.eval()
    rows = []
    with torch.no_grad():
        for g in graphs:
            h = model.encode(g["features"], g["adj_train_norm"])
            rows.append(pair_metrics(loss_fn, decode(model, h, g[pos_key]), decode(model, h, g[neg_key])))
    df = pd.DataFrame(rows)
    return df.mean(numeric_only=True).to_dict(), df


def lorentz_error(model, graphs) -> float:
    """Largest |<x,x>_L + 1| over the embeddings (points must stay on the hyperboloid, k = 1)."""
    import torch
    model.eval()
    worst = 0.0
    with torch.no_grad():
        for g in graphs:
            h = model.encode(g["features"], g["adj_train_norm"])
            q = -h[:, 0] ** 2 + (h[:, 1:] ** 2).sum(-1)
            worst = max(worst, float((q + 1).abs().max()))
    return worst


# ----------------------------------------------------------------------------- main
def main() -> int:
    cfg = load_config()
    a = parse_args(cfg)
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    n_threads = torch.get_num_threads()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    adj, man, spl = load_dataset(cfg, a.band)
    fg = fold_graphs(man, spl, a.fold)
    train_rows = fg.train[: a.max_train_graphs] if a.max_train_graphs else fg.train
    if a.overfit:
        train_rows, fg.val = fg.train[: a.overfit], fg.train[: a.overfit]
    build = lambda rows: [build_graph(adj, r, cfg["edges"]) for r in rows]   # noqa: E731
    train_g, val_g = build(train_rows), build(fg.val)
    test_g = build(fg.test) if a.with_test else []

    args = fhnn_namespace(a, adj.shape[1])
    add_fhnn_to_path()
    patch_hidden_dim()
    from manifolds.base import ManifoldParameter
    from models.base_models import LPModel
    from optim.radam import RiemannianAdam
    model = LPModel(args)
    if a.learn_rt:
        model.dc = LearnedFermiDirac.build(a.r, a.t)
    loss_fn = make_loss(a.loss, a.margin)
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
    val_key = ("train_pos", "train_eval_neg") if a.overfit else ("val_pos", "val_neg")
    epoch = 0
    for epoch in range(1, a.epochs + 1):
        lr_now = opt.param_groups[0]["lr"]
        # ---- train (fix 7: clip every batch; scheduler once per epoch)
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
                pos_all.append(decode(model, h, g["train_pos"]))
                neg_all.append(decode(model, h, neg_idx))
            loss = loss_fn(torch.cat(pos_all), torch.cat(neg_all))
            if not torch.isfinite(loss):
                status = "nan"
                break
            loss.backward()
            if a.grad_clip:
                for p in model.parameters():                  # per parameter, as in the original non-batch path
                    torch.nn.utils.clip_grad_norm_(p, a.grad_clip)
            opt.step()
        if status != "ok":
            break
        sched.step()

        # ---- evaluate (fixes 11, 12: held-out val edges, fixed non-edges)
        val_m, _ = evaluate(model, loss_fn, val_g, *val_key)
        if any(not math.isfinite(val_m[k]) for k in ("roc_auc", "ap", "loss")):
            status = "nan"
            break
        curves.append({"epoch": epoch, "split": "val", **val_m, "lr": lr_now})
        if a.train_eval_every and epoch % a.train_eval_every == 0:
            tm, _ = evaluate(model, loss_fn, train_g, "train_pos", "train_eval_neg")
            curves.append({"epoch": epoch, "split": "train", **tm, "lr": lr_now})
        if test_g:                                            # display only; never used for any choice
            te, _ = evaluate(model, loss_fn, test_g, "test_pos", "test_neg")
            curves.append({"epoch": epoch, "split": "test", **te, "lr": lr_now})

        # ---- early stopping (fix 8: keep the best-epoch weights)
        score = 0.5 * (val_m["roc_auc"] + val_m["ap"])
        if score > best:
            best, best_epoch, counter = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            counter += 1
            if not a.overfit and counter >= a.patience and epoch > a.min_epochs:
                break

    settings = {k: getattr(a, k) for k in ("lr", "dropout", "weight_decay", "margin", "r", "t", "grad_clip",
                                           "lr_reduce_freq", "loss", "neg_ratio", "learn_rt", "hidden_dim", "act")}
    result = {"fold": a.fold, "seed": a.seed, "band": band_tag(cfg, a.band), "status": status,
              "settings": settings,
              "budget": {"epochs": a.epochs, "patience": a.patience, "min_epochs": a.min_epochs},
              "n_graphs": {"train": len(train_g), "val": len(val_g), "test": len(test_g)},
              "n_parameters": n_params, "epochs_run": epoch, "best_epoch": best_epoch,
              "stopped_early": epoch < a.epochs, "overfit": a.overfit, "threads": n_threads}
    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, a.out / "best_model.pth")
        v, vdf = evaluate(model, loss_fn, val_g, *val_key)
        result["val"] = v
        result["val_roc_sd_over_graphs"] = float(vdf["roc_auc"].std())
        err = lorentz_error(model, val_g)
        result["lorentz_constraint_max_error"] = err
        if status == "ok" and not err <= CONSTRAINT_TOL:
            status = result["status"] = "failed_constraint"
        if test_g:
            result["test"], _ = evaluate(model, loss_fn, test_g, "test_pos", "test_neg")
        if a.learn_rt:
            result["learned_r"] = float(model.dc.r)
            result["learned_t"] = float(torch.nn.functional.softplus(model.dc.t_raw))
    result["minutes"] = round((time.time() - t0) / 60, 3)

    pd.DataFrame(curves).to_csv(a.out / "curves.csv", index=False)
    (a.out / "args.json").write_text(json.dumps({k: v for k, v in vars(args).items()
                                                 if isinstance(v, (int, float, str, bool, type(None)))}, indent=2))
    if curves and not a.no_plot:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from plot_curves import plot_run
            plot_run(a.out, res=result)
        except Exception as e:                                # a plot problem never fails the run
            result["plot_error"] = repr(e)
    tmp = a.out / "result.json.tmp"                           # write-then-rename: run_sweep sees only whole files
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(tmp, a.out / "result.json")
    print(json.dumps({k: result.get(k) for k in ("status", "best_epoch", "epochs_run", "val", "minutes")}, indent=1))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
