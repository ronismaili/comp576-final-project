"""Improvement experiments: train the Euclidean GCN on one fold of one band, with optional template node features.

This is a COPY-AND-EXTEND of train_fold.py (which is left untouched so the main results stay reproducible).
With the default `--feat identity` it runs the same protocol as train_fold.py, so it must reproduce the same numbers (experiment E0).
All train_fold.py options (--dim, --hidden-dim, --lr, ...) are accepted; the extra options are:

  --feat identity   one-hot region id (baseline)
  --feat template   row i of the group template: how often region i is linked to every other region across training subjects
  --feat both       [identity | template]  (180 input units)

Group template = fraction of TRAINING-subject graphs that contain each edge. Leakage control:
  * only training graphs enter the template (never the validation or test subjects of the fold);
  * a training graph gets a leave-subject-out template (all recordings of its own subject are removed), so its features
    do not contain its own edges; validation/test graphs use the full training template (they are not in it).
The template reference AUC (the template used directly as the link score) is stored in result.json for the same pairs.

Output (--out): result.json, curves.csv (git-ignored).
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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gcn_lib as L            # noqa: E402
import euclid_patch            # noqa: E402
import train_fold as TF        # noqa: E402


def parse_args(cfg: dict, argv=None):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--feat", choices=["identity", "template", "both"], default="identity")
    ap.add_argument("--prior", type=int, choices=[0, 1], default=0,
                    help="1 = add the logit of the group template inside the decoder (E4), with learned weight and bias")
    ap.add_argument("--tag", default="", help="free-text label stored in result.json")
    extra, rest = ap.parse_known_args(argv)
    a = TF.parse_args(cfg, rest)
    a.feat, a.tag, a.prior = extra.feat, extra.tag, extra.prior
    return a


def template_features(adj, man, train_rows):
    """Return (full template, function row -> template for that graph) built from `train_rows` only."""
    sk = man.set_index("row").subject_key
    rows = np.asarray(train_rows)
    A = adj[rows].astype(np.float64)                        # (n_train, 90, 90)
    total = A.sum(0)
    subj = sk.loc[rows].to_numpy()
    sums = {s: A[subj == s].sum(0) for s in np.unique(subj)}
    counts = {s: int((subj == s).sum()) for s in np.unique(subj)}
    full = total / len(rows)

    def for_graph(row):
        s = sk.loc[row]
        if s in sums:                                       # a training graph: leave its subject out
            return (total - sums[s]) / (len(rows) - counts[s])
        return full
    return full, for_graph


def make_features(kind: str, tmpl: np.ndarray):
    import torch
    n = tmpl.shape[0]
    t = torch.as_tensor(tmpl, dtype=torch.float32)
    eye = torch.eye(n, dtype=torch.float32)
    return {"identity": eye, "template": t, "both": torch.cat([eye, t], 1)}[kind]


def template_auc(graphs, tmpl_for, pos_key, neg_key):
    """Per-graph ROC-AUC of the template itself used as the link score (reference). Returns the list (one per graph)."""
    from sklearn.metrics import roc_auc_score
    out = []
    for g in graphs:
        t = tmpl_for(g["row"])
        p = t[g[pos_key][:, 0], g[pos_key][:, 1]]
        n = t[g[neg_key][:, 0], g[neg_key][:, 1]]
        out.append(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n]))
    return out


def build_model_feat(s: dict, n_nodes: int, feat_dim: int, dim: int, seed: int):
    """Same as gcn_lib.build_model (no unit ball) but with an arbitrary input width."""
    args = L.upstream_args(s, n_nodes, dim, seed)
    args.feat_dim = feat_dim
    L.add_fhnn_to_path()
    euclid_patch.patch_euclid_hidden_dim()
    euclid_patch.set_unit_ball(False)
    from models.base_models import LPModel
    model = LPModel(args)
    if int(s.get("learn_rt", 0)):
        model.dc = L.LearnedFermiDirac.build(s["r"], s["t"])
    return model, args


def template_logit(tmpl: np.ndarray, n_graphs: int):
    """Laplace-smoothed logit of the template (finite for edges seen in no / every training graph)."""
    import torch
    eps = 0.5 / max(n_graphs, 1)
    t = np.clip(tmpl, eps, 1 - eps)
    return torch.as_tensor(np.log(t / (1 - t)), dtype=torch.float32)


class Prior(torch.nn.Module):
    """E4 decoder prior: score = sigmoid(logit(Fermi-Dirac(d)) + w * logit(template) + b), w and b learned (w starts at 1)."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(1.0))
        self.b = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, p_fd, tl):
        p = p_fd.clamp(1e-6, 1 - 1e-6)
        return torch.sigmoid(torch.log(p / (1 - p)) + self.w * tl + self.b)


def decode_g(model, h, idx, g, prior):
    """Link probability for the pairs `idx` of graph `g`; with `prior` the template logit is added inside the logit."""
    p = L.decode(model, h, idx)
    return p if prior is None else prior(p, g["tlogit"][idx[:, 0], idx[:, 1]])


def evaluate_g(model, prior, loss_fn, graphs, pos_key, neg_key):
    """Same as gcn_lib.evaluate, but scores through `decode_g` (so the prior is included)."""
    import torch
    model.eval()
    rows = []
    with torch.no_grad():
        for g in graphs:
            h = model.encode(g["features"], g["adj_train_norm"])
            rows.append(L.pair_metrics(loss_fn, decode_g(model, h, g[pos_key], g, prior),
                                       decode_g(model, h, g[neg_key], g, prior)))
    df = pd.DataFrame(rows)
    return df.mean(numeric_only=True).to_dict(), df


def main(argv=None) -> int:
    cfg = L.load_config()
    a = parse_args(cfg, argv)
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

    full_t, tmpl_for = template_features(adj, man, fg.train)
    if a.feat != "identity":
        for g in train_g + val_g + test_g:
            g["features"] = make_features(a.feat, tmpl_for(g["row"]))
    feat_dim = train_g[0]["features"].shape[1]
    if a.prior:     # per-graph template logit (leave-subject-out for training graphs, full training template otherwise)
        for g in train_g + val_g + test_g:
            g["tlogit"] = template_logit(tmpl_for(g["row"]), len(fg.train))

    s = {k: getattr(a, k.replace("-", "_")) for k in ("lr", "dropout", "weight_decay", "margin", "r", "t", "grad_clip",
                                                       "lr_reduce_freq", "loss", "neg_ratio", "learn_rt", "hidden_dim", "act")}
    model, args = build_model_feat(s, adj.shape[1], feat_dim, a.dim, a.seed)
    if a.prior:
        model.prior = Prior()       # registered on the model: trained, saved and restored with it
    prior = model.prior if a.prior else None
    L.add_fhnn_to_path()
    from manifolds.base import ManifoldParameter
    from optim.radam import RiemannianAdam
    loss_fn = L.make_loss(a.loss, a.margin)
    n_params = int(sum(p.numel() for p in model.parameters()))
    no_decay = ("bias", "scale", "dc.", "prior.")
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
                pos_all.append(decode_g(model, h, g["train_pos"], g, prior))
                neg_all.append(decode_g(model, h, neg_idx, g, prior))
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

        val_m, _ = evaluate_g(model, prior, loss_fn, val_g, "val_pos", "val_neg")
        if any(not math.isfinite(val_m[k]) for k in ("roc_auc", "ap", "loss")):
            status = "nan"
            break
        curves.append({"epoch": epoch, "split": "val", **val_m, "lr": lr_now})
        tm, _ = evaluate_g(model, prior, loss_fn, train_g, "train_pos", "train_eval_neg")
        curves.append({"epoch": epoch, "split": "train", **tm, "lr": lr_now})

        score = 0.5 * (val_m["roc_auc"] + val_m["ap"])
        if score > best:
            best, best_epoch, counter = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            counter += 1
            if counter >= a.patience and epoch > a.min_epochs:
                break

    result = {"model": "GCN", "manifold": "Euclidean", "experiment": a.tag, "feat": a.feat, "prior": a.prior, "feat_dim": feat_dim,
              "dim": a.dim, "fold": a.fold, "seed": a.seed,
              "band": L.band_tag(cfg, a.band), "cohorts": list(a.cohorts), "status": status, "settings": s,
              "budget": {"epochs": a.epochs, "patience": a.patience, "min_epochs": a.min_epochs},
              "n_graphs": {"train": len(train_g), "val": len(val_g), "test": len(test_g)},
              "n_parameters": n_params, "epochs_run": epoch, "best_epoch": best_epoch,
              "stopped_early": epoch < a.epochs, "threads": torch.get_num_threads()}
    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, a.out / "best_model.pth")      # frozen encoder for Aim 2 (git-ignored)
        if prior is not None:
            result["prior_w"], result["prior_b"] = float(prior.w), float(prior.b)
        result["val"], vdf = evaluate_g(model, prior, loss_fn, val_g, "val_pos", "val_neg")
        result["val_roc_sd_over_graphs"] = float(vdf["roc_auc"].std())
        result["train"], _ = evaluate_g(model, prior, loss_fn, train_g, "train_pos", "train_eval_neg")
        result["template_ref_val_auc"] = float(np.mean(template_auc(val_g, tmpl_for, "val_pos", "val_neg")))
        if test_g:
            result["test"], tdf = evaluate_g(model, prior, loss_fn, test_g, "test_pos", "test_neg")
            t_auc = template_auc(test_g, tmpl_for, "test_pos", "test_neg")
            result["template_ref_test_auc"] = float(np.mean(t_auc))
            # per-graph test AUCs (no subject information: row index only) for paired comparisons later
            tdf.insert(0, "row", [g["row"] for g in test_g])
            tdf["template_auc"] = t_auc
            tdf[["row", "roc_auc", "ap", "template_auc"]].to_csv(a.out / "test_per_graph.csv", index=False)
    result["minutes"] = round((time.time() - t0) / 60, 3)
    result["provenance"] = L.provenance()
    pd.DataFrame(curves).to_csv(a.out / "curves.csv", index=False)
    (a.out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    msg = (f"[{a.tag or 'run'} {result['band']} fold {a.fold} feat={a.feat}] {status}  params {n_params}  "
           f"best epoch {best_epoch}/{epoch}")
    if "val" in result:
        msg += f"  val AUC {result['val']['roc_auc']:.4f} AP {result['val']['ap']:.4f}"
    if "test" in result:
        msg += f"  test AUC {result['test']['roc_auc']:.4f}  (template {result['template_ref_test_auc']:.4f})"
    print(msg + f"  ({result['minutes']} min)", flush=True)
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
