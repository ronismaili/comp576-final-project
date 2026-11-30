"""Shared pieces of the Euclidean GCN arm: model construction, loss, metrics, provenance.

The loss, the per-graph metrics and `evaluate` are copies of the FHNN harness functions
(VCI_FHNN/scripts/aim1_train_fold.py), so both arms score identical pairs in an identical way.
`test_equivalence.py` checks that the copies give the same numbers as the originals.

Data helpers (folds, edge splits, graph builder) are IMPORTED from VCI_FHNN/src/fhnn_data.py, not copied:
that guarantees the same subjects, the same held-out edges and the same fixed non-edges.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
VCI_FHNN = REPO / "VCI_FHNN"
for p in (str(VCI_FHNN), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.fhnn_data import (add_fhnn_to_path, band_tag, build_graph, fold_graphs,   # noqa: E402,F401
                           load_config, load_dataset)
import euclid_patch   # noqa: E402


# ----------------------------------------------------------------------------- model
def upstream_args(s: dict, n_nodes: int, dim: int, seed: int):
    """The argument namespace the original LPModel expects, built with the original config parser."""
    add_fhnn_to_path()
    from config import parser   # fhnn_vci_public/config.py
    args = parser.parse_args([
        "--task", "lp", "--dataset", "vci", "--model", "GCN", "--manifold", "Euclidean",
        "--dim", str(dim), "--num-layers", "2", "--act", str(s["act"]),
        "--bias", "1", "--dropout", str(s["dropout"]), "--weight-decay", str(s["weight_decay"]),
        "--lr", str(s["lr"]), "--margin", str(s["margin"]), "--r", str(s["r"]), "--t", str(s["t"]),
        "--use-att", "0", "--cuda", "-1", "--seed", str(seed), "--c", "1.0",
    ])
    args.device = "cpu"
    args.n_nodes, args.feat_dim = n_nodes, n_nodes
    args.nb_edges = args.nb_false_edges = 0
    args.use_margin_loss = True
    args.use_batch_learning = True
    args.hidden_dim = int(s["hidden_dim"])
    return args


class LearnedFermiDirac:
    """Fermi-Dirac decoder with learned r and t (t kept positive via softplus). Same as the FHNN harness."""

    @staticmethod
    def build(r0: float, t0: float):
        import torch
        import torch.nn as nn

        class _FD(nn.Module):
            def __init__(self):
                super().__init__()
                self.r = nn.Parameter(torch.tensor(float(r0)))
                self.t_raw = nn.Parameter(torch.tensor(math.log(math.expm1(t0))))

            def forward(self, dist):
                t = nn.functional.softplus(self.t_raw)
                return 1.0 / (torch.exp(((dist - self.r) / t).clamp_max(50.0)) + 1.0)

        return _FD()


def build_model(s: dict, n_nodes: int, dim: int, seed: int, unit_ball: bool = True):
    """Original LPModel with the Euclidean GCN encoder, hidden layer = s['hidden_dim'] (size-matched).

    unit_ball=True keeps the upstream decoder behaviour (embeddings rescaled into the unit ball, in place, before
    the distance is computed). unit_ball=False removes it (unconstrained Euclidean embeddings).
    """
    args = upstream_args(s, n_nodes, dim, seed)
    add_fhnn_to_path()
    euclid_patch.patch_euclid_hidden_dim()
    if not unit_ball:
        euclid_patch.disable_unit_ball()
    from models.base_models import LPModel
    model = LPModel(args)
    if int(s.get("learn_rt", 0)):
        model.dc = LearnedFermiDirac.build(s["r"], s["t"])
    return model, args


# ----------------------------------------------------------------------------- loss and metrics (copies)
def make_loss(kind: str, margin: float):
    import torch
    import torch.nn.functional as F

    def loss_fn(pos, neg):
        if kind == "bce":
            eps = 1e-7
            return F.binary_cross_entropy(pos.clamp(eps, 1 - eps), torch.ones_like(pos)) + \
                F.binary_cross_entropy(neg.clamp(eps, 1 - eps), torch.zeros_like(neg))
        ratio = len(neg) // len(pos)
        preds = torch.stack([pos.repeat_interleave(ratio), neg], dim=-1)
        return F.relu(margin - preds[..., 0:1] + preds).mean()
    return loss_fn


def pair_metrics(loss_fn, pos, neg):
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


# ----------------------------------------------------------------------------- provenance
def _git_head(path: Path) -> str:
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "unknown"
    except Exception:   # noqa: BLE001
        return "unknown"


def provenance() -> dict:
    """What produced a result: the code versions, the package versions and the data fingerprint (no patient data)."""
    import hashlib
    import importlib.metadata as md
    import torch
    interim = VCI_FHNN / "data" / "interim"
    fp = {}
    for name in ("manifest.csv", "splits.csv"):
        f = interim / name
        fp[name] = hashlib.sha256(f.read_bytes()).hexdigest()[:16] if f.exists() else "missing"
    return {
        "repo_commit": _git_head(REPO),
        "fhnn_upstream_commit": _git_head(VCI_FHNN / "fhnn_vci_public"),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "packages": {n: md.version(n) for n in ("numpy", "scipy", "pandas", "scikit-learn", "geoopt")},
        "data_fingerprint_sha256_16": fp,
    }
