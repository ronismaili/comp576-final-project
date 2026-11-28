"""Aim 1 reference AUCs (no training): group template, common neighbours (CN), Adamic-Adar (AA).

Implements "Aim 1 hyperparameter sweep" -> "Reference AUCs (before the sweep)" in the implementation plan.
For each fold k, every reference scores the SAME pairs as the sweep objective: the stored validation edges
and fixed non-edges of the early-stopping validation subjects (src/fhnn_data.split_edges). AUC and AP are
averaged over graphs. Test pairs are not scored here (only after the S3 freeze).

  template  fraction of fold-k TRAINING subjects (validation subjects excluded) whose adj_train has edge (i, j);
            the visits of one subject are averaged first, so each subject counts once
  CN        number of shared neighbours of i and j in the graph's own adj_train
  AA        sum over shared neighbours z of 1 / log(deg z), in the graph's own adj_train

Usage:  conda run -n vci-fhnn python scripts/aim1_reference_auc.py
Output: results/aim1/reference_auc.csv  (reference x fold: val_roc_auc, val_ap, n_graphs) + a mean row
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fhnn_data import ROOT, band_path, fold_graphs, load_config, load_dataset, split_edges   # noqa: E402


def train_adj(adj: np.ndarray, row: int, ecfg: dict) -> np.ndarray:
    es = split_edges(adj[row], row, ecfg["val_prop"], ecfg["test_prop"], ecfg["split_seed"])
    a = np.zeros(adj.shape[1:], dtype=float)
    a[es.train_pos[:, 0], es.train_pos[:, 1]] = 1
    return a + a.T, es


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", default=None, help="alternative band (e.g. Theta); output goes to results/aim1/<band>/")
    band = ap.parse_args().band
    cfg = load_config()
    adj, man, spl = load_dataset(cfg, band)
    ecfg = cfg["edges"]
    rows = []
    for k in range(1, cfg["splits"]["n_folds"] + 1):
        fg = fold_graphs(man, spl, k)
        # group template from training subjects only (visits averaged within subject first)
        tr = man[man.row.isin(fg.train)]
        per_subject = [np.mean([train_adj(adj, r, ecfg)[0] for r in g.row], axis=0) for _, g in tr.groupby("subject_key")]
        template = np.mean(per_subject, axis=0)
        scores = {"template": [], "CN": [], "AA": []}
        for r in fg.val:
            a, es = train_adj(adj, r, ecfg)
            pairs = np.r_[es.val_pos, es.val_neg]
            y = np.r_[np.ones(len(es.val_pos)), np.zeros(len(es.val_neg))]
            deg = a.sum(1)
            inv_log = np.where(deg > 1, 1.0 / np.log(np.maximum(deg, 2)), 0.0)
            cn = (a @ a)[pairs[:, 0], pairs[:, 1]]
            aa = ((a * inv_log) @ a)[pairs[:, 0], pairs[:, 1]]
            tm = template[pairs[:, 0], pairs[:, 1]]
            for name, s in (("template", tm), ("CN", cn), ("AA", aa)):
                scores[name].append((roc_auc_score(y, s), average_precision_score(y, s)))
        for name, v in scores.items():
            v = np.array(v)
            rows.append({"reference": name, "fold": k, "val_roc_auc": v[:, 0].mean(), "val_ap": v[:, 1].mean(),
                         "n_graphs": len(v)})
    df = pd.DataFrame(rows)
    mean = df.groupby("reference", sort=False)[["val_roc_auc", "val_ap"]].mean().reset_index().assign(fold="mean")
    out = pd.concat([df, mean], ignore_index=True)
    path = band_path(ROOT / "results" / "aim1", cfg, band) / "reference_auc.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(out.round(4).to_string(index=False))
    print(f"\nWrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
