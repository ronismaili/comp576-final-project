"""Aim 2, step 1: embed the FULL visit-1 graph of every Aim 2 subject with each frozen fold encoder.

Implements "Aim 2: MoCA classification -> Method 1" of the implementation plan.
For each fold k (1-5), encoder k = logs/fhnn/fold{k}/best_model.pth (the frozen cfg36 Stage A model).
Every Aim 2 subject (71 VCI subjects with a visit-1 recording and a 1-month MoCA) is encoded with encoder k,
so the training and test subjects of fold k share one frame. Aim 2 uses the whole graph: the encoder input
has all 200 edges (no edge is hidden, unlike Aim 1).

Features for each fold k (Lorentz model, curvature -1):
  Z        (71, 90, 3)    points on the hyperboloid
  radii    (71, 90)       geodesic distance of each region from the origin (dist0)
  tangent  (71, 180)      logmap0(Z)[..., 1:], flattened (region-major)
  D        (71, 71)       product distance: sum over regions of the geodesic distance d(z_s,i , z_t,i)
No label is read. The encoders never saw a label.

Checks: hyperboloid constraint |<x,x>_L + 1| <= 1e-3; finite values; D symmetric with a zero diagonal;
the fold-k test subjects were not training or validation subjects of encoder k.

Usage:  conda run -n vci-fhnn python scripts/aim2_embed.py [--band Alpha] [--threads 3]
Output:
  data/interim/aim2_embeddings_<band>.npz   LOCAL ONLY (subject keys): subject_key, row, site, fold,
                                            in_encoder_train (5 x 71), Z, radii, tangent, D (first axis = encoder fold)
  results/aim2/aim2_embed_summary.json      aggregate checks only (no subject key)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from src.fhnn_data import (INTERIM, ROOT, add_fhnn_to_path, band_path, band_tag, fold_graphs, load_config,   # noqa: E402
                           load_dataset)
from aim1_eval import load_model   # noqa: E402

CONSTRAINT_TOL = 1e-3


def full_graph_input(adj_row: np.ndarray):
    """Encoder input from ALL edges of one graph (Aim 2 embeds the whole graph)."""
    import scipy.sparse as sp
    add_fhnn_to_path()
    from utils.data_utils import process
    n = adj_row.shape[0]
    a = sp.csr_matrix(np.triu(adj_row, 1).astype(float))
    a = a + a.T
    adj_norm, feats = process(a, np.eye(n), 1, 1)
    return feats, adj_norm


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--band", default=None)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)

    cfg = load_config()
    tag = band_tag(cfg, a.band)
    adj, man, spl = load_dataset(cfg, a.band)
    n_folds = cfg["splits"]["n_folds"]

    subj = spl[spl.in_aim2 == 1][["subject_key", "site", "fold"]]
    v1 = man[(man.cohort == "VCI") & (man.session == 1)][["subject_key", "row"]]
    L = subj.merge(v1, on="subject_key", how="left").sort_values(["site", "subject_key"]).reset_index(drop=True)
    assert L.row.notna().all() and L.subject_key.is_unique, "every Aim 2 subject needs exactly one visit-1 recording"
    L["row"] = L.row.astype(int)
    n, R = len(L), adj.shape[1]
    inputs = [full_graph_input(adj[r]) for r in L.row]
    n_edges = [int(np.triu(adj[r], 1).sum()) for r in L.row]

    Z = np.zeros((n_folds, n, R, 3), np.float32)
    radii = np.zeros((n_folds, n, R), np.float32)
    tangent = np.zeros((n_folds, n, R * 2), np.float32)
    D = np.zeros((n_folds, n, n), np.float32)
    in_train = np.zeros((n_folds, n), bool)
    summary = {"band": tag, "n_subjects": n, "n_regions": R, "edges_per_graph": sorted(set(n_edges)), "folds": []}

    for k in range(1, n_folds + 1):
        model, res = load_model(band_path(ROOT / "logs" / "fhnn", cfg, a.band) / f"fold{k}", cfg, R)
        man_ = model.manifold
        fg = fold_graphs(man, spl, k)
        enc_rows = set(fg.train) | set(fg.val)
        in_train[k - 1] = L.row.isin(fg.train).values
        test_mask = (L.fold == k).values
        assert not L.row[test_mask].isin(enc_rows).any(), f"fold {k}: a test subject was seen by encoder {k}"
        with torch.no_grad():
            zs = torch.stack([model.encode(f, ad) for f, ad in inputs])                 # (n, R, 3)
            q = -zs[..., 0] ** 2 + (zs[..., 1:] ** 2).sum(-1)
            err = float((q + 1).abs().max())
            rad = man_.dist0(zs)                                                          # (n, R)
            tan = man_.logmap0(zs)[..., 1:].reshape(n, -1)                                # (n, 2R)
            dd = torch.stack([man_.dist(zs[s].unsqueeze(0), zs).sum(-1) for s in range(n)])   # (n, n)
        Zk, rk, tk, Dk = zs.numpy(), rad.numpy(), tan.numpy(), dd.numpy()
        Dk = 0.5 * (Dk + Dk.T)
        np.fill_diagonal(Dk, 0.0)
        assert np.isfinite(Zk).all() and np.isfinite(Dk).all(), f"fold {k}: non-finite embedding"
        assert err <= CONSTRAINT_TOL, f"fold {k}: constraint error {err:.2e}"
        Z[k - 1], radii[k - 1], tangent[k - 1], D[k - 1] = Zk, rk, tk, Dk
        off = Dk[~np.eye(n, dtype=bool)]
        summary["folds"].append({
            "fold": k, "encoder_status": res["status"], "constraint_max_error": err,
            "n_test_subjects": int(test_mask.sum()), "n_in_encoder_train": int(in_train[k - 1].sum()),
            "n_in_encoder_val": int(L.row.isin(fg.val).sum()),
            "radius_mean": float(rk.mean()), "radius_sd_over_regions": float(rk.mean(0).std()),
            "radius_min": float(rk.min()), "radius_max": float(rk.max()),
            "radius_mean_encoder_train_subjects": float(rk[in_train[k - 1]].mean()),
            "radius_mean_test_subjects": float(rk[test_mask].mean()),
            "D_median": float(np.median(off)), "D_min_offdiag": float(off.min()), "D_max": float(off.max()),
            "tangent_abs_max": float(np.abs(tk).max())})
        print(f"fold {k}: constraint {err:.1e}  radius mean {rk.mean():.3f} (range {rk.min():.3f}-{rk.max():.3f})  "
              f"D median {np.median(off):.2f}  train/test radius {rk[in_train[k-1]].mean():.3f}/{rk[test_mask].mean():.3f}",
              flush=True)

    # stability of the region radius profile across the 5 encoders (aggregate only)
    prof = radii.mean(1)                                                    # (folds, R)
    cc = np.corrcoef(prof)
    summary["radius_profile_corr_between_encoders"] = {"min": float(cc[np.triu_indices(n_folds, 1)].min()),
                                                       "mean": float(cc[np.triu_indices(n_folds, 1)].mean())}
    out = INTERIM / f"aim2_embeddings_{tag}.npz"
    np.savez_compressed(out, subject_key=L.subject_key.values, row=L.row.values, site=L.site.values,
                        fold=L.fold.values, in_encoder_train=in_train, Z=Z, radii=radii, tangent=tangent, D=D)
    res_dir = band_path(ROOT / "results" / "aim2", cfg, a.band)
    res_dir.mkdir(parents=True, exist_ok=True)
    sp = res_dir / "aim2_embed_summary.json"
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nradius profile correlation between encoders: min {summary['radius_profile_corr_between_encoders']['min']:.3f}, "
          f"mean {summary['radius_profile_corr_between_encoders']['mean']:.3f}")
    print(f"shapes: Z {Z.shape}, radii {radii.shape}, tangent {tangent.shape}, D {D.shape}")
    print(f"wrote {out} (local only) and {sp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
