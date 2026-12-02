"""Aim 2, step 1 (Euclidean GCN): embed the FULL visit-1 graph of every Aim 2 subject with each frozen fold encoder.

The same procedure as VCI_FHNN/scripts/aim2_embed.py (imported and used unchanged for the subject list and the encoder
input), with the Euclidean GCN encoders of Aim 1 instead of the FHNN encoders:
  encoder k = euclidean_gcn/runs/gcn_matrix/h<hidden>/seed<seed>/<band>/VCI+MCI/fold<k>/best_model.pth
  (trained on VCI+MCI graphs, no unit-ball clipping, the same folds as the FHNN encoders).
Every Aim 2 subject (71 VCI subjects with a visit-1 recording and a 1-month MoCA) is encoded with encoder k, so the training
and test subjects of fold k share one frame. Aim 2 uses the whole graph (all 200 edges, none hidden). No label is read.

Features for fold k (the Euclidean analogue of the FHNN's hyperbolic features; embedding dimension 3):
  Z        (n, 90, 3)    region embeddings
  radii    (n, 90)       Euclidean norm of each region embedding (analogue of the distance from the origin)
  tangent  (n, 270)      the coordinates, flattened region-major (the log map at the origin is the identity in R^3)
  D        (n, n)        product distance: sum over regions of the Euclidean distance between two subjects' embeddings
Note: the FHNN's tangent features have 2 free coordinates per region (3 ambient coordinates on the hyperboloid); the GCN
has 3 free coordinates per region, so its tangent vector has 270 entries, not 180.

Usage (repo root):  euclidean_gcn\\.venv\\Scripts\\python.exe euclidean_gcn\\scripts\\aim2_embed_gcn.py --band Alpha --hidden 128 --seed 0
Output: euclidean_gcn/runs/aim2/emb_<band>_h<hidden>_seed<seed>.npz  (git-ignored, subject keys inside)
        euclidean_gcn/results/aim2_embed_summary_<band>_h<hidden>_seed<seed>.json  (aggregate checks only)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gcn_lib as L   # noqa: E402
import torch   # noqa: E402

L.add_fhnn_to_path()
sys.path.insert(0, str(HERE.parents[1] / "VCI_FHNN" / "scripts"))
from aim2_embed import full_graph_input   # noqa: E402  (the FHNN arm's encoder input for a whole graph, unchanged)

ROOT = HERE.parent
RUNS, RES = ROOT / "runs", ROOT / "results"


def load_gcn(run_dir: Path, n_nodes: int):
    r = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert r["status"] == "ok" and not r["unit_ball"] and r["cohorts"] == ["VCI", "MCI"]
    model, _ = L.build_model(r["settings"], n_nodes, r["dim"], r["seed"], unit_ball=False)
    model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location="cpu", weights_only=True))
    model.eval()
    return model, r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--band", default="Alpha")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    cfg = L.load_config()
    tag = L.band_tag(cfg, a.band)
    adj, man, spl = L.load_dataset(cfg, a.band)
    n_folds, R = cfg["splits"]["n_folds"], adj.shape[1]

    subj = spl[spl.in_aim2 == 1][["subject_key", "site", "fold"]]
    v1 = man[(man.cohort == "VCI") & (man.session == 1)][["subject_key", "row"]]
    S = subj.merge(v1, on="subject_key", how="left").sort_values(["site", "subject_key"]).reset_index(drop=True)
    assert S.row.notna().all() and S.subject_key.is_unique, "every Aim 2 subject needs exactly one visit-1 recording"
    S["row"] = S.row.astype(int)
    n = len(S)
    inputs = [full_graph_input(adj[r]) for r in S.row]
    n_edges = sorted({int(np.triu(adj[r], 1).sum()) for r in S.row})

    Z = np.zeros((n_folds, n, R, 3), np.float32)
    radii = np.zeros((n_folds, n, R), np.float32)
    tangent = np.zeros((n_folds, n, R * 3), np.float32)
    D = np.zeros((n_folds, n, n), np.float32)
    in_train = np.zeros((n_folds, n), bool)
    summary = {"band": tag, "hidden": a.hidden, "seed": a.seed, "n_subjects": n, "n_regions": R,
               "edges_per_graph": n_edges, "folds": []}

    for k in range(1, n_folds + 1):
        d = RUNS / "gcn_matrix" / f"h{a.hidden}" / f"seed{a.seed}" / a.band.lower() / "VCI+MCI" / f"fold{k}"
        model, res = load_gcn(d, R)
        fg = L.fold_graphs(man, spl, k)
        enc_rows = set(fg.train) | set(fg.val)
        in_train[k - 1] = S.row.isin(fg.train).values
        test_mask = (S.fold == k).values
        assert not S.row[test_mask].isin(enc_rows).any(), f"fold {k}: a test subject was seen by encoder {k}"
        with torch.no_grad():
            zs = torch.stack([model.encode(f, ad) for f, ad in inputs]).double()          # (n, R, 3)
            dd = torch.stack([(zs[s].unsqueeze(0) - zs).norm(dim=-1).sum(-1) for s in range(n)])   # (n, n)
        zk, dk = zs.float().numpy(), dd.float().numpy()
        dk = 0.5 * (dk + dk.T)
        np.fill_diagonal(dk, 0.0)
        assert zk.shape == (n, R, 3), zk.shape
        assert np.isfinite(zk).all() and np.isfinite(dk).all(), f"fold {k}: non-finite embedding"
        Z[k - 1], radii[k - 1], tangent[k - 1], D[k - 1] = zk, np.linalg.norm(zk, axis=-1), zk.reshape(n, -1), dk
        off = dk[~np.eye(n, dtype=bool)]
        rk = radii[k - 1]
        summary["folds"].append({
            "fold": k, "encoder_status": res["status"], "n_test_subjects": int(test_mask.sum()),
            "n_in_encoder_train": int(in_train[k - 1].sum()), "n_in_encoder_val": int(S.row.isin(fg.val).sum()),
            "radius_mean": float(rk.mean()), "radius_sd_over_regions": float(rk.mean(0).std()),
            "radius_min": float(rk.min()), "radius_max": float(rk.max()),
            "coord_abs_max": float(np.abs(zk).max()), "D_median": float(np.median(off)),
            "D_min_offdiag": float(off.min()), "D_max": float(off.max())})
        print(f"fold {k}: radius mean {rk.mean():.3f} (range {rk.min():.3f}-{rk.max():.3f})  D median {np.median(off):.2f}  "
              f"min off-diagonal D {off.min():.3f}", flush=True)

    prof = radii.mean(1)
    cc = np.corrcoef(prof)
    summary["radius_profile_corr_between_encoders"] = {"min": float(cc[np.triu_indices(n_folds, 1)].min()),
                                                       "mean": float(cc[np.triu_indices(n_folds, 1)].mean())}
    out = RUNS / "aim2" / f"emb_{tag}_h{a.hidden}_seed{a.seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, subject_key=S.subject_key.values, row=S.row.values, site=S.site.values, fold=S.fold.values,
                        in_encoder_train=in_train, Z=Z, radii=radii, tangent=tangent, D=D)
    RES.mkdir(exist_ok=True)
    (RES / f"aim2_embed_summary_{tag}_h{a.hidden}_seed{a.seed}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"radius profile correlation between encoders: min {summary['radius_profile_corr_between_encoders']['min']:.3f}, "
          f"mean {summary['radius_profile_corr_between_encoders']['mean']:.3f}")
    print(f"shapes: Z {Z.shape}, radii {radii.shape}, tangent {tangent.shape}, D {D.shape}\nwrote {out} (local only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
