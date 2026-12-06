"""Aim 2 improvement, step 1: embed the full visit-1 graph of every Aim 2 subject with the frozen encoders of an improvement experiment.

Follows aim2_embed_gcn.py (left untouched): same 71 subjects, same encoder input (VCI_FHNN `full_graph_input`, all 200 edges),
encoder k for outer fold k, same leakage assertions (a fold-k test subject was never seen by encoder k; no label is read).
Differences: encoders come from runs/improve/<exp>/s<seed>/<band>/fold<k> (dimension 8, optionally with the template prior; only the
encoder is used here, the decoder and the prior are not), and TWO feature sets are written, both in the `radii` / `tangent` / `D`
format that the hyperbolic arm's classification pipeline expects (see IMPROVEMENT_LOG.md, "A2 pre-specification"):

  orig  radii   (n, 90)        norm of each region embedding
        tangent (n, 90*dim)    all coordinates, flattened
        D       (n, n)         sum over regions of the Euclidean distance between two subjects' embeddings
  inv   radii   (n, 90)        distance of region i from its mean position over the classification-TRAINING subjects of the fold (fold != k)
        tangent (n, 4005)      the pairwise distances between a subject's 90 region embeddings (invariant to rotation/translation)
        D       (n, n)         Euclidean distance between two subjects' 4005-vectors

Usage (from euclidean_gcn/):
  .venv\\Scripts\\python.exe scripts\\improve_aim2_embed.py --exp A2_P --band Alpha --seed 0
Output: runs/improve/aim2/emb_<exp>_<band>_s<seed>_<orig|inv>.npz   (git-ignored; subject keys inside)
        results/improve_aim2_embed_<exp>_<band>_s<seed>.json         (aggregate checks only)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gcn_lib as L                     # noqa: E402
import improve_train_fold as T          # noqa: E402

L.add_fhnn_to_path()
sys.path.insert(0, str(HERE.parents[1] / "VCI_FHNN" / "scripts"))
from aim2_embed import full_graph_input   # noqa: E402

ROOT = HERE.parent
RUNS, RES = ROOT / "runs" / "improve", ROOT / "results"


def load_encoder(run_dir: Path, n_nodes: int):
    r = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert r["status"] == "ok" and r["feat"] == "identity" and r["cohorts"] == ["VCI", "MCI"], run_dir
    model, _ = T.build_model_feat(r["settings"], n_nodes, r["feat_dim"], r["dim"], r["seed"])
    if r.get("prior"):
        model.prior = T.Prior()
    model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location="cpu", weights_only=True))
    model.eval()
    return model, r


def pair_dist_vectors(Z: torch.Tensor):
    """(n, R, d) -> (n, R*(R-1)/2) pairwise distances between regions, per subject."""
    iu = torch.triu_indices(Z.shape[1], Z.shape[1], offset=1)
    return torch.stack([torch.cdist(z, z)[iu[0], iu[1]] for z in Z])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exp", required=True, help="improvement experiment holding the encoders, e.g. A2_P")
    ap.add_argument("--band", default="Alpha")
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
    folds = S.fold.values.astype(int)

    feats = {fs: {"radii": [], "tangent": [], "D": []} for fs in ("orig", "inv")}
    summary = {"experiment": a.exp, "band": tag, "seed": a.seed, "n_subjects": n, "folds": []}
    for k in range(1, n_folds + 1):
        d = RUNS / a.exp / f"s{a.seed}" / a.band.lower() / f"fold{k}"
        model, res = load_encoder(d, R)
        fg = L.fold_graphs(man, spl, k)
        enc_rows = set(fg.train) | set(fg.val)
        test_mask = folds == k
        assert not S.row[test_mask].isin(enc_rows).any(), f"fold {k}: a test subject was seen by encoder {k}"
        with torch.no_grad():
            Z = torch.stack([model.encode(f, ad) for f, ad in inputs]).double()            # (n, R, dim)
        assert torch.isfinite(Z).all(), f"fold {k}: non-finite embedding"
        dim = Z.shape[-1]

        # orig: as in the main analysis
        with torch.no_grad():
            D = torch.stack([(Z[s].unsqueeze(0) - Z).norm(dim=-1).sum(-1) for s in range(n)])
        feats["orig"]["radii"].append(Z.norm(dim=-1).float().numpy())
        feats["orig"]["tangent"].append(Z.reshape(n, -1).float().numpy())
        feats["orig"]["D"].append(D.float().numpy())

        # inv: reference = classification-training subjects of this fold (no labels, no test subject)
        mu = Z[torch.as_tensor(folds != k)].mean(0)                                         # (R, dim)
        pdv = pair_dist_vectors(Z)                                                          # (n, 4005)
        Dv = torch.cdist(pdv, pdv)
        feats["inv"]["radii"].append((Z - mu).norm(dim=-1).float().numpy())
        feats["inv"]["tangent"].append(pdv.float().numpy())
        feats["inv"]["D"].append(Dv.float().numpy())
        summary["folds"].append({"fold": k, "dim": dim, "n_test": int(test_mask.sum()),
                                 "orig_radius_mean": float(Z.norm(dim=-1).mean()),
                                 "inv_radius_mean": float((Z - mu).norm(dim=-1).mean()),
                                 "D_orig_median": float(np.median(D.numpy()[~np.eye(n, dtype=bool)])),
                                 "D_inv_median": float(np.median(Dv.numpy()[~np.eye(n, dtype=bool)]))})
        print(f"fold {k}: dim {dim}  orig radius {summary['folds'][-1]['orig_radius_mean']:.3f}  "
              f"inv radius {summary['folds'][-1]['inv_radius_mean']:.3f}", flush=True)

    out_dir = RUNS / "aim2"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fs, f in feats.items():
        arrs = {key: np.stack(v) for key, v in f.items()}
        for key in ("D",):                      # exact symmetry and zero diagonal, as in aim2_embed_gcn.py
            arrs[key] = 0.5 * (arrs[key] + arrs[key].transpose(0, 2, 1))
            for i in range(arrs[key].shape[0]):
                np.fill_diagonal(arrs[key][i], 0.0)
        assert all(np.isfinite(v).all() for v in arrs.values())
        out = out_dir / f"emb_{a.exp}_{tag}_s{a.seed}_{fs}.npz"
        np.savez_compressed(out, subject_key=S.subject_key.values, row=S.row.values, site=S.site.values, fold=S.fold.values, **arrs)
        print(f"{fs}: radii {arrs['radii'].shape} tangent {arrs['tangent'].shape} D {arrs['D'].shape}  -> {out.name}")
    RES.mkdir(exist_ok=True)
    (RES / f"improve_aim2_embed_{a.exp}_{tag}_s{a.seed}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
