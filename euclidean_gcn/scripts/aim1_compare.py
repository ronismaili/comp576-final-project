"""Aim 1 paired comparison: Euclidean GCN vs the hyperbolic FHNN and the reference baselines, per band.

All methods are scored on the SAME test pairs (the fixed held-out edges and non-edges of every test graph). Each recording
is a test graph in exactly one fold, so the 5 folds give one set of 257 graphs (151 VCI, 106 MCI).

Methods
  gcn_h24, gcn_h128          Euclidean GCN, hidden 24 (2259 params) / 128 (12035), baseline hyperparameters, trained on VCI+MCI
  gcn_h24_vci, gcn_h128_vci  the same trained on VCI only (scored on the 151 VCI test graphs)
  fhnn_cfg00, fhnn_tuned     hyperbolic FHNN baseline (2287 params) and frozen sweep winner (12169; cfg36 alpha, cfg97 theta),
                             retrained locally by run_fhnn_repro.py with the FHNN arm's own trainer
  template, CN, AA           group-template prior, common neighbours, Adamic-Adar (the FHNN arm's own functions)
Trained methods use seeds 0, 1, 2. Variants: "seed0" (seed 0 only; the FHNN report used seed 0) and "seedmean" (each graph's
metric averaged over the 3 seeds before the bootstrap).

Metric: per-graph ROC-AUC and AP, averaged over graphs (the FHNN report's definition). Bootstrap (2000 resamples, seed 0):
resample graphs (primary) or subjects with all their visits (sensitivity); the same resamples are used for every method, so
differences are paired. p = two-sided bootstrap p of the difference (graph resample).

Reproduction check: each model's per-fold mean test AUC/AP, recomputed here from the saved weights, must equal its result.json.

Usage (repo root):  euclidean_gcn\\.venv\\Scripts\\python.exe euclidean_gcn\\scripts\\aim1_compare.py [--rescore]
Writes (group-level only): euclidean_gcn/results/aim1_compare_summary.csv, aim1_compare_paired.csv, aim1_compare_check.csv
Cache (git-ignored, per graph): euclidean_gcn/runs/compare/per_graph.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gcn_lib as L   # noqa: E402
import torch   # noqa: E402

L.add_fhnn_to_path()
VCI_FHNN = HERE.parents[1] / "VCI_FHNN"
sys.path.insert(0, str(VCI_FHNN / "scripts"))
import aim1_eval as E   # noqa: E402  (the FHNN arm's scoring and bootstrap helpers, used unchanged)

RUNS = HERE.parent / "runs"
CACHE = RUNS / "compare" / "per_graph.csv"
OUT = HERE.parent / "results"
SEEDS = (0, 1, 2)
BANDS = ("Alpha", "Theta")
PAIRS = [  # (A, B, label of what it tests)
    ("gcn_h24", "fhnn_cfg00"), ("gcn_h128", "fhnn_tuned"), ("gcn_h24", "fhnn_tuned"),
    ("gcn_h24", "template"), ("gcn_h128", "template"), ("fhnn_tuned", "template"), ("gcn_h24", "AA"),
    ("gcn_h24", "gcn_h128"), ("fhnn_tuned", "fhnn_cfg00"),
    ("gcn_h24", "gcn_h24_vci"), ("gcn_h128", "gcn_h128_vci"),
]


# ----------------------------------------------------------------------------- scoring
def load_gcn(run_dir: Path, n_nodes: int):
    r = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert r["status"] == "ok" and not r["unit_ball"]
    model, _ = L.build_model(r["settings"], n_nodes, r["dim"], r["seed"], unit_ball=False)
    model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location="cpu", weights_only=True))
    model.eval()
    return model, r


def score_gcn(model, g):
    with torch.no_grad():
        h = model.encode(g["features"], g["adj_train_norm"])
        return L.decode(model, h, g["test_pos"]).numpy(), L.decode(model, h, g["test_neg"]).numpy()


def score_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = L.load_config()
    ecfg = cfg["edges"]
    rows, checks = [], []
    for band in BANDS:
        adj, man, spl = L.load_dataset(cfg, band)
        n_nodes = adj.shape[1]
        cohort = man.set_index("row").cohort
        for k in range(1, cfg["splits"]["n_folds"] + 1):
            fg = L.fold_graphs(man, spl, k)
            fg_v = L.fold_graphs(man, spl, k, ("VCI",))
            assert set(fg_v.test) == {r for r in fg.test if cohort[r] == "VCI"}, "VCI-only test graphs differ"
            graphs = {r: L.build_graph(adj, r, ecfg) for r in fg.test}

            def add(method, seed, res, model, loader, rows_k):
                aucs, aps = [], []
                for r in rows_k:
                    pos, neg = loader(model, graphs[r])
                    auc, ap = E.graph_metrics(pos, neg)
                    aucs.append(auc), aps.append(ap)
                    rows.append({"band": band, "method": method, "seed": seed, "fold": k, "row": r, "auc": auc, "ap": ap})
                for name, val in (("roc_auc", np.mean(aucs)), ("ap", np.mean(aps))):
                    checks.append({"band": band, "method": method, "seed": seed, "fold": k, "metric": name,
                                   "recomputed": val, "result_json": res["test"][name],
                                   "abs_diff": abs(val - res["test"][name])})

            for seed in SEEDS:
                for hid in (24, 128):
                    for tag, rows_k in (("", fg.test), ("_vci", fg_v.test)):
                        coh = "VCI+MCI" if tag == "" else "VCI"
                        d = RUNS / "gcn_matrix" / f"h{hid}" / f"seed{seed}" / band.lower() / coh / f"fold{k}"
                        model, res = load_gcn(d, n_nodes)
                        add(f"gcn_h{hid}{tag}", seed, res, model, score_gcn, rows_k)
                for which in ("cfg00", "tuned"):
                    d = RUNS / "fhnn" / band.lower() / which / f"seed{seed}" / f"fold{k}"
                    model, res = E.load_model(d, cfg, n_nodes)
                    add(f"fhnn_{which}", seed, res, model, E.score_fhnn, fg.test)
            ref = E.score_references(adj, man, fg, ecfg)
            for r in fg.test:
                for m, (pos, neg) in ref[r].items():
                    auc, ap = E.graph_metrics(pos, neg)
                    rows.append({"band": band, "method": m, "seed": -1, "fold": k, "row": r, "auc": auc, "ap": ap})
            print(f"{band} fold {k}: {len(fg.test)} test graphs scored", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(checks)


# ----------------------------------------------------------------------------- bootstrap
def wide_values(pg: pd.DataFrame, band: str, variant: str, metric: str, rows_all: list[int]) -> dict[str, np.ndarray]:
    d = pg[pg.band == band]
    out = {}
    for m, g in d.groupby("method"):
        if variant == "seed0" and m not in ("template", "CN", "AA"):
            g = g[g.seed == 0]
        v = g.groupby("row")[metric].mean()
        out[m] = v.reindex(rows_all).values
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)

    if a.rescore or not CACHE.exists():
        pg, chk = score_all()
        pg.to_csv(CACHE, index=False)
        chk.to_csv(OUT / "aim1_compare_check.csv", index=False)
    else:
        pg = pd.read_csv(CACHE)
        chk = pd.read_csv(OUT / "aim1_compare_check.csv")
    bad = chk[chk.abs_diff > 1e-4]
    print(f"reproduction check vs result.json: {len(chk)} fold scores, largest difference {chk.abs_diff.max():.2e}, "
          f"{len(bad)} above 1e-4")

    cfg = L.load_config()
    summary, diffs = [], []
    for band in BANDS:
        _, man, _ = L.load_dataset(cfg, band)
        info = man.set_index("row")
        rows_all = sorted(pg[pg.band == band].row.unique())
        base = info.loc[rows_all]
        subsets = {"all": np.ones(len(base), bool), "VCI": (base.cohort == "VCI").values, "MCI": (base.cohort == "MCI").values}
        for variant in ("seed0", "seedmean"):
            vals = {metric: wide_values(pg, band, variant, metric, rows_all) for metric in ("auc", "ap")}
            rng = np.random.default_rng(0)
            for name, mask in subsets.items():
                idx_rows = np.where(mask)[0]
                subj = base.subject_key.values[idx_rows]
                idx, W = E.make_resamples(subj, a.boot, rng)
                sub = {mt: {m: v[idx_rows] for m, v in vals[mt].items()} for mt in vals}
                for m in sub["auc"]:
                    if np.isnan(sub["auc"][m]).any():
                        continue
                    row = {"band": band, "variant": variant, "subset": name, "method": m, "n_graphs": len(idx_rows),
                           "n_subjects": len(set(subj))}
                    for mt, lab in (("auc", "roc_auc"), ("ap", "ap")):
                        row[lab] = float(sub[mt][m].mean())
                        row[f"{lab}_ci_lo"], row[f"{lab}_ci_hi"] = E.ci(E.boot_means(sub[mt][m], idx, None))
                        row[f"{lab}_subj_ci_lo"], row[f"{lab}_subj_ci_hi"] = E.ci(E.boot_means(sub[mt][m], None, W))
                    summary.append(row)
                for A, B in PAIRS:
                    if A not in sub["auc"] or B not in sub["auc"] or np.isnan(sub["auc"][A]).any() or np.isnan(sub["auc"][B]).any():
                        continue
                    row = {"band": band, "variant": variant, "subset": name, "A": A, "B": B, "n_graphs": len(idx_rows)}
                    for mt, lab in (("auc", "roc_auc"), ("ap", "ap")):
                        d = sub[mt][A] - sub[mt][B]
                        bg = E.boot_means(sub[mt][A], idx, None) - E.boot_means(sub[mt][B], idx, None)
                        bs = E.boot_means(sub[mt][A], None, W) - E.boot_means(sub[mt][B], None, W)
                        row[f"diff_{lab}"] = float(d.mean())
                        row[f"diff_{lab}_ci_lo"], row[f"diff_{lab}_ci_hi"] = E.ci(bg)
                        row[f"diff_{lab}_subj_ci_lo"], row[f"diff_{lab}_subj_ci_hi"] = E.ci(bs)
                        row[f"diff_{lab}_p"] = float(min(1.0, 2 * min((bg <= 0).mean(), (bg >= 0).mean())))
                        row[f"graphs_A_better_{lab}"] = int((d > 0).sum())
                    diffs.append(row)
    sm, df = pd.DataFrame(summary), pd.DataFrame(diffs)
    sm.to_csv(OUT / "aim1_compare_summary.csv", index=False)
    df.to_csv(OUT / "aim1_compare_paired.csv", index=False)

    pd.set_option("display.width", 250)
    for variant in ("seed0", "seedmean"):
        print(f"\n=== {variant}: test ROC-AUC, mean over graphs [95% graph-bootstrap CI] (subset: all) ===")
        t = sm[(sm.variant == variant) & (sm.subset == "all")]
        print(t[["band", "method", "n_graphs", "roc_auc", "roc_auc_ci_lo", "roc_auc_ci_hi", "ap"]].round(4).to_string(index=False))
        print(f"\n=== {variant}: paired differences A - B in ROC-AUC (subset: all; VCI-only models: subset VCI) ===")
        t = df[(df.variant == variant) & ((df.subset == "all") | df.B.str.endswith("_vci"))]
        print(t[["band", "subset", "A", "B", "diff_roc_auc", "diff_roc_auc_ci_lo", "diff_roc_auc_ci_hi",
                 "diff_roc_auc_subj_ci_lo", "diff_roc_auc_subj_ci_hi", "diff_roc_auc_p", "graphs_A_better_roc_auc"]]
              .round(4).to_string(index=False))
    return 0 if len(bad) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
