"""Aim 1 evaluation: score the held-out TEST pairs with the frozen FHNN models, with bootstrap CIs.

Implements fix 9 of the code audit (per-pair scores are saved, so a graph bootstrap is possible) and step 5 of the
Aim 1 method in the implementation plan. Run it ONE time, after the S3 freeze and Stage A.
Test edges never change a choice: the models, the settings and the best epochs are already fixed by validation.

Methods scored on the SAME test pairs (the stored test edges and fixed non-edges of each fold's test graphs):
  fhnn_tuned    the frozen setting, logs/fhnn/fold{k}/best_model.pth           (the team-wide file)
  fhnn_cfg00    the baseline setting, logs/fhnn/baseline_cfg00/fold{k}/best_model.pth
  template      fraction of fold-k TRAINING subjects with the edge (visits averaged inside a subject first)
  CN, AA        common neighbours and Adamic-Adar in the graph's own training adjacency

Metric: per-graph ROC-AUC and AP, averaged over graphs (the same definition as the sweep objective).
Each recording is a test graph in exactly one fold, so the 5 folds give one set of graphs.
Bootstrap (2000 resamples, seed 0):
  graph    resample whole graphs (the plan's primary interval)
  subject  resample subjects with all their visits (sensitivity: visits of one subject are correlated)
The same resample indices are used for every method, so differences are PAIRED.
Subsets: all, VCI, MCI, and each cohort x site.

Check: the mean test AUC of each fold, recomputed from the saved model, must equal result.json["test"] (tolerance 1e-4).

Usage:  conda run -n vci-fhnn python scripts/aim1_eval.py [--boot 2000] [--seed 0] [--threads 3]
Output (results/aim1/):
  aim1_fhnn_scores.csv        fold, row, cohort, site, i, j, label, score  (tuned FHNN; the team-wide format)
  aim1_other_scores.csv       the same columns plus method (fhnn_cfg00, template, CN, AA)
  aim1_fhnn_summary.csv       method x subset: n graphs, ROC-AUC [CI], AP [CI], parameters
  aim1_paired_differences.csv method A - method B, paired bootstrap, for each subset
  aim1_eval_per_graph.csv     one row per graph and method: ROC-AUC, AP (no subject key)
  aim1_eval_per_fold.csv      method x fold: mean ROC-AUC and AP
  aim1_eval_check.csv         reproduction check against result.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from src.fhnn_data import (ROOT, add_fhnn_to_path, band_path, build_graph, fold_graphs, load_config,   # noqa: E402
                           load_dataset, split_edges)
from aim1_train_fold import LearnedFermiDirac, decode, fhnn_namespace, patch_hidden_dim   # noqa: E402

LOGS = ROOT / "logs" / "fhnn"
OUT = ROOT / "results" / "aim1"
MODEL_DIRS = {"fhnn_tuned": LOGS / "fold{k}", "fhnn_cfg00": LOGS / "baseline_cfg00" / "fold{k}"}
METHODS = ["fhnn_tuned", "fhnn_cfg00", "template", "CN", "AA"]
PAIRS = [("fhnn_tuned", "fhnn_cfg00"), ("fhnn_tuned", "template"), ("fhnn_cfg00", "template"),
         ("fhnn_tuned", "AA"), ("fhnn_tuned", "CN")]


# ----------------------------------------------------------------------------- scoring
def load_model(run_dir: Path, cfg: dict, n_nodes: int):
    """Rebuild the LPModel of one run from its result.json and load the best-epoch weights."""
    import torch
    res = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    if res["status"] != "ok":
        raise RuntimeError(f"{run_dir}: status {res['status']}")
    s = res["settings"]
    a = SimpleNamespace(fhnn=dict(cfg["fhnn"]), act=str(s["act"]), dropout=s["dropout"], weight_decay=s["weight_decay"],
                        lr=s["lr"], margin=s["margin"], r=s["r"], t=s["t"], use_att=0, seed=res["seed"],
                        hidden_dim=s["hidden_dim"], learn_rt=s["learn_rt"])
    args = fhnn_namespace(a, n_nodes)
    add_fhnn_to_path()
    patch_hidden_dim()
    from models.base_models import LPModel
    model = LPModel(args)
    if s["learn_rt"]:
        model.dc = LearnedFermiDirac.build(s["r"], s["t"])
    model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location="cpu", weights_only=True))
    model.eval()
    return model, res


def score_fhnn(model, g) -> tuple[np.ndarray, np.ndarray]:
    import torch
    with torch.no_grad():
        h = model.encode(g["features"], g["adj_train_norm"])
        return decode(model, h, g["test_pos"]).numpy(), decode(model, h, g["test_neg"]).numpy()


def train_adj(adj: np.ndarray, row: int, ecfg: dict):
    es = split_edges(adj[row], row, ecfg["val_prop"], ecfg["test_prop"], ecfg["split_seed"])
    a = np.zeros(adj.shape[1:], dtype=float)
    a[es.train_pos[:, 0], es.train_pos[:, 1]] = 1
    return a + a.T, es


def score_references(adj, man, fg, ecfg) -> dict[int, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Template, CN and AA scores of the test pairs of every fold-k test graph: row -> method -> (pos, neg, pos_ij, neg_ij)."""
    tr = man[man.row.isin(fg.train)]
    per_subject = [np.mean([train_adj(adj, r, ecfg)[0] for r in g.row], axis=0) for _, g in tr.groupby("subject_key")]
    template = np.mean(per_subject, axis=0)
    out = {}
    for r in fg.test:
        a, es = train_adj(adj, r, ecfg)
        deg = a.sum(1)
        inv_log = np.where(deg > 1, 1.0 / np.log(np.maximum(deg, 2)), 0.0)
        cn, aa = a @ a, (a * inv_log) @ a
        f = {"template": lambda p: template[p[:, 0], p[:, 1]], "CN": lambda p: cn[p[:, 0], p[:, 1]],
             "AA": lambda p: aa[p[:, 0], p[:, 1]]}
        out[r] = {m: (fn(es.test_pos), fn(es.test_neg)) for m, fn in f.items()}
    return out


def graph_metrics(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


# ----------------------------------------------------------------------------- bootstrap
def boot_means(values: np.ndarray, idx: np.ndarray | None, W: np.ndarray | None) -> np.ndarray:
    """Bootstrap means of a per-graph vector. idx: graph resample (B x n). W: subject-resample weights (B x n)."""
    if idx is not None:
        return values[idx].mean(1)
    return (W @ values) / W.sum(1)


def ci(x: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def make_resamples(subjects: np.ndarray, B: int, rng: np.random.Generator):
    n = len(subjects)
    idx = rng.integers(0, n, size=(B, n))
    uniq, inv = np.unique(subjects, return_inverse=True)
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=B)
    return idx, counts[:, inv].astype(float)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--band", default=None,
                    help="alternative band (e.g. Theta): models from logs/fhnn/<band>/, output to results/aim1/<band>/")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)

    global OUT, MODEL_DIRS
    cfg = load_config()
    ecfg = cfg["edges"]
    adj, man, spl = load_dataset(cfg, a.band)
    logs = band_path(LOGS, cfg, a.band)
    MODEL_DIRS = {"fhnn_tuned": logs / "fold{k}", "fhnn_cfg00": logs / "baseline_cfg00" / "fold{k}"}
    OUT = band_path(OUT, cfg, a.band)
    n_folds = cfg["splits"]["n_folds"]
    info = man.set_index("row")

    score_rows, graph_rows, check_rows, n_params = [], [], [], {}
    for k in range(1, n_folds + 1):
        fg = fold_graphs(man, spl, k)
        graphs = {r: build_graph(adj, r, ecfg) for r in fg.test}
        # ---- trained models
        for method, pat in MODEL_DIRS.items():
            d = Path(str(pat).format(k=k))
            model, res = load_model(d, cfg, adj.shape[1])
            n_params[method] = res["n_parameters"]
            aucs, aps = [], []
            for r, g in graphs.items():
                pos, neg = score_fhnn(model, g)
                auc, apv = graph_metrics(pos, neg)
                aucs.append(auc)
                aps.append(apv)
                graph_rows.append({"method": method, "fold": k, "row": r, "auc": auc, "ap": apv})
                for lab, sc, pr in ((1, pos, g["test_pos"].numpy()), (0, neg, g["test_neg"].numpy())):
                    score_rows.append(pd.DataFrame({"method": method, "fold": k, "row": r, "cohort": info.at[r, "cohort"],
                                                    "site": info.at[r, "site"], "i": pr[:, 0], "j": pr[:, 1],
                                                    "label": lab, "score": sc}))
            for m_name, val in (("roc_auc", np.mean(aucs)), ("ap", np.mean(aps))):
                ref = res["test"][m_name]
                check_rows.append({"method": method, "fold": k, "metric": m_name, "recomputed": val, "result_json": ref,
                                   "abs_diff": abs(val - ref), "ok": abs(val - ref) <= 1e-4})
        # ---- reference scores
        ref = score_references(adj, man, fg, ecfg)
        for r, g in graphs.items():
            for method, (pos, neg) in ref[r].items():
                auc, apv = graph_metrics(pos, neg)
                graph_rows.append({"method": method, "fold": k, "row": r, "auc": auc, "ap": apv})
                for lab, sc, pr in ((1, pos, g["test_pos"].numpy()), (0, neg, g["test_neg"].numpy())):
                    score_rows.append(pd.DataFrame({"method": method, "fold": k, "row": r, "cohort": info.at[r, "cohort"],
                                                    "site": info.at[r, "site"], "i": pr[:, 0], "j": pr[:, 1],
                                                    "label": lab, "score": sc}))
        print(f"fold {k}: {len(graphs)} test graphs scored", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    scores = pd.concat(score_rows, ignore_index=True)
    cols = ["fold", "row", "cohort", "site", "i", "j", "label", "score"]
    scores[scores.method == "fhnn_tuned"][cols].to_csv(OUT / "aim1_fhnn_scores.csv", index=False)
    scores[scores.method != "fhnn_tuned"][["method"] + cols].to_csv(OUT / "aim1_other_scores.csv", index=False)

    g = pd.DataFrame(graph_rows)
    g = g.merge(man[["row", "cohort", "site", "subject_key"]], on="row")
    g[["method", "fold", "row", "cohort", "site", "auc", "ap"]].to_csv(OUT / "aim1_eval_per_graph.csv", index=False)
    chk = pd.DataFrame(check_rows)
    chk.to_csv(OUT / "aim1_eval_check.csv", index=False)
    g.groupby(["method", "fold"])[["auc", "ap"]].mean().reset_index().rename(
        columns={"auc": "roc_auc"}).to_csv(OUT / "aim1_eval_per_fold.csv", index=False)

    # ---- bootstrap, by subset
    rng = np.random.default_rng(a.seed)
    wide = {m: g[g.method == m].set_index("row") for m in METHODS}
    rows_order = sorted(wide["fhnn_tuned"].index)
    base = man.set_index("row").loc[rows_order]
    subsets = {"all": np.ones(len(base), bool), "VCI": (base.cohort == "VCI").values, "MCI": (base.cohort == "MCI").values}
    for (c, s_), _ in base.groupby(["cohort", "site"]):
        subsets[f"{c}_{s_}"] = ((base.cohort == c) & (base.site == s_)).values
    summary, diffs = [], []
    for name, mask in subsets.items():
        rows_sub = [r for r, m in zip(rows_order, mask) if m]
        subj = man.set_index("row").loc[rows_sub, "subject_key"].values
        idx, W = make_resamples(subj, a.boot, rng)
        vals = {m: {"auc": wide[m].loc[rows_sub, "auc"].values, "ap": wide[m].loc[rows_sub, "ap"].values} for m in METHODS}
        bm = {m: {k: (boot_means(v, idx, None), boot_means(v, None, W)) for k, v in vals[m].items()} for m in METHODS}
        for m in METHODS:
            row = {"method": m, "subset": name, "n_graphs": len(rows_sub), "n_subjects": len(set(subj)),
                   "n_parameters": n_params.get(m, "")}
            for k, lab in (("auc", "roc_auc"), ("ap", "ap")):
                row[lab] = float(vals[m][k].mean())
                row[f"{lab}_ci_lo"], row[f"{lab}_ci_hi"] = ci(bm[m][k][0])
                row[f"{lab}_subjectboot_ci_lo"], row[f"{lab}_subjectboot_ci_hi"] = ci(bm[m][k][1])
            summary.append(row)
        for A, B in PAIRS:
            row = {"A": A, "B": B, "subset": name, "n_graphs": len(rows_sub)}
            for k, lab in (("auc", "roc_auc"), ("ap", "ap")):
                d = vals[A][k] - vals[B][k]
                bg, bs = bm[A][k][0] - bm[B][k][0], bm[A][k][1] - bm[B][k][1]
                row[f"diff_{lab}"] = float(d.mean())
                row[f"diff_{lab}_ci_lo"], row[f"diff_{lab}_ci_hi"] = ci(bg)
                row[f"diff_{lab}_subjectboot_ci_lo"], row[f"diff_{lab}_subjectboot_ci_hi"] = ci(bs)
                row[f"diff_{lab}_p_graph"] = float(2 * min((bg <= 0).mean(), (bg >= 0).mean()))
                row[f"graphs_A_better_{lab}"] = int((d > 0).sum())
            diffs.append(row)
    sm, df = pd.DataFrame(summary), pd.DataFrame(diffs)
    sm.to_csv(OUT / "aim1_fhnn_summary.csv", index=False)
    df.to_csv(OUT / "aim1_paired_differences.csv", index=False)

    # ---- print
    pd.set_option("display.width", 220)
    print("\nReproduction check against result.json (tolerance 1e-4):", "OK" if chk.ok.all() else "FAILED")
    print(f"  largest difference {chk.abs_diff.max():.2e}")
    cols_p = ["method", "subset", "n_graphs", "roc_auc", "roc_auc_ci_lo", "roc_auc_ci_hi", "ap", "ap_ci_lo", "ap_ci_hi"]
    print("\nTest metrics (mean over graphs, 95% graph-bootstrap CI)")
    print(sm[sm.subset.isin(["all", "VCI", "MCI"])][cols_p].round(4).to_string(index=False))
    print("\nPaired differences A - B")
    cols_d = ["A", "B", "subset", "diff_roc_auc", "diff_roc_auc_ci_lo", "diff_roc_auc_ci_hi", "diff_roc_auc_subjectboot_ci_lo",
              "diff_roc_auc_subjectboot_ci_hi", "graphs_A_better_roc_auc"]
    print(df[df.subset.isin(["all", "VCI", "MCI"])][cols_d].round(4).to_string(index=False))
    print(f"\nWrote files in {OUT}")
    return 0 if chk.ok.all() else 1


if __name__ == "__main__":
    sys.exit(main())
