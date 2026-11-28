"""Aim 2: exhaustive hyperparameter search for M4, M1, M2, M3 (user decision 2026-11-26).

Selection rule (user decision): the best setting is the one with the highest pooled out-of-fold balanced accuracy
over the 5 fixed outer folds of splits.csv. There is NO inner CV and no permutation test here. The best score of
each model is therefore the maximum over its grid: it is optimistic (selection bias), and it is not a p-value result.

Tasks (same definitions as aim2_classify.py):
  current   classify the 1-month class (impaired <= 25 = 1). 71 subjects.
  moca6m    regress the 6-month MoCA score, impaired if the prediction is < 25.5. 52 subjects.
Fold k uses the features of encoder k. Scalers and PCA are fitted on the training part of each fold only.

Order of the search: M4 -> M1 -> M2 -> M3. Grids (classification / regression):
  M4  tangent (180): scaler {standard, none} x PCA {none, 5, 10, 20, 40} x
        clf: logistic L2 / L1 / elastic net (l1_ratio 0.1-0.9), C = 10^-4 ... 10^3 (15 values), class_weight {balanced, none}
        reg: ridge, lasso, elastic net, alpha = 10^-3 ... 10^4 (15 values)
  M1  radii (90): {random forest, extra trees} x n_estimators {300, 1000} x max_features {sqrt, log2, 0.1, 0.3, 0.5, 1.0}
        x min_samples_leaf {1, 2, 3, 5, 8} x max_depth {none, 3, 5, 8} x clf: class_weight {balanced, balanced_subsample, none}
        x criterion {gini, entropy} / reg: criterion {squared_error, friedman_mse}
  M2  radii (90): scaler {standard, none} x PCA {none, 5, 10, 20} x C = 10^-3 ... 10^3 (13) x gamma {scale, auto, 10^-5 ... 10^1 (13)}
        x clf: class_weight {balanced, none} / reg: epsilon {0.01, 0.1, 0.3, 0.5}
  M3  product distance: kernel {laplace exp(-lam D/m), gauss exp(-lam (D/m)^2)}, m = median train distance.
        NOTE: the gauss kernel on this summed hyperbolic distance is NOT positive semi-definite (smallest
        eigenvalue about -0.04 on the training blocks); libsvm still fits it. The laplace kernel is PSD.
        lam = 10^-2 ... 10^2 (17) x C = 10^-3 ... 10^3 (13) x clf: class_weight {balanced, none} / reg: epsilon {0.01, 0.1, 0.3, 0.5}
Ranking: balanced accuracy, then AUC (decision score), then macro-F1.

Usage:  conda run -n vci-fhnn python scripts/aim2_tune.py --task current [--models M4 M1 M2 M3] [--jobs 12]
Output (results/aim2/tune/):
  <task>_<model>_grid.csv      every setting: parameters, balanced accuracy, AUC, macro-F1, accuracy, fold BAs
  <task>_best.csv              the best setting of each model, with bootstrap CI, per-site BA and confusion counts
  <task>_best_predictions.csv  LOCAL ONLY (subject keys): out-of-fold predictions of each best setting
  <task>_best_configs.json     the best parameters of each model
A run with --models replaces only those models in the three <task>_best* files; the other models stay.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from src.fhnn_data import INTERIM, ROOT, band_path, band_tag, load_config   # noqa: E402
from aim2_classify import CUT, auc_metrics, class_metrics, score_metrics      # noqa: E402

FEATURE = {"M4": "tangent", "M1": "radii", "M2": "radii", "M3": "D"}


# ----------------------------------------------------------------------------- grids
def grid(model: str, clf: bool) -> list[dict]:
    P = lambda **kw: [dict(zip(kw, v)) for v in itertools.product(*kw.values())]   # noqa: E731
    out = []
    if model == "M4":
        Cs, alphas = np.logspace(-4, 3, 15), np.logspace(-3, 4, 15)
        pre = P(scaler=["standard", "none"], pca=[0, 5, 10, 20, 40])
        if clf:
            est = (P(est=["logreg"], penalty=["l2", "l1"], C=Cs, l1_ratio=[None], cw=["balanced", "none"])
                   + P(est=["logreg"], penalty=["elasticnet"], C=Cs, l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], cw=["balanced", "none"]))
        else:
            est = (P(est=["ridge", "lasso"], alpha=alphas, l1_ratio=[None])
                   + P(est=["enet"], alpha=alphas, l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9]))
        out = [{**p, **e} for p in pre for e in est]
    elif model == "M1":
        base = P(forest=["rf", "et"], n_estimators=[300, 1000], max_features=["sqrt", "log2", 0.1, 0.3, 0.5, 1.0],
                 min_samples_leaf=[1, 2, 3, 5, 8], max_depth=[0, 3, 5, 8])
        extra = (P(cw=["balanced", "balanced_subsample", "none"], criterion=["gini", "entropy"]) if clf
                 else P(criterion=["squared_error", "friedman_mse"]))
        out = [{**b, **e} for b in base for e in extra]
    elif model == "M2":
        gammas = ["scale", "auto"] + list(np.logspace(-5, 1, 13))
        base = P(scaler=["standard", "none"], pca=[0, 5, 10, 20], C=np.logspace(-3, 3, 13), gamma=gammas)
        extra = P(cw=["balanced", "none"]) if clf else P(epsilon=[0.01, 0.1, 0.3, 0.5])
        out = [{**b, **e} for b in base for e in extra]
    elif model == "M3":
        base = P(kernel=["laplace", "gauss"], lam=np.logspace(-2, 2, 17), C=np.logspace(-3, 3, 13))
        extra = P(cw=["balanced", "none"]) if clf else P(epsilon=[0.01, 0.1, 0.3, 0.5])
        out = [{**b, **e} for b in base for e in extra]
    for i, g in enumerate(out):
        g["id"] = i
    return out


# ----------------------------------------------------------------------------- one setting
def _pre(p, n_tr):
    steps = []
    if p.get("scaler") == "standard":
        steps.append(("s", StandardScaler()))
    if p.get("pca"):
        steps.append(("p", PCA(min(p["pca"], n_tr - 1), random_state=0)))
    return steps


def make_est(model, p, clf, n_tr):
    cw = None if p.get("cw") in (None, "none") else p["cw"]
    if model == "M4":
        if clf:
            if p["penalty"] == "l2":
                m = LogisticRegression(C=p["C"], class_weight=cw, max_iter=5000)
            elif p["penalty"] == "l1":
                m = LogisticRegression(C=p["C"], penalty="l1", solver="liblinear", class_weight=cw, max_iter=5000,
                                       random_state=0)
            else:
                m = LogisticRegression(C=p["C"], penalty="elasticnet", solver="saga", l1_ratio=p["l1_ratio"],
                                       class_weight=cw, max_iter=5000, random_state=0)
        else:
            m = {"ridge": Ridge(alpha=p["alpha"]), "lasso": Lasso(alpha=p["alpha"], max_iter=20000),
                 "enet": ElasticNet(alpha=p["alpha"], l1_ratio=p["l1_ratio"] or 0.5, max_iter=20000)}[p["est"]]
        return Pipeline(_pre(p, n_tr) + [("m", m)])
    if model == "M1":
        kw = dict(n_estimators=p["n_estimators"], max_features=p["max_features"], min_samples_leaf=p["min_samples_leaf"],
                  max_depth=p["max_depth"] or None, criterion=p["criterion"], random_state=0, n_jobs=1)
        if clf:
            return (RandomForestClassifier if p["forest"] == "rf" else ExtraTreesClassifier)(class_weight=cw, **kw)
        return (RandomForestRegressor if p["forest"] == "rf" else ExtraTreesRegressor)(**kw)
    if model == "M2":
        m = (SVC(C=p["C"], gamma=p["gamma"], class_weight=cw) if clf
             else SVR(C=p["C"], gamma=p["gamma"], epsilon=p["epsilon"]))
        return Pipeline(_pre(p, n_tr) + [("m", m)])
    raise ValueError(model)


def oof(model, p, clf, feats, folds, y, only=None):
    """Out-of-fold predictions (class or score) and decision scores (higher = impaired).

    only: score only these fold labels (the other entries stay 0)."""
    pred, dec = np.zeros(len(y)), np.zeros(len(y))
    for k in (only if only is not None else sorted(set(folds))):
        te, tr = np.where(folds == k)[0], np.where(folds != k)[0]
        ytr = y[tr].astype(float)
        if not clf:
            mu, sd = ytr.mean(), ytr.std() or 1.0
            ytr = (ytr - mu) / sd
        if model == "M3":
            D = feats[k]["D"]
            Dtr = D[np.ix_(tr, tr)]
            med = np.median(Dtr[np.triu_indices(len(tr), 1)])
            f = (lambda x: np.exp(-p["lam"] * x / med)) if p["kernel"] == "laplace" else (lambda x: np.exp(-p["lam"] * (x / med) ** 2))
            est = (SVC(kernel="precomputed", C=p["C"], class_weight=None if p["cw"] == "none" else p["cw"]) if clf
                   else SVR(kernel="precomputed", C=p["C"], epsilon=p["epsilon"]))
            est.fit(f(Dtr), ytr if not clf else y[tr])
            Xte = f(D[np.ix_(te, tr)])
        else:
            X = feats[k][FEATURE[model]]
            est = make_est(model, p, clf, len(tr)).fit(X[tr], ytr if not clf else y[tr])
            Xte = X[te]
        if clf:
            pred[te] = est.predict(Xte)
            dec[te] = est.predict_proba(Xte)[:, 1] if hasattr(est, "predict_proba") and model == "M1" else est.decision_function(Xte)
        else:
            pred[te] = est.predict(Xte) * sd + mu
            dec[te] = -pred[te]
    return pred, dec


def evaluate(model, p, clf, feats, folds, y, yc):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            pred, dec = oof(model, p, clf, feats, folds, y)
        except Exception as e:                                      # an invalid combination scores nothing
            return {**p, "balanced_accuracy": np.nan, "error": repr(e)[:120]}
    pc = pred.astype(int) if clf else (pred < CUT).astype(int)
    r = {**p, "balanced_accuracy": balanced_accuracy_score(yc, pc), "auc": roc_auc_score(yc, dec),
         "macro_f1": f1_score(yc, pc, average="macro"), "accuracy": accuracy_score(yc, pc),
         "n_pred_impaired": int(pc.sum())}
    for k in sorted(set(folds)):
        i = folds == k
        r[f"ba_fold{k}"] = balanced_accuracy_score(yc[i], pc[i]) if len(set(yc[i])) == 2 else np.nan
    return r


# ----------------------------------------------------------------------------- nested selection
def _sub(F: dict, idx: np.ndarray) -> dict:
    return {"radii": F["radii"][idx], "tangent": F["tangent"][idx], "D": F["D"][np.ix_(idx, idx)]}


def inner_score(model, p, clf, Ftr, folds_tr, ytr, yctr):
    """Pooled inner-CV (balanced accuracy, AUC, macro-F1) of one setting on the training part of one outer fold."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            pred, dec = oof(model, p, clf, {j: Ftr for j in set(folds_tr)}, folds_tr, ytr)
            pc = pred.astype(int) if clf else (pred < CUT).astype(int)
            return (balanced_accuracy_score(yctr, pc), roc_auc_score(yctr, dec), f1_score(yctr, pc, average="macro"))
        except Exception:
            return (-1.0, -1.0, -1.0)


def nested(model, G, clf, feats, folds, y, yc, jobs, fixed=None):
    """Nested selection: in outer fold k, the setting is chosen ONLY from the training subjects of fold k.

    Inner CV = the other 4 fixed outer folds (encoder k features for all of them; the encoders are label-free).
    Selection: highest pooled inner balanced accuracy, then AUC, then macro-F1, then the first grid id.
    The chosen setting is refitted on all training subjects of fold k and predicts the fold-k test subjects.
    fixed: {fold: saved choice} from an earlier run (--reuse-choices). The inner search is skipped and the saved
    setting of each fold is refitted, so the predictions are the same and only the metrics are recomputed.
    """
    pred, dec, chosen = np.zeros(len(y)), np.zeros(len(y)), {}
    keys = [k for k in G[0] if k != "id"] + ["id"]
    for k in sorted(set(folds)):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        if fixed is not None:
            chosen[int(k)] = fixed[str(k)] if str(k) in fixed else fixed[k]
            p = chosen[int(k)]["params"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pr, de = oof(model, p, clf, {1: _sub(feats[k], np.r_[tr, te])},
                             np.r_[np.zeros(len(tr), int), np.ones(len(te), int)], y[np.r_[tr, te]], only=[1])
            pred[te], dec[te] = pr[len(tr):], de[len(tr):]
            continue
        Ftr = _sub(feats[k], tr)
        sc = Parallel(n_jobs=jobs, batch_size=8)(
            delayed(inner_score)(model, g, clf, Ftr, folds[tr], y[tr], yc[tr]) for g in G)
        sc = np.nan_to_num(np.asarray(sc, float), nan=-1.0)
        best = max(range(len(G)), key=lambda i: (tuple(sc[i]), -i))
        p = {kk: (G[best][kk].item() if hasattr(G[best][kk], "item") else G[best][kk]) for kk in keys}
        idx = np.r_[tr, te]
        fl = np.r_[np.zeros(len(tr), int), np.ones(len(te), int)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pr, de = oof(model, p, clf, {1: _sub(feats[k], idx)}, fl, y[idx], only=[1])
        pred[te], dec[te] = pr[len(tr):], de[len(tr):]
        n_tie = int((sc[:, 0] >= sc[best, 0] - 1e-12).sum())
        chosen[int(k)] = {"params": p, "inner_ba": float(sc[best, 0]), "inner_auc": float(sc[best, 1]),
                          "n_settings_tied_on_inner_ba": n_tie}
        print(f"   {model} outer fold {k}: inner BA {sc[best, 0]:.3f} ({n_tie} tied)  {p}", flush=True)
    return pred, dec, chosen


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", choices=["current", "moca6m"], required=True)
    ap.add_argument("--models", nargs="+", default=["M4", "M1", "M2", "M3"])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--band", default=None)
    ap.add_argument("--nested", action="store_true",
                    help="nested selection (unbiased): choose the setting inside each outer training fold")
    ap.add_argument("--reuse-choices", action="store_true",
                    help="with --nested: refit the saved per-fold choices (<task>_nested_choices.json), no inner search")
    ap.add_argument("--reuse-grid", action="store_true",
                    help="without --nested: read the saved <task>_<model>_grid.csv instead of evaluating the grid again")
    a = ap.parse_args()
    cfg = load_config()
    clf = a.task == "current"

    E = np.load(INTERIM / f"aim2_embeddings_{band_tag(cfg, a.band)}.npz", allow_pickle=True)
    lab = pd.read_csv(ROOT / "data" / "labels" / "labels.csv")
    L = pd.DataFrame({"subject_key": E["subject_key"], "site": E["site"], "fold": E["fold"]}).merge(
        lab[["subject_key", "moca_1m", "moca_6m"]], on="subject_key", how="left")
    idx = np.where((L.moca_1m if clf else L.moca_6m).notna().values)[0]
    L = L.iloc[idx].reset_index(drop=True)
    feats = {k: {"radii": E["radii"][k - 1][idx], "tangent": E["tangent"][k - 1][idx],
                 "D": E["D"][k - 1][np.ix_(idx, idx)]} for k in range(1, E["D"].shape[0] + 1)}
    folds, sites = L.fold.values.astype(int), L.site.values.astype(str)
    y = (L.moca_1m.values < 26).astype(int) if clf else L.moca_6m.values.astype(float)
    yc = y if clf else (y < 26).astype(int)
    out = band_path(ROOT / "results" / "aim2", cfg, a.band) / "tune"
    out.mkdir(parents=True, exist_ok=True)
    print(f"task {a.task}: n = {len(y)}, impaired {int(yc.sum())}; models {a.models}", flush=True)
    if a.nested:
        rows, preds = [], L[["subject_key", "site", "fold"]].copy()
        preds["true_class_impaired"] = yc
        if not clf:
            preds["true_moca_6m"] = y
        allc = {}
        # merge with earlier nested runs of OTHER models (a run replaces only the models it scores)
        f_csv, f_json, f_pred = (out / f"{a.task}_nested.csv", out / f"{a.task}_nested_choices.json",
                                 out / f"{a.task}_nested_predictions.csv")
        old = pd.read_csv(f_csv) if f_csv.exists() else pd.DataFrame(columns=["model"])
        old = old[~old.model.isin(a.models)].drop(columns=["task"], errors="ignore")
        saved = json.loads(f_json.read_text(encoding="utf-8")) if f_json.exists() else {}
        allc = {m: v for m, v in saved.items() if m not in a.models}
        if f_pred.exists():
            op = pd.read_csv(f_pred)
            if list(op.subject_key) == list(preds.subject_key):
                for c in op.columns:
                    if c.startswith(("pred_", "score_")) and c.split("_")[-1] not in a.models:
                        preds[c] = op[c].values
        for model in a.models:
            t0 = time.time()
            G = grid(model, clf)
            if a.reuse_choices and model not in saved:
                sys.exit(f"--reuse-choices: no saved choices for {model} in {f_json}")
            pred, dec, chosen = nested(model, G, clf, feats, folds, y, yc, a.jobs,
                                       fixed=saved[model] if a.reuse_choices else None)
            pc = pred.astype(int) if clf else (pred < CUT).astype(int)
            gp = out / f"{a.task}_{model}_grid.csv"
            grid_best = float(pd.read_csv(gp).balanced_accuracy.max()) if gp.exists() else np.nan
            row = {"model": model, "n_settings": len(G), **class_metrics(yc, pc, folds, sites), **auc_metrics(yc, dec),
                   "grid_best_ba_optimistic": grid_best,
                   "chosen_per_fold": json.dumps({k: v["params"] for k, v in chosen.items()}, default=str),
                   "inner_ba_per_fold": json.dumps({k: round(v["inner_ba"], 4) for k, v in chosen.items()})}
            if not clf:
                row.update(score_metrics(y, pred, yc))
            rows.append(row)
            allc[model] = chosen
            preds[f"pred_{model}"], preds[f"pred_class_{model}"], preds[f"score_{model}"] = pred, pc, dec
            print(f"{model} NESTED: BA {row['balanced_accuracy']:.3f} [{row['ba_ci_lo']:.3f}, {row['ba_ci_hi']:.3f}], "
                  f"AUC {row['auc']:.3f} (grid best, optimistic: {grid_best:.3f}); {(time.time() - t0) / 60:.1f} min", flush=True)
            pd.concat([old, pd.DataFrame(rows)], ignore_index=True).assign(task=a.task).to_csv(f_csv, index=False)
            f_json.write_text(json.dumps(allc, indent=2, default=str), encoding="utf-8")
            preds.to_csv(f_pred, index=False)       # LOCAL ONLY
        return 0

    # read once: the loop below rewrites best_configs.json after each model
    saved_best = json.loads((out / f"{a.task}_best_configs.json").read_text(encoding="utf-8")) if a.reuse_grid else {}
    best_rows, best_cfg, preds = [], {}, L[["subject_key", "site", "fold"]].copy()
    preds["true_class_impaired"] = yc
    if not clf:
        preds["true_moca_6m"] = y
    # merge with earlier runs of OTHER models (a run replaces only the models it scores), as in --nested
    b_csv, b_json, b_pred = (out / f"{a.task}_best.csv", out / f"{a.task}_best_configs.json",
                             out / f"{a.task}_best_predictions.csv")
    old_best = pd.read_csv(b_csv) if b_csv.exists() else pd.DataFrame(columns=["model"])
    old_best = old_best[~old_best.model.isin(a.models)].drop(columns=["task"], errors="ignore")
    if b_json.exists():
        best_cfg = {m: v for m, v in json.loads(b_json.read_text(encoding="utf-8")).items() if m not in a.models}
    if b_pred.exists():
        op = pd.read_csv(b_pred)
        if list(op.subject_key) == list(preds.subject_key):
            for c in op.columns:
                if c.startswith(("pred_", "score_")) and c.split("_")[-1] not in a.models:
                    preds[c] = op[c].values
    for model in a.models:
        t0 = time.time()
        G = grid(model, clf)
        gp = out / f"{a.task}_{model}_grid.csv"
        if a.reuse_grid:
            # grid statistics from the saved grid CSV; the exact parameters from the saved best_configs.json
            # (the CSV stores mixed columns such as gamma = "scale" / 0.001 as text)
            df = pd.read_csv(gp)
            top = df.iloc[0]
            p = saved_best[model]
            assert int(p["id"]) == int(top["id"]), f"{model}: best_configs.json and the grid CSV disagree"
        else:
            res = Parallel(n_jobs=a.jobs, batch_size=8)(delayed(evaluate)(model, p, clf, feats, folds, y, yc) for p in G)
            df = pd.DataFrame(res).sort_values(["balanced_accuracy", "auc", "macro_f1"], ascending=False, na_position="last")
            df.to_csv(gp, index=False)
            top = df.iloc[0]
            p = {k: (v.item() if hasattr(v, "item") else v) for k, v in top.items() if k in G[0]}
        pred, dec = oof(model, p, clf, feats, folds, y)
        pc = pred.astype(int) if clf else (pred < CUT).astype(int)
        row = {"model": model, "n_settings": len(G), "n_failed": int(df.balanced_accuracy.isna().sum()),
               "grid_ba_median": float(df.balanced_accuracy.median()), "grid_ba_q90": float(df.balanced_accuracy.quantile(0.9)),
               "n_settings_at_best": int((df.balanced_accuracy >= top.balanced_accuracy - 1e-12).sum()),
               **class_metrics(yc, pc, folds, sites), **auc_metrics(yc, dec),
               "params": json.dumps(p, default=str)}
        if not clf:
            row.update(score_metrics(y, pred, yc))
        best_rows.append(row)
        best_cfg[model] = p
        preds[f"pred_{model}"], preds[f"pred_class_{model}"], preds[f"score_{model}"] = pred, pc, dec
        print(f"{model}: {len(G)} settings in {(time.time() - t0) / 60:.1f} min. Best BA {row['balanced_accuracy']:.3f} "
              f"[{row['ba_ci_lo']:.3f}, {row['ba_ci_hi']:.3f}], AUC {row['auc']:.3f}; grid median {row['grid_ba_median']:.3f}; "
              f"{row['n_settings_at_best']} settings tie at the best\n   {p}", flush=True)
        pd.concat([old_best, pd.DataFrame(best_rows)], ignore_index=True).assign(task=a.task).to_csv(b_csv, index=False)
        b_json.write_text(json.dumps(best_cfg, indent=2, default=str), encoding="utf-8")
        preds.to_csv(b_pred, index=False)       # LOCAL ONLY
    return 0


if __name__ == "__main__":
    sys.exit(main())
