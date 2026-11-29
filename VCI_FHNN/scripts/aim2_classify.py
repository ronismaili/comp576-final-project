"""Aim 2, step 2: predict cognitive status from the frozen FHNN embeddings (aim2_embed.py output).

Two tasks (user decisions 2026-11-25/26):
  current   classify the 1-month MoCA class: impaired (MoCA <= 25) = 1, normal (>= 26) = 0. 71 subjects.
  moca6m    predict the 6-month MoCA SCORE (regression), then call a prediction normal when it rounds to >= 26
            (prediction >= 25.5) and compare with the true 6-month class. 52 subjects with a 6-month MoCA.
            The input is the visit-1 (1-month) brain graph only. The 1-month MoCA is NOT an input; it is used
            only for two reference rows: "carry forward the 1-month class" and "linear regression on the 1-month MoCA".

Models, in the priority order of the config (aim2.models; M3 primary). For fold k the features come from encoder k.
  M3  product distance D -> kernel K = exp(-lam * D / median(D_train)), SVC / SVR with kernel="precomputed"
      grid lam in {0.1, 0.3, 1, 3, 10}, C in {0.1, 1, 10}
  M1  radii -> random forest, 500 trees (classifier: class_weight="balanced"), no tuning
  M4  tangent -> standardise -> L2 logistic regression (C in {0.01, 0.1, 1, 10}) / ridge (alpha in {0.1, 1, 10, 100})
  M2  radii -> standardise -> RBF SVC / SVR, C in {0.1, 1, 10}
Classifiers use class_weight="balanced". Regressors fit the 6-month score standardised with the training mean and SD.
Tuning: inner 3-fold CV inside the training part (stratified for classification); scoring balanced accuracy / MAE.
Every scaler, median and grid sees only the training part of the fold.

Metrics (pooled out-of-fold predictions):
  balanced accuracy [95% CI from 2000 class-stratified subject bootstraps], fold SD, accuracy, sensitivity and
  specificity (impaired = positive), PPV, NPV, F1 of the impaired class, macro-F1,
  ROC-AUC of the continuous score [same bootstrap CI] (classifier decision value / RF probability; for moca6m
  minus the predicted score, so auc = auc_score_vs_class),
  per-site balanced accuracy, summed confusion matrix; moca6m also MAE, R^2, Spearman and the AUC of the
  predicted score against the true 6-month class.
  Permutation p: n_permutations label shuffles WITHIN SITE; the whole pipeline (inner CV included) is refitted.
  The encoders are label-free, so they are not refitted. Holm correction over the 4 models of a task.

Usage:  conda run -n vci-fhnn python scripts/aim2_classify.py --task current [--n-perm 1000] [--jobs -1]
        conda run -n vci-fhnn python scripts/aim2_classify.py --task moca6m
Output (results/aim2/):
  aim2_fhnn_predictions_<task>.csv   LOCAL ONLY (subject keys and labels)
  aim2_fhnn_summary_<task>.csv       aggregate metrics for each model (and the references for moca6m)
  aim2_fhnn_confusion_<task>.csv     summed confusion matrices
  aim2_fhnn_perm_null_<task>.csv     the permutation null of balanced accuracy for each model
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, r2_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fhnn_data import INTERIM, ROOT, band_path, band_tag, load_config   # noqa: E402
from src.subnetworks import FEATURE_SETS, make_features, subnetwork_indices   # noqa: E402

LAMS, CS_SVM = [0.1, 0.3, 1, 3, 10], [0.1, 1, 10]
CS_LR, ALPHAS = [0.01, 0.1, 1, 10], [0.1, 1, 10, 100]
CUT = 25.5                                  # a predicted score that rounds to >= 26 counts as normal
MODEL_IDS = {"M3_product_distance_kernel_SVM": "M3", "M1_radii_RF": "M1", "M4_tangent_logreg": "M4",
             "M2_radii_RBF_SVM": "M2"}


# ----------------------------------------------------------------------------- one model, one fold
def _inner(task):
    return StratifiedKFold(3, shuffle=True, random_state=0) if task == "current" else KFold(3, shuffle=True, random_state=0)


def _clf_score(est, X) -> np.ndarray:
    """Continuous score of a fitted classifier, higher = more likely impaired (for the AUC only)."""
    return est.predict_proba(X)[:, 1] if isinstance(est, RandomForestClassifier) else est.decision_function(X)


def fit_predict(model: str, task: str, F: dict, tr: np.ndarray, te: np.ndarray, y: np.ndarray):
    """Fit on tr, return (prediction, score) for te.

    prediction: class labels (current) or 6-month scores (moca6m).
    score: higher = more likely impaired (classifier decision value / probability; -prediction for moca6m)."""
    clf = task == "current"
    ytr = y[tr]
    if not clf:
        mu, sd = ytr.mean(), ytr.std() or 1.0
        ytr = (ytr - mu) / sd
    scoring = "balanced_accuracy" if clf else "neg_mean_absolute_error"
    inner = _inner(task)
    if model == "M3":
        D = F["D"]
        Dtr = D[np.ix_(tr, tr)]
        med = np.median(Dtr[np.triu_indices(len(tr), 1)])
        best = None
        for lam in LAMS:
            Ktr = np.exp(-lam * Dtr / med)
            est = SVC(kernel="precomputed", class_weight="balanced") if clf else SVR(kernel="precomputed")
            gs = GridSearchCV(est, {"C": CS_SVM}, cv=inner, scoring=scoring).fit(Ktr, ytr)
            if best is None or gs.best_score_ > best[0] + 1e-12:
                best = (gs.best_score_, lam, gs.best_estimator_)
        _, lam, est = best
        Xte = np.exp(-lam * D[np.ix_(te, tr)] / med)
    elif model == "M1":
        est = (RandomForestClassifier(500, class_weight="balanced", random_state=0, n_jobs=1) if clf
               else RandomForestRegressor(500, random_state=0, n_jobs=1))
        est.fit(F["radii"][tr], ytr)
        Xte = F["radii"][te]
    elif model == "M4":
        X = F["tangent"]
        if clf:
            pipe, grid = Pipeline([("s", StandardScaler()), ("m", LogisticRegression(class_weight="balanced", max_iter=5000))]), {"m__C": CS_LR}
        else:
            pipe, grid = Pipeline([("s", StandardScaler()), ("m", Ridge())]), {"m__alpha": ALPHAS}
        est = GridSearchCV(pipe, grid, cv=inner, scoring=scoring).fit(X[tr], ytr)
        Xte = X[te]
    elif model == "M2":
        X = F["radii"]
        m = SVC(kernel="rbf", gamma="scale", class_weight="balanced") if clf else SVR(kernel="rbf", gamma="scale")
        pipe = Pipeline([("s", StandardScaler()), ("m", m)])
        est = GridSearchCV(pipe, {"m__C": CS_SVM}, cv=inner, scoring=scoring).fit(X[tr], ytr)
        Xte = X[te]
    else:
        raise ValueError(model)
    pred = est.predict(Xte)
    if clf:
        return pred, _clf_score(est.best_estimator_ if isinstance(est, GridSearchCV) else est, Xte)
    pred = pred * sd + mu
    return pred, -pred


def run_cv(model, task, feats, folds, y):
    """Out-of-fold (predictions, scores) over the 5 outer folds (fold k uses encoder k's features)."""
    out, sc = np.zeros(len(y), float), np.zeros(len(y), float)
    for k in sorted(set(folds)):
        te, tr = np.where(folds == k)[0], np.where(folds != k)[0]
        out[te], sc[te] = fit_predict(model, task, feats[k], tr, te, y)
    return out, sc


def to_class(task, pred):
    """Impaired = 1. moca6m: the predicted score below 25.5 (rounds to <= 25) is impaired."""
    return pred.astype(int) if task == "current" else (pred < CUT).astype(int)


def perm_once(seed, models, task, feats, folds, y, sites, yclass):
    rng = np.random.default_rng(seed)
    yp = y.copy()
    for s in np.unique(sites):
        idx = np.where(sites == s)[0]
        yp[idx] = y[rng.permutation(idx)]
    ypc = yp.astype(int) if task == "current" else (yp < CUT).astype(int)
    res = {}
    for m in models:
        p, _ = run_cv(m, task, feats, folds, yp)
        res[m] = balanced_accuracy_score(ypc, to_class(task, p))
        if task != "current":
            res[m + "_mae"] = mean_absolute_error(yp, p)
    return res


# ----------------------------------------------------------------------------- statistics
def boot_ba(yc, pc, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    i0, i1 = np.where(yc == 0)[0], np.where(yc == 1)[0]
    out = np.empty(B)
    for b in range(B):
        idx = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        out[b] = balanced_accuracy_score(yc[idx], pc[idx])
    return np.percentile(out, [2.5, 97.5])


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def class_metrics(yc, pc, folds, sites):
    m = {"n": len(yc), "n_impaired": int(yc.sum()), "n_normal": int((yc == 0).sum()),
         "balanced_accuracy": balanced_accuracy_score(yc, pc), "accuracy": accuracy_score(yc, pc),
         "macro_f1": f1_score(yc, pc, average="macro")}
    lo, hi = boot_ba(yc, pc)
    m["ba_ci_lo"], m["ba_ci_hi"] = lo, hi
    fb = [balanced_accuracy_score(yc[folds == k], pc[folds == k]) for k in sorted(set(folds))
          if len(set(yc[folds == k])) == 2]
    m["ba_fold_sd"] = float(np.std(fb, ddof=1))
    for s in np.unique(sites):
        i = sites == s
        m[f"ba_{s}"] = balanced_accuracy_score(yc[i], pc[i]) if len(set(yc[i])) == 2 else np.nan
    tn, fp, fn, tp = confusion_matrix(yc, pc, labels=[0, 1]).ravel()
    m.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
              "sensitivity": tp / (tp + fn) if tp + fn else np.nan,          # impaired = positive class
              "specificity": tn / (tn + fp) if tn + fp else np.nan,
              "ppv": tp / (tp + fp) if tp + fp else np.nan,                  # precision of "impaired"
              "npv": tn / (tn + fn) if tn + fn else np.nan,
              "f1_impaired": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan})
    return m


def auc_metrics(yc, score, B=2000, seed=0) -> dict:
    """ROC-AUC of a continuous score (higher = impaired) with a 95% CI from the same class-stratified bootstrap."""
    rng = np.random.default_rng(seed)
    i0, i1 = np.where(yc == 0)[0], np.where(yc == 1)[0]
    bs = [roc_auc_score(yc[i], score[i]) for i in
          (np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))] for _ in range(B))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"auc": roc_auc_score(yc, score), "auc_ci_lo": lo, "auc_ci_hi": hi}


def score_metrics(y, pred, yc):
    return {"mae": mean_absolute_error(y, pred), "r2": r2_score(y, pred), "spearman": spearmanr(y, pred).statistic,
            "auc_score_vs_class": roc_auc_score(yc, -pred)}        # lower predicted score = more likely impaired


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", choices=["current", "moca6m"], required=True)
    ap.add_argument("--n-perm", type=int, default=None, help="default: config aim2.n_permutations")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--band", default=None)
    ap.add_argument("--features", choices=FEATURE_SETS, default="all",
                    help="all = 90 ROIs (default); subnet_means / subnet_regions = Baker 2024 subnetworks only "
                         "(src/subnetworks.py); output in results/aim2[/<band>]/<features>/")
    a = ap.parse_args()
    t0 = time.time()
    cfg = load_config()
    n_perm = a.n_perm if a.n_perm is not None else int(cfg["aim2"]["n_permutations"])
    models = [MODEL_IDS[m] for m in cfg["aim2"]["models"]]
    primary = MODEL_IDS[cfg["aim2"]["primary"]]

    E = np.load(INTERIM / f"aim2_embeddings_{band_tag(cfg, a.band)}.npz", allow_pickle=True)
    lab = pd.read_csv(ROOT / "data" / "labels" / "labels.csv")
    L = pd.DataFrame({"subject_key": E["subject_key"], "site": E["site"], "fold": E["fold"]}).merge(
        lab[["subject_key", "moca_1m", "moca_6m"]], on="subject_key", how="left")
    keep = L.moca_1m.notna().values if a.task == "current" else L.moca_6m.notna().values
    idx = np.where(keep)[0]
    L = L.iloc[idx].reset_index(drop=True)
    if a.features == "all":
        feats = {k: {"radii": E["radii"][k - 1][idx], "tangent": E["tangent"][k - 1][idx],
                     "D": E["D"][k - 1][np.ix_(idx, idx)]} for k in range(1, E["D"].shape[0] + 1)}
    else:
        nets = subnetwork_indices(INTERIM / "roi_labels.txt")
        feats = {k: make_features(E["radii"][k - 1][idx], E["tangent"][k - 1][idx],
                                  E["Z"][k - 1][idx].astype(np.float64), nets, a.features)
                 for k in range(1, E["D"].shape[0] + 1)}
        print(f"features {a.features}: " + ", ".join(f"{n} {v.shape}" for n, v in feats[1].items()), flush=True)
    folds, sites = L.fold.values.astype(int), L.site.values.astype(str)
    if a.task == "current":
        y = (L.moca_1m.values < 26).astype(int)
        yc = y
    else:
        y = L.moca_6m.values.astype(float)
        yc = (y < 26).astype(int)
    print(f"task {a.task}: n = {len(y)}, impaired {int(yc.sum())}, normal {int((yc == 0).sum())}, "
          f"per fold {dict(pd.Series(folds).value_counts().sort_index())}", flush=True)

    # ---- observed
    preds, scores, rows = {}, {}, []
    for m in models:
        p, s = run_cv(m, a.task, feats, folds, y)
        preds[m], scores[m] = p, s
        r = {"model": m, "priority": models.index(m) + 1, "primary": m == primary,
             **class_metrics(yc, to_class(a.task, p), folds, sites), **auc_metrics(yc, s)}
        if a.task == "moca6m":
            r.update(score_metrics(y, p, yc))
        rows.append(r)
        print(f"  {m}: balanced accuracy {r['balanced_accuracy']:.3f} [{r['ba_ci_lo']:.3f}, {r['ba_ci_hi']:.3f}]"
              + (f", MAE {r['mae']:.2f}" if a.task == "moca6m" else ""), flush=True)

    # ---- permutation null (within site, whole pipeline refitted)
    cores = os.cpu_count() if a.jobs == -1 else a.jobs
    null = Parallel(n_jobs=cores)(delayed(perm_once)(10_000 + i, models, a.task, feats, folds, y, sites, yc)
                                  for i in range(n_perm)) if n_perm else []
    nd = pd.DataFrame(null)
    for r in rows:
        m = r["model"]
        r["perm_p"] = float((1 + (nd[m] >= r["balanced_accuracy"]).sum()) / (1 + len(nd))) if n_perm else np.nan
        r["null_ba_mean"] = float(nd[m].mean()) if n_perm else np.nan
        r["null_ba_95"] = float(nd[m].quantile(0.95)) if n_perm else np.nan
        if a.task == "moca6m" and n_perm:
            r["perm_p_mae"] = float((1 + (nd[m + "_mae"] <= r["mae"]).sum()) / (1 + len(nd)))
    hp = holm([r["perm_p"] for r in rows]) if n_perm else [np.nan] * len(rows)
    for r, h in zip(rows, hp):
        r["holm_p"] = h

    # ---- reference rows for moca6m (use the 1-month MoCA; not in Holm)
    if a.task == "moca6m":
        m1 = L.moca_1m.values.astype(float)
        cf = (m1 < 26).astype(int)
        # AUC of the carry-forward reference = AUC of the 1-month MoCA itself (lower = impaired)
        rows.append({"model": "ref_carry_forward_1m_class", **class_metrics(yc, cf, folds, sites), **auc_metrics(yc, -m1)})
        lr = np.zeros(len(y))
        for k in sorted(set(folds)):
            te, tr = folds == k, folds != k
            lr[te] = LinearRegression().fit(m1[tr, None], y[tr]).predict(m1[te, None])
        rows.append({"model": "ref_linreg_1m_moca", **class_metrics(yc, to_class(a.task, lr), folds, sites),
                     **auc_metrics(yc, -lr), **score_metrics(y, lr, yc)})
        preds["ref_linreg_1m_moca"], scores["ref_linreg_1m_moca"] = lr, -lr

    out = band_path(ROOT / "results" / "aim2", cfg, a.band)
    if a.features != "all":
        out = out / a.features
    out.mkdir(parents=True, exist_ok=True)
    sm = pd.DataFrame(rows)
    sm.insert(0, "task", a.task)
    sm.to_csv(out / f"aim2_fhnn_summary_{a.task}.csv", index=False)
    sm[["task", "model", "tn", "fp", "fn", "tp"]].to_csv(out / f"aim2_fhnn_confusion_{a.task}.csv", index=False)
    if n_perm:
        nd.to_csv(out / f"aim2_fhnn_perm_null_{a.task}.csv", index=False)
    pr = L[["subject_key", "site", "fold"]].copy()
    pr["true_class_impaired"] = yc
    if a.task == "moca6m":
        pr["true_moca_6m"] = y
    for m, p in preds.items():
        pr[f"pred_{m}"] = p
        pr[f"pred_class_{m}"] = to_class(a.task, p)
        pr[f"score_{m}"] = scores[m]                                            # higher = more likely impaired
    pr.to_csv(out / f"aim2_fhnn_predictions_{a.task}.csv", index=False)        # LOCAL ONLY

    cols = ["model", "balanced_accuracy", "ba_ci_lo", "ba_ci_hi", "ba_fold_sd", "auc", "auc_ci_lo", "auc_ci_hi",
            "sensitivity", "specificity", "ppv", "npv", "accuracy", "f1_impaired", "macro_f1", "perm_p", "holm_p"]
    if a.task == "moca6m":
        cols += ["mae", "r2"]
    pd.set_option("display.width", 220)
    print("\n" + sm[[c for c in cols if c in sm]].round(3).to_string(index=False))
    print("\nper site:\n" + sm[["model"] + [c for c in sm if c.startswith("ba_") and c not in ("ba_ci_lo", "ba_ci_hi", "ba_fold_sd")]
                                ].round(3).to_string(index=False))
    print("\nconfusion (rows true normal/impaired):\n" + sm[["model", "tn", "fp", "fn", "tp"]].to_string(index=False))
    print(f"\npermutations: {n_perm}; minutes {(time.time() - t0) / 60:.1f}")
    (out / f"aim2_fhnn_run_{a.task}.json").write_text(json.dumps(
        {"task": a.task, "features": a.features, "n_perm": n_perm, "models": models, "primary": primary,
         "cut": CUT if a.task == "moca6m" else None,
         "minutes": round((time.time() - t0) / 60, 2)}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
