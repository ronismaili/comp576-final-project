"""Aim 2 improvement, step 2: COPY of aim2_classify_gcn.py (left untouched) that reads the embeddings of improve_aim2_embed.py.

Differences from the original: the embedding file is chosen with --exp / --feat (emb_<exp>_<band>_s<seed>_<feat>.npz, written by
improve_aim2_embed.py) instead of the hidden-size naming, and outputs are written as improve_aim2_* so nothing existing is overwritten.
Everything else (subjects, folds, grids, models, permutations, Holm, references) is the original code. The pre-specification for the
improvement track is in IMPROVEMENT_LOG.md ("A2 pre-specification"); the text below is the original one, kept for the protocol details.

ORIGINAL PRE-SPECIFICATION (written before any full run; the choices below were not changed after seeing results)
  Pipeline   exactly that of VCI_FHNN/scripts/aim2_classify.py, whose functions are imported and used unchanged:
             same subjects (71 for the 1-month class, 52 for the 6-month score), same 5 outer folds (fold k uses encoder k),
             same inner 3-fold CV and grids, same class-stratified bootstrap CIs, same within-site permutation scheme with
             the same shuffle seeds (10000 + i), 1000 permutations of the whole pipeline, Holm correction over the 4 models.
  Models     the Euclidean analogues of M1-M4 on the GCN features of aim2_embed_gcn.py:
               M3 product Euclidean distance -> exponential kernel -> SVM/SVR      (primary, as in the hyperbolic arm)
               M1 region norms -> random forest      M4 coordinates -> logistic regression / ridge
               M2 region norms -> RBF SVM/SVR
             Tasks: "current" = classify the 1-month MoCA class (impaired <= 25); "moca6m" = regress the 6-month MoCA score
             from the visit-1 graph, impaired when the prediction is < 25.5.
  Encoders   PRIMARY: hidden 128 (12035 parameters; the hyperbolic arm's Aim 2 used its 12169-parameter tuned encoders),
             seed 0, baseline hyperparameters, trained on VCI+MCI. Seeds 1 and 2 and hidden 24 are stability checks
             (no permutation test; BA and AUC only).
  Families   one Holm family of 4 models for each task and band (alpha, theta). No further correction across bands/tasks;
             this is stated in the write-up. The primary confirmatory result is the Holm-corrected p of each model.
  References (descriptive; NOT in the Holm family; chosen post hoc by the hyperbolic arm, so the raw-graph rows are optimistic)
             moca6m: the 1-month MoCA alone (carry forward the class; linear regression on the 1-month score)
             both tasks: raw PLV graph metrics of the visit-1 connectivity (strength + weighted clustering + 4 global
             values, no embedding) with histogram gradient boosting and a random forest, fixed settings as in aim2_explore.py.
             They get uncorrected permutation p-values with the same shuffles.
  Checks     the encoders never saw a test subject or a label (asserted in aim2_embed_gcn.py).

Usage (from euclidean_gcn/):
  .venv\\Scripts\\python.exe scripts\\improve_aim2_classify.py --exp A2_P --feat inv --band Alpha --task current [--n-perm 1000]
Output: results/improve_aim2_<exp>_<band>_s<seed>_<feat>_<task>.csv  (aggregate only)
        runs/improve/aim2/pred_<exp>_<band>_s<seed>_<feat>_<task>.csv  (LOCAL ONLY: subject keys and labels)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")          # one thread per worker: the workers run in parallel
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse   # noqa: E402
import sys   # noqa: E402
import time   # noqa: E402
from pathlib import Path   # noqa: E402

HERE = Path(__file__).resolve().parent
VCI_FHNN = HERE.parents[1] / "VCI_FHNN"
os.environ["PYTHONPATH"] = os.pathsep.join([str(VCI_FHNN / "scripts"), str(VCI_FHNN), os.environ.get("PYTHONPATH", "")])

import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402
from joblib import Parallel, delayed   # noqa: E402
from sklearn.linear_model import LinearRegression   # noqa: E402
from sklearn.metrics import balanced_accuracy_score   # noqa: E402

sys.path.insert(0, str(VCI_FHNN))
sys.path.insert(0, str(VCI_FHNN / "scripts"))
from src.fhnn_data import INTERIM, ROOT, band_tag, load_config   # noqa: E402
from src.subnetworks import subnetwork_indices   # noqa: E402
import aim2_classify as C   # noqa: E402  (the hyperbolic arm's pipeline, used unchanged)
import aim2_explore as X   # noqa: E402  (raw-connectivity features and model settings, used unchanged)

OUT = HERE.parent
RUNS, RES = OUT / "runs" / "improve" / "aim2", OUT / "results"
SEED0 = 10_000                                           # permutation seed offset of aim2_classify.py


# ----------------------------------------------------------------------------- reference rows on raw graph metrics
def fit_ref(mtype, task, Xm, tr, te, y):
    clf = task == "current"
    ytr = y[tr].astype(float)
    if not clf:
        mu, sd = ytr.mean(), ytr.std() or 1.0
        ytr = (ytr - mu) / sd
    est, _ = X.make_model(mtype, clf)
    est.fit(Xm[tr], ytr.astype(int) if clf else ytr)
    if clf:
        prob = est.predict_proba(Xm[te])[:, 1]
        return est.predict(Xm[te]), prob
    pred = est.predict(Xm[te]) * sd + mu
    return pred, -pred


def run_cv_ref(mtype, task, Xm, folds, y):
    pred, score = np.zeros(len(y)), np.zeros(len(y))
    for k in sorted(set(folds)):
        te, tr = np.where(folds == k)[0], np.where(folds != k)[0]
        pred[te], score[te] = fit_ref(mtype, task, Xm, tr, te, y)
    return pred, score


def perm_ref(seed, mtypes, task, Xm, folds, y, sites):
    rng = np.random.default_rng(seed)
    yp = y.copy()
    for s in np.unique(sites):
        idx = np.where(sites == s)[0]
        yp[idx] = y[rng.permutation(idx)]
    ypc = yp.astype(int) if task == "current" else (yp < C.CUT).astype(int)
    return {m: balanced_accuracy_score(ypc, C.to_class(task, run_cv_ref(m, task, Xm, folds, yp)[0])) for m in mtypes}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--band", default="Alpha")
    ap.add_argument("--task", choices=["current", "moca6m"], required=True)
    ap.add_argument("--exp", required=True, help="encoder experiment, e.g. A2_P or A2_T")
    ap.add_argument("--feat", choices=["orig", "inv"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--no-references", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    cfg = load_config()
    tag = band_tag(cfg, a.band)
    models = [C.MODEL_IDS[m] for m in cfg["aim2"]["models"]]
    primary = C.MODEL_IDS[cfg["aim2"]["primary"]]
    name = f"{a.exp}_{tag}_s{a.seed}_{a.feat}"

    E = np.load(RUNS / f"emb_{name}.npz", allow_pickle=True)
    lab = pd.read_csv(ROOT / "data" / "labels" / "labels.csv")
    S = pd.DataFrame({"subject_key": E["subject_key"], "site": E["site"], "fold": E["fold"], "row": E["row"]}).merge(
        lab[["subject_key", "moca_1m", "moca_6m"]], on="subject_key", how="left")
    keep = S.moca_1m.notna().values if a.task == "current" else S.moca_6m.notna().values
    idx = np.where(keep)[0]
    S = S.iloc[idx].reset_index(drop=True)
    feats = {k: {"radii": E["radii"][k - 1][idx], "tangent": E["tangent"][k - 1][idx],
                 "D": E["D"][k - 1][np.ix_(idx, idx)]} for k in range(1, E["D"].shape[0] + 1)}
    folds, sites = S.fold.values.astype(int), S.site.values.astype(str)
    if a.task == "current":
        y = (S.moca_1m.values < 26).astype(int)
        yc = y
    else:
        y = S.moca_6m.values.astype(float)
        yc = (y < 26).astype(int)
    print(f"{a.exp} {a.feat} {tag} seed{a.seed} task {a.task}: n = {len(y)}, impaired {int(yc.sum())}, normal {int((yc == 0).sum())}, "
          f"per fold {dict(pd.Series(folds).value_counts().sort_index())}", flush=True)

    # ---- observed (the hyperbolic arm's functions)
    preds, scores, rows = {}, {}, []
    for m in models:
        p, s = C.run_cv(m, a.task, feats, folds, y)
        preds[m], scores[m] = p, s
        r = {"model": m, "priority": models.index(m) + 1, "primary": m == primary,
             **C.class_metrics(yc, C.to_class(a.task, p), folds, sites), **C.auc_metrics(yc, s)}
        if a.task == "moca6m":
            r.update(C.score_metrics(y, p, yc))
        rows.append(r)
        print(f"  {m}: balanced accuracy {r['balanced_accuracy']:.3f} [{r['ba_ci_lo']:.3f}, {r['ba_ci_hi']:.3f}]  AUC {r['auc']:.3f}"
              + (f", MAE {r['mae']:.2f}" if a.task == "moca6m" else ""), flush=True)

    # ---- permutation null: whole pipeline refitted, labels shuffled within site, same seeds as the hyperbolic arm
    cores = os.cpu_count() if a.jobs == -1 else a.jobs
    null = Parallel(n_jobs=cores)(delayed(C.perm_once)(SEED0 + i, models, a.task, feats, folds, y, sites, yc)
                                  for i in range(a.n_perm)) if a.n_perm else []
    nd = pd.DataFrame(null)
    for r in rows:
        m = r["model"]
        r["perm_p"] = float((1 + (nd[m] >= r["balanced_accuracy"]).sum()) / (1 + len(nd))) if a.n_perm else np.nan
        r["null_ba_mean"] = float(nd[m].mean()) if a.n_perm else np.nan
        r["null_ba_95"] = float(nd[m].quantile(0.95)) if a.n_perm else np.nan
        if a.task == "moca6m" and a.n_perm:
            r["perm_p_mae"] = float((1 + (nd[m + "_mae"] <= r["mae"]).sum()) / (1 + len(nd)))
    hp = C.holm([r["perm_p"] for r in rows]) if a.n_perm else [np.nan] * len(rows)
    for r, h in zip(rows, hp):
        r["holm_p"] = h

    # ---- references (not in the Holm family)
    if a.task == "moca6m":
        m1 = S.moca_1m.values.astype(float)
        rows.append({"model": "ref_carry_forward_1m_class", **C.class_metrics(yc, (m1 < 26).astype(int), folds, sites),
                     **C.auc_metrics(yc, -m1)})
        lr = np.zeros(len(y))
        for k in sorted(set(folds)):
            te, tr = folds == k, folds != k
            lr[te] = LinearRegression().fit(m1[tr, None], y[tr]).predict(m1[te, None])
        rows.append({"model": "ref_linreg_1m_moca", **C.class_metrics(yc, C.to_class(a.task, lr), folds, sites),
                     **C.auc_metrics(yc, -lr), **C.score_metrics(y, lr, yc)})
        preds["ref_linreg_1m_moca"], scores["ref_linreg_1m_moca"] = lr, -lr
    if not a.no_references:
        nets = subnetwork_indices(INTERIM / "roi_labels.txt")
        plv = {b: np.load(INTERIM / f"plv_{b}.npy")[S.row.values] for b in ("alpha", "theta")}
        Xg = X.build_features(plv, nets)[f"graph_{tag}"]
        ref_models = ["hgb", "rf"]
        for mt in ref_models:
            p, s = run_cv_ref(mt, a.task, Xg, folds, y)
            preds[f"ref_graph_{tag}_{mt}"], scores[f"ref_graph_{tag}_{mt}"] = p, s
            r = {"model": f"ref_graph_{tag}_{mt}", **C.class_metrics(yc, C.to_class(a.task, p), folds, sites), **C.auc_metrics(yc, s)}
            if a.task == "moca6m":
                r.update(C.score_metrics(y, p, yc))
            rows.append(r)
        if a.n_perm:
            nd2 = pd.DataFrame(Parallel(n_jobs=cores)(delayed(perm_ref)(SEED0 + i, ref_models, a.task, Xg, folds, y, sites)
                                                      for i in range(a.n_perm)))
            for r in rows:
                for mt in ref_models:
                    if r["model"] == f"ref_graph_{tag}_{mt}":
                        r["perm_p"] = float((1 + (nd2[mt] >= r["balanced_accuracy"]).sum()) / (1 + len(nd2)))
                        r["null_ba_mean"], r["null_ba_95"] = float(nd2[mt].mean()), float(nd2[mt].quantile(0.95))

    RES.mkdir(exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    sm = pd.DataFrame(rows)
    sm.insert(0, "task", a.task)
    sm.insert(0, "seed", a.seed)
    sm.insert(0, "feat", a.feat)
    sm.insert(0, "experiment", a.exp)
    sm.insert(0, "band", tag)
    sm.to_csv(RES / f"improve_aim2_{name}_{a.task}.csv", index=False)
    if a.n_perm:
        nd.to_csv(RUNS / f"permnull_{name}_{a.task}.csv", index=False)
    pr = S[["subject_key", "site", "fold"]].copy()
    pr["true_class_impaired"] = yc
    if a.task == "moca6m":
        pr["true_moca_6m"] = y
    for m, p in preds.items():
        pr[f"pred_{m}"], pr[f"pred_class_{m}"], pr[f"score_{m}"] = p, C.to_class(a.task, p), scores[m]
    pr.to_csv(RUNS / f"pred_{name}_{a.task}.csv", index=False)

    cols = ["model", "balanced_accuracy", "ba_ci_lo", "ba_ci_hi", "auc", "auc_ci_lo", "auc_ci_hi", "sensitivity",
            "specificity", "f1_impaired", "perm_p", "holm_p"] + (["mae", "r2"] if a.task == "moca6m" else [])
    pd.set_option("display.width", 230)
    print("\n" + sm[[c for c in cols if c in sm]].round(3).to_string(index=False))
    print(f"\npermutations: {a.n_perm}; minutes {(time.time() - t0) / 60:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
