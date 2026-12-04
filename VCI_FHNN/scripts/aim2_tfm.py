"""Aim 2, exploratory: tabular foundation models (TFMs) for the MoCA score tasks (user request 2026-11-29).

A TFM is a pretrained transformer that predicts by in-context learning: fit() stores the training rows, predict() runs
one forward pass. No gradient training, no fine-tuning, no inner-CV grid (default settings, fixed seed 0).
It is EXPLORATORY and post hoc: it was planned after the results of aim2_classify.py and aim2_explore.py were known.

The protocol is the same as aim2_explore.py, so the results join its tables and its max-T test:
  tasks        current_reg (1-month MoCA, 71 subjects) and moca6m (6-month MoCA, 52 subjects); impaired if the
               prediction is < 25.5, scored against the class MoCA <= 25.
  folds        the 5 outer folds of the Aim 2 embeddings (fold column); fold k of fhnn_tan uses encoder k.
  target       standardised with the mean and SD of the training rows of each fold.
  metrics      class_metrics / auc_metrics / score_metrics of aim2_classify.py (BA, AUC with bootstrap CIs, MAE, R2).
  permutation  n_perm within-site label shuffles with seeds 20000 + i (the seeds of aim2_explore.py), whole pipeline
               refitted. perm_p = per-model p, maxT_p = max-T p over the specs of this model,
               maxT_all_p = max-T p over aim2_explore.py families base, new, extra AND this model (needs n_perm 200).
Feature sets (TFMs are made for at most a few hundred features, so the 4005 raw edges are not used directly):
  subnet_alpha, subnet_ab, graph_alpha, fhnn_tan (as aim2_explore.py), and
  pca20_edges_alpha = standardise -> PCA(20) of the alpha edges, both fitted on the training rows of each fold.

Each model is an adapter module scripts/tfm_models/<name>.py with:
  INFO = {...}                          package, version, checkpoint id, license (written to the run JSON)
  make_regressor(seed, device) -> obj   an object with fit(X, y) and predict(X) (float32 numpy in and out).
                                        Weights may come only from the official repository of the model; no cloud
                                        inference API (the data must stay on this machine).

Usage (run in the env of the model, not vci-fhnn):
  python scripts/aim2_tfm.py --model tabpfn --task moca6m [--n-perm 200] [--jobs 2] [--device cuda] [--out DIR]
Output (results/aim2/explore/ unless --out): explore_summary_<task>_tfm_<model>.csv, explore_perm_null_..csv,
  explore_run_..json, explore_predictions_..csv (LOCAL ONLY: subject keys).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from src.fhnn_data import INTERIM, ROOT, load_config        # noqa: E402
from src.subnetworks import subnetwork_indices              # noqa: E402
from aim2_classify import auc_metrics, class_metrics, score_metrics   # noqa: E402
from aim2_explore import CUT, build_features, get_X        # noqa: E402

TFM_FEATURES = ("subnet_alpha", "subnet_ab", "graph_alpha", "fhnn_tan", "pca20_edges_alpha")
SEED = 0
warnings.filterwarnings("ignore", category=FutureWarning)


def load_task(task: str):
    """The subjects, labels, folds and features of aim2_explore.py main() for a regression task."""
    load_config()
    Ea = np.load(INTERIM / "aim2_embeddings_alpha.npz", allow_pickle=True)
    Et = np.load(INTERIM / "aim2_embeddings_theta.npz", allow_pickle=True)
    assert (Ea["subject_key"] == Et["subject_key"]).all() and (Ea["fold"] == Et["fold"]).all()
    lab = pd.read_csv(ROOT / "data" / "labels" / "labels.csv")
    L = pd.DataFrame({"subject_key": Ea["subject_key"], "site": Ea["site"], "fold": Ea["fold"]}).merge(
        lab[["subject_key", "moca_1m", "moca_6m"]], on="subject_key", how="left")
    keep = (L.moca_6m.notna() if task == "moca6m" else L.moca_1m.notna()).values
    idx = np.where(keep)[0]
    L = L.iloc[idx].reset_index(drop=True)
    rows = Ea["row"][idx]
    nets = subnetwork_indices(INTERIM / "roi_labels.txt")
    plv = {b: np.load(INTERIM / f"plv_{b}.npy")[rows] for b in ("alpha", "theta")}
    F = build_features(plv, nets)
    E = {"tangent": Ea["tangent"][:, idx], "radii": Ea["radii"][:, idx]}
    y = (L.moca_6m if task == "moca6m" else L.moca_1m).values.astype(float)
    yc = (y < 26).astype(int)
    return L, y, yc, L.fold.values.astype(int), L.site.values.astype(str), F, E


def fold_X(fs: str, k: int, tr: np.ndarray, te: np.ndarray, F: dict, E: dict):
    """(X train, X test) of feature set fs in fold k (0-based). PCA sets are fitted on the training rows only."""
    if fs.startswith("pca"):
        head, base = fs.split("_", 1)
        X = get_X(base, k, F, E)
        pipe = make_pipeline(StandardScaler(), PCA(int(head[3:]), random_state=0)).fit(X[tr])
        return pipe.transform(X[tr]), pipe.transform(X[te])
    X = get_X(fs, k, F, E)
    return X[tr], X[te]


def run_cv(model: str, fs: str, folds, y, F, E, device: str) -> np.ndarray:
    if str(HERE) not in sys.path:                     # permutation workers
        sys.path.insert(0, str(HERE))
    ad = importlib.import_module(f"tfm_models.{model}")
    pred = np.zeros(len(y))
    for k in sorted(set(folds)):
        te, tr = np.where(folds == k)[0], np.where(folds != k)[0]
        Xtr, Xte = fold_X(fs, k - 1, tr, te, F, E)
        mu, sd = y[tr].mean(), y[tr].std() or 1.0
        est = ad.make_regressor(SEED, device)
        est.fit(Xtr.astype(np.float32), ((y[tr] - mu) / sd).astype(np.float32))
        pred[te] = np.asarray(est.predict(Xte.astype(np.float32)), dtype=float).ravel() * sd + mu
    return pred


def perm_once(seed, model, specs, folds, y, sites, F, E, device):
    """The same shuffle as aim2_explore.perm_once (regression branch) for seed, refitted for every spec."""
    rng = np.random.default_rng(seed)
    yp = y.copy()
    for s in np.unique(sites):
        i = np.where(sites == s)[0]
        yp[i] = y[rng.permutation(i)]
    ypc = (yp < 26).astype(int)
    return {f"{fs}|{model}": balanced_accuracy_score(ypc, (run_cv(model, fs, folds, yp, F, E, device) < CUT)
                                                     .astype(int)) for fs in specs}


def explore_joint_null(task: str, n: int) -> np.ndarray | None:
    """Best null BA over aim2_explore.py families base/new/extra for each shuffle (None if missing or other n)."""
    try:
        from aim2_explore_wiki_build import joint_max
        jm = joint_max(task)
    except SystemExit:
        return None
    return None if jm is None or len(jm) != n else jm.values


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="adapter module name in scripts/tfm_models/")
    ap.add_argument("--task", choices=["current_reg", "moca6m"], required=True)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=2, help="permutation workers (each loads the model)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", nargs="*", default=None, help="run only feature sets that contain a string")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "aim2" / "explore")
    a = ap.parse_args()
    t0 = time.time()
    ad = importlib.import_module(f"tfm_models.{a.model}")

    L, y, yc, folds, sites, F, E = load_task(a.task)
    specs = [fs for fs in TFM_FEATURES if not a.only or any(o in fs for o in a.only)]
    print(f"model {a.model}, task {a.task}: n = {len(y)}, impaired {int(yc.sum())}, device {a.device}", flush=True)

    res, preds = [], {}
    for fs in specs:
        t1 = time.time()
        p = run_cv(a.model, fs, folds, y, F, E, a.device)
        name = f"{fs}|{a.model}"
        preds[name] = p
        r = {"model": name, "features": fs, "estimator": a.model,
             **class_metrics(yc, (p < CUT).astype(int), folds, sites), **auc_metrics(yc, -p),
             **score_metrics(y, p, yc)}
        res.append(r)
        print(f"  {name:34s} MAE {r['mae']:.2f} R2 {r['r2']:.2f}  BA {r['balanced_accuracy']:.3f} "
              f"AUC {r['auc']:.3f}  ({time.time() - t1:.0f}s)", flush=True)

    if a.n_perm:
        print(f"permutations: {a.n_perm} on {a.jobs} workers ...", flush=True)
        null = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(perm_once)(20_000 + i, a.model, specs, folds, y, sites,
                                                                       F, E, a.device) for i in range(a.n_perm)))
        mx = null.max(axis=1).values
        ej = explore_joint_null(a.task, a.n_perm)
        mx_all = None if ej is None else np.maximum(mx, ej)
        for r in res:
            ba = r["balanced_accuracy"]
            r["perm_p"] = float((1 + (null[r["model"]] >= ba).sum()) / (1 + len(null)))
            r["maxT_p"] = float((1 + (mx >= ba).sum()) / (1 + len(null)))
            r["maxT_all_p"] = float("nan") if mx_all is None else float((1 + (mx_all >= ba).sum()) / (1 + len(null)))
            r["null_ba_95"] = float(null[r["model"]].quantile(0.95))

    a.out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.task}_tfm_{a.model}" + ("_" + "_".join(a.only) if a.only else "")
    sm = pd.DataFrame(res)
    sm.insert(0, "task", a.task)
    sm.to_csv(a.out / f"explore_summary_{tag}.csv", index=False)
    if a.n_perm:
        null.to_csv(a.out / f"explore_perm_null_{tag}.csv", index=False)
    pr = L[["subject_key", "site", "fold"]].copy()
    pr["true_class_impaired"] = yc
    for name, p in preds.items():
        pr[f"pred_{name}"] = p
    pr.to_csv(a.out / f"explore_predictions_{tag}.csv", index=False)          # LOCAL ONLY

    cols = ["model", "mae", "r2", "balanced_accuracy", "auc", "perm_p", "maxT_p", "maxT_all_p"]
    pd.set_option("display.width", 250)
    print("\n" + sm.sort_values("mae")[[c for c in cols if c in sm]].round(3).to_string(index=False))
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        tv = torch.__version__
    except Exception:                                  # no torch, or a broken CPU build (vci-fhnn)
        gpu, tv = None, None
    (a.out / f"explore_run_{tag}.json").write_text(json.dumps(
        {"task": a.task, "family": f"tfm_{a.model}", "n_perm": a.n_perm, "jobs": a.jobs, "device": a.device,
         "specs": [f"{fs}|{a.model}" for fs in specs], "seed": SEED, "info": getattr(ad, "INFO", {}),
         "python": platform.python_version(), "torch": tv, "gpu": gpu,
         "minutes": round((time.time() - t0) / 60, 2)}, indent=2), encoding="utf-8")
    print(f"\nminutes {(time.time() - t0) / 60:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
