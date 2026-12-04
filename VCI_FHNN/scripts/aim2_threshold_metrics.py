"""Aim 2: every classification metric with a 95% CI, for every estimate, from the saved out-of-fold predictions.

Estimates (rows are tagged by the column `estimate`):
  protocol   results/aim2[/<band>]/aim2_fhnn_predictions_<task>.csv        (aim2_classify.py)
  nested     results/aim2[/<band>]/tune/<task>_nested_predictions.csv      (aim2_tune.py --nested)
  grid_best  results/aim2[/<band>]/tune/<task>_best_predictions.csv        (aim2_tune.py; OPTIMISTIC, selection bias)
All are local-only inputs. Nothing is refitted.

Metrics (impaired = positive class): balanced accuracy, sensitivity, specificity, accuracy, precision (PPV), NPV,
F1 of the impaired class, and ROC-AUC of the continuous score column score_<model> (higher = impaired) when the
file has it. CI: 2000 class-stratified bootstrap resamples of subjects (seed 0), as for the balanced accuracy in
aim2_classify.py. For task moca6m, the reference "carry forward the 1-month class" is rebuilt from labels.csv
(1-month MoCA < 26 = impaired; its AUC uses the 1-month MoCA itself), and impairment_accuracy compares the
predicted score with the true 6-month score at 26.

Usage:  conda run -n vci-fhnn python scripts/aim2_threshold_metrics.py --task moca6m [--band Theta]
Output: results/aim2[/<band>]/aim2_threshold_metrics_<task>.csv   (aggregate only)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fhnn_data import band_path, load_config   # noqa: E402
from src.aim2_outputs import SOURCES, models_for   # noqa: E402

RES = ROOT / "results" / "aim2"   # results/aim2/<band>/ with --band <alternative band>
CUT26 = 26.0
METRICS = ["balanced_accuracy", "sensitivity", "specificity", "accuracy", "precision", "npv", "f1_impaired"]


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    tp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 0) & (y == 1)).sum())
    tn, fp = int(((p == 0) & (y == 0)).sum()), int(((p == 1) & (y == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    return {"balanced_accuracy": (sens + spec) / 2, "sensitivity": sens, "specificity": spec,
            "accuracy": (tp + tn) / len(y), "precision": tp / (tp + fp) if tp + fp else np.nan,
            "npv": tn / (tn + fn) if tn + fn else np.nan,
            "f1_impaired": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan}


def one_estimate(est: str, pr: pd.DataFrame, task: str) -> list[dict]:
    y = pr.true_class_impaired.values.astype(int)
    preds = {c.replace("pred_class_", ""): pr[c].values.astype(int) for c in pr if c.startswith("pred_class_")}
    scores = {c.replace("score_", ""): pr[c].values.astype(float) for c in pr if c.startswith("score_")}
    values = {}
    if task == "moca6m":
        values = {c.replace("pred_", ""): pr[c].values.astype(float) for c in pr
                  if c.startswith("pred_") and not c.startswith("pred_class_")}
        if est == "protocol":
            lab = pd.read_csv(ROOT / "data" / "labels" / "labels.csv")[["subject_key", "moca_1m"]]
            m1 = pr[["subject_key"]].merge(lab, on="subject_key", how="left").moca_1m.values.astype(float)
            preds["ref_carry_forward_1m_class"] = (m1 < 26).astype(int)
            values["ref_carry_forward_1m_class"] = m1
            scores["ref_carry_forward_1m_class"] = -m1
        if "true_moca_6m" in pr:
            true6 = pr.true_moca_6m.values.astype(float)
        else:   # older tune files do not store it: take it from labels.csv by subject key
            lab6 = pd.read_csv(ROOT / "data" / "labels" / "labels.csv")[["subject_key", "moca_6m"]]
            true6 = pr[["subject_key"]].merge(lab6, on="subject_key", how="left").moca_6m.values.astype(float)
            assert not np.isnan(true6).any(), "a subject of the moca6m task has no 6-month MoCA in labels.csv"
    rng = np.random.default_rng(0)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    boots = [np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))] for _ in range(2000)]
    rows = []
    for name, p in preds.items():
        r = {"task": task, "estimate": est, "model": name, "n": len(y), "n_impaired": int(y.sum()), **metrics(y, p)}
        bm = pd.DataFrame([metrics(y[b], p[b]) for b in boots])
        for k in METRICS:
            r[f"{k}_ci_lo"], r[f"{k}_ci_hi"] = (float(q) for q in np.nanpercentile(bm[k], [2.5, 97.5]))
        if name in scores:
            s = scores[name]
            r["auc"] = roc_auc_score(y, s)
            r["auc_ci_lo"], r["auc_ci_hi"] = (float(q) for q in np.percentile([roc_auc_score(y[b], s[b]) for b in boots],
                                                                             [2.5, 97.5]))
        if task == "moca6m" and name in values and true6 is not None:
            # impairment_accuracy: predicted score and true 6-month score on the same side of 26 (>= 26 = normal)
            v = values[name]
            hit = (v >= CUT26) == (true6 >= CUT26)
            r["impairment_accuracy"] = float(hit.mean())
            bi = [hit[b].mean() for b in boots]
            r["impairment_accuracy_ci_lo"], r["impairment_accuracy_ci_hi"] = (float(q) for q in np.percentile(bi, [2.5, 97.5]))
            r["n_pred_between_25p5_and_26"] = int(((v >= 25.5) & (v < CUT26)).sum())
        rows.append(r)
    return rows


def main() -> int:
    global RES
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", choices=["current", "moca6m"], required=True)
    ap.add_argument("--require-complete", action="store_true", help="require all three estimates and their model rows")
    ap.add_argument("--band", default=None, help="alternative band (e.g. Theta); default = the primary band")
    a = ap.parse_args()
    RES = band_path(RES, load_config(), a.band)
    rows = []
    for est, f in SOURCES.items():
        path = RES / f.format(task=a.task)
        if not path.exists():
            if a.require_complete:
                sys.exit(f"Missing {est} predictions: {path}")
            print(f"skip {est}: {path} not found")
            continue
        estimate_rows = one_estimate(est, pd.read_csv(path), a.task)
        if a.require_complete and {r["model"] for r in estimate_rows} != models_for(est, a.task):
            sys.exit(f"Incomplete {est} model predictions: {path}")
        rows.extend(estimate_rows)
    t = pd.DataFrame(rows)
    t.to_csv(RES / f"aim2_threshold_metrics_{a.task}.csv", index=False)
    pd.set_option("display.width", 250)
    show = ["estimate", "model", "balanced_accuracy", "auc", "auc_ci_lo", "auc_ci_hi", "sensitivity", "specificity",
            "precision", "npv", "f1_impaired"]
    print(t[[c for c in show if c in t]].round(3).to_string(index=False))
    print(f"\nWrote {RES / f'aim2_threshold_metrics_{a.task}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
