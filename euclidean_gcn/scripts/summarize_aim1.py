"""Summarise the Euclidean GCN Aim 1 grid (group-level numbers only; no patient data).

Validation: mean over the 5 folds of the mean validation ROC-AUC (the sweep objective), with the standard error over folds.
Test: mean over ALL test graphs (each fold's mean weighted by its number of test graphs), the same definition as the
FHNN report's pooled test scores.

Output: euclidean_gcn/results/aim1_gcn_summary.csv  and a table on the console.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs" / "gcn"
OUT = HERE.parent / "results"


def main() -> int:
    rows = []
    for f in sorted(RUNS.rglob("result.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append({"band": r["band"], "cohorts": "+".join(r["cohorts"]), "unit_ball": r["unit_ball"], "fold": r["fold"],
                     "status": r["status"], "n_parameters": r["n_parameters"], "best_epoch": r["best_epoch"],
                     "val_auc": r["val"]["roc_auc"], "val_ap": r["val"]["ap"],
                     "train_auc": r["train"]["roc_auc"], "n_test": r["n_graphs"]["test"],
                     "test_auc": r["test"]["roc_auc"], "test_ap": r["test"]["ap"]})
    d = pd.DataFrame(rows)
    out = []
    for (band, coh, ball), g in d.groupby(["band", "cohorts", "unit_ball"]):
        w = g.n_test.values
        out.append({"band": band, "cohorts": coh, "unit_ball": ball, "folds": len(g), "n_parameters": int(g.n_parameters.iloc[0]),
                    "val_auc": g.val_auc.mean(), "val_auc_se": g.val_auc.std(ddof=1) / np.sqrt(len(g)),
                    "val_ap": g.val_ap.mean(), "train_auc": g.train_auc.mean(),
                    "test_auc": np.average(g.test_auc, weights=w), "test_ap": np.average(g.test_ap, weights=w),
                    "n_test_graphs": int(w.sum()), "folds_best_epoch_le_5": int((g.best_epoch <= 5).sum())})
    s = pd.DataFrame(out).sort_values(["band", "cohorts", "unit_ball"])
    s.insert(3, "variant", np.where(s.unit_ball, "supplementary (unit-ball clipping)", "main (no clipping)"))
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "aim1_gcn_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
