"""Summarise the Euclidean GCN matrix (group-level numbers only; no patient data).

For each (hidden size, band, cohorts): per seed, the pooled test ROC-AUC (each fold weighted by its number of test graphs,
the FHNN report's definition) and the mean validation ROC-AUC over the 5 folds; then the mean and the range over seeds.

Output: euclidean_gcn/results/aim1_gcn_matrix_summary.csv (one row per seed) and ..._by_model.csv (seed-aggregated).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs" / "gcn_matrix"
OUT = HERE.parent / "results"


def main() -> int:
    rows = []
    for f in sorted(RUNS.rglob("result.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append({"hidden": r["settings"]["hidden_dim"], "seed": r["seed"], "band": r["band"],
                     "cohorts": "+".join(r["cohorts"]), "fold": r["fold"], "status": r["status"],
                     "n_parameters": r["n_parameters"], "best_epoch": r["best_epoch"],
                     "val_auc": r["val"]["roc_auc"], "val_ap": r["val"]["ap"], "n_test": r["n_graphs"]["test"],
                     "test_auc": r["test"]["roc_auc"], "test_ap": r["test"]["ap"], "train_auc": r["train"]["roc_auc"]})
    d = pd.DataFrame(rows)
    per_seed = []
    for (h, s, band, coh), g in d.groupby(["hidden", "seed", "band", "cohorts"]):
        w = g.n_test.values
        per_seed.append({"hidden": h, "seed": s, "band": band, "cohorts": coh, "folds": len(g),
                         "n_parameters": int(g.n_parameters.iloc[0]), "val_auc": g.val_auc.mean(),
                         "test_auc": np.average(g.test_auc, weights=w), "test_ap": np.average(g.test_ap, weights=w),
                         "train_auc": g.train_auc.mean(), "n_test_graphs": int(w.sum())})
    ps = pd.DataFrame(per_seed)
    by = ps.groupby(["band", "cohorts", "hidden"]).agg(
        n_parameters=("n_parameters", "first"), seeds=("seed", "count"),
        val_auc=("val_auc", "mean"), test_auc=("test_auc", "mean"), test_auc_min=("test_auc", "min"),
        test_auc_max=("test_auc", "max"), test_auc_sd=("test_auc", lambda x: x.std(ddof=1) if len(x) > 1 else np.nan),
        test_ap=("test_ap", "mean"), train_auc=("train_auc", "mean"), n_test_graphs=("n_test_graphs", "first")).reset_index()
    OUT.mkdir(parents=True, exist_ok=True)
    ps.to_csv(OUT / "aim1_gcn_matrix_summary.csv", index=False)
    by.to_csv(OUT / "aim1_gcn_matrix_by_model.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{len(d)} runs, {int((d.status != 'ok').sum())} not ok")
    print(by.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
