"""Summarise improvement experiments: one row per (experiment, seed, band), averaged over the 5 folds.

Validation AUC is the SELECTION metric. Test AUC is reported for information only and must not be used to pick a configuration.
Test AUC is the mean over all 257 test graphs (each graph once), as in RESULTS.md. Validation AUC is the mean over the
fold validation graphs weighted by their number. The template reference AUC is the group template scored on the same pairs.

Writes results/improve_summary.csv and prints it.
Usage (from euclidean_gcn/):  .venv\\Scripts\\python.exe scripts\\improve_summarize.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs" / "improve"
OUT = HERE.parent / "results" / "improve_summary.csv"


def main() -> int:
    rows = []
    for exp in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        for seed in sorted(exp.glob("s*")):
            for band in sorted(p for p in seed.iterdir() if p.is_dir()):
                res = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(band.glob("fold*/result.json"))]
                if len(res) != 5 or any(r["status"] != "ok" for r in res):
                    print(f"skip {exp.name}/{seed.name}/{band.name}: {len(res)} folds, "
                          f"status {[r['status'] for r in res]}")
                    continue
                nv = np.array([r["n_graphs"]["val"] for r in res], float)
                nt = np.array([r["n_graphs"]["test"] for r in res], float)
                w = lambda key, n, sub: float(np.average([r[sub][key] if sub else r[key] for r in res], weights=n))  # noqa: E731
                rows.append({
                    "experiment": exp.name, "seed": int(seed.name[1:]), "band": band.name,
                    "feat": res[0]["feat"], "prior": res[0].get("prior", 0),
                    "lr": res[0]["settings"]["lr"], "dim": res[0]["dim"], "hidden": res[0]["settings"]["hidden_dim"],
                    "n_parameters": res[0]["n_parameters"],
                    "val_auc": w("roc_auc", nv, "val"), "val_ap": w("ap", nv, "val"),
                    "test_auc": w("roc_auc", nt, "test"), "test_ap": w("ap", nt, "test"),
                    "train_auc": w("roc_auc", nv * 0 + 1, "train"),
                    "template_val_auc": w("template_ref_val_auc", nv, None),
                    "template_test_auc": w("template_ref_test_auc", nt, None),
                    "mean_best_epoch": float(np.mean([r["best_epoch"] for r in res])),
                    "minutes_total": float(sum(r["minutes"] for r in res)),
                })
    df = pd.DataFrame(rows)
    if df.empty:
        print("no finished experiments")
        return 1
    df = df.sort_values(["band", "val_auc"], ascending=[True, False])
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    show = df[["experiment", "seed", "band", "feat", "prior", "lr", "dim", "hidden", "n_parameters", "val_auc", "test_auc",
               "test_ap", "train_auc", "template_test_auc", "mean_best_epoch"]]
    with pd.option_context("display.width", 220, "display.float_format", "{:.4f}".format):
        print(show.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
