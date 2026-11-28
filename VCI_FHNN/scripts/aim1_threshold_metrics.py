"""Aim 1: threshold metrics (sensitivity, specificity, accuracy, F1) of the test link predictions.

Reads the saved pair scores of aim1_eval.py (it does NOT score the test edges again):
  results/aim1/aim1_fhnn_scores.csv     fhnn_tuned
  results/aim1/aim1_other_scores.csv    fhnn_cfg00, template, CN, AA
Threshold 0.5:
  FHNN      the Fermi-Dirac edge probability (the same threshold as the accuracy in the learning curves)
  template  the fraction of training subjects with the edge (0.5 = most training subjects have it)
CN and AA are counts with no natural threshold, so they are not included.
Edge = positive class. Each test graph has the same number of edges and non-edges.
Each metric is computed for each graph and averaged over graphs (as ROC-AUC and AP in aim1_eval.py).
95% CI: 2000 bootstrap resamples of whole graphs (seed 0).

Usage:  conda run -n vci-fhnn python scripts/aim1_threshold_metrics.py
Output: results/aim1/aim1_threshold_metrics.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fhnn_data import band_path, load_config   # noqa: E402

RES = ROOT / "results" / "aim1"   # results/aim1/<band>/ with --band <alternative band>
METHODS = ["fhnn_tuned", "fhnn_cfg00", "template"]
THR = 0.5
METRICS = ["sensitivity", "specificity", "accuracy", "precision", "f1"]


def per_graph(df: pd.DataFrame) -> pd.DataFrame:
    p = df.score >= THR
    g = df.assign(tp=p & (df.label == 1), fp=p & (df.label == 0), fn=~p & (df.label == 1), tn=~p & (df.label == 0))
    s = g.groupby(["method", "fold", "row", "cohort", "site"])[["tp", "fp", "fn", "tn"]].sum().reset_index()
    s["sensitivity"] = s.tp / (s.tp + s.fn)
    s["specificity"] = s.tn / (s.tn + s.fp)
    s["accuracy"] = (s.tp + s.tn) / (s.tp + s.fp + s.fn + s.tn)
    s["precision"] = np.where(s.tp + s.fp > 0, s.tp / (s.tp + s.fp).clip(lower=1), np.nan)
    s["f1"] = 2 * s.tp / (2 * s.tp + s.fp + s.fn)
    return s


def main() -> int:
    global RES
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", default=None, help="alternative band (e.g. Theta); default = the primary band")
    RES = band_path(RES, load_config(), ap.parse_args().band)
    a = pd.read_csv(RES / "aim1_fhnn_scores.csv").assign(method="fhnn_tuned")
    b = pd.read_csv(RES / "aim1_other_scores.csv")
    df = pd.concat([a, b[b.method.isin(METHODS)]], ignore_index=True)
    g = per_graph(df)
    rows_all = sorted(g[g.method == "fhnn_tuned"].row)
    base = g[g.method == "fhnn_tuned"].set_index("row").loc[rows_all]
    rng = np.random.default_rng(0)
    subsets = {"all": np.ones(len(base), bool), "VCI": (base.cohort == "VCI").values, "MCI": (base.cohort == "MCI").values}
    out = []
    for name, mask in subsets.items():
        rows = [r for r, m in zip(rows_all, mask) if m]
        idx = rng.integers(0, len(rows), size=(2000, len(rows)))
        for m in METHODS:
            v = g[g.method == m].set_index("row").loc[rows]
            r = {"method": m, "subset": name, "n_graphs": len(rows), "threshold": THR}
            for k in METRICS:
                x = v[k].values.astype(float)
                bm = np.nanmean(x[idx], axis=1)
                r[k] = float(np.nanmean(x))
                r[f"{k}_ci_lo"], r[f"{k}_ci_hi"] = (float(q) for q in np.percentile(bm, [2.5, 97.5]))
            out.append(r)
    t = pd.DataFrame(out)
    t.to_csv(RES / "aim1_threshold_metrics.csv", index=False)
    pd.set_option("display.width", 220)
    show = ["method", "subset"] + [c for k in METRICS for c in (k, f"{k}_ci_lo", f"{k}_ci_hi")]
    print(t[show].round(4).to_string(index=False))
    print(f"\nWrote {RES / 'aim1_threshold_metrics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
