"""Paired comparison of improvement experiments on test ROC-AUC (per-graph differences, graph bootstrap).

For each band: A - B where A and B are experiment names (or 'template' = the group template used as the link score).
Per-graph AUCs are first averaged over the seeds both experiments share, then differenced graph by graph, then the 257 graphs are
resampled with replacement (2000 draws, fixed seed) for a 95% interval. Seed variation is reported separately (SD of the pooled
per-seed AUC of A and of B). Test results are for REPORTING; they never select a configuration.

Usage (from euclidean_gcn/):
  .venv\\Scripts\\python.exe scripts\\improve_compare.py E4_prior_d8_lr003:E0_base E4_prior_d8_lr003:template ...
Writes results/improve_paired.csv (overwritten each call).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs" / "improve"
OUT = HERE.parent / "results" / "improve_paired.csv"


def per_graph(exp: str, seed: str, band: str):
    fs = sorted((RUNS / exp / seed / band).glob("fold*/test_per_graph.csv"))
    if len(fs) != 5:
        return None
    return pd.concat([pd.read_csv(f) for f in fs]).set_index("row").sort_index()


def seeds_of(exp: str) -> set:
    return {p.name for p in (RUNS / exp).glob("s*")}


def finished(exp: str, seed: str) -> bool:
    return all(per_graph(exp, seed, b) is not None for b in ("alpha", "theta"))


def load(exp: str, band: str, seeds: list):
    """Per-graph test AUC averaged over seeds, and the pooled (graph-mean) AUC of each seed."""
    per_seed = []
    for s in seeds:
        if exp == "template":       # seed independent; every run of the new script stores it (E0_base runs always exist)
            d = per_graph("E0_base", s, band)
            per_seed.append(d["template_auc"])
        else:
            per_seed.append(per_graph(exp, s, band)["roc_auc"])
    return pd.concat(per_seed, axis=1).mean(axis=1), [float(x.mean()) for x in per_seed]


def main(argv) -> int:
    rows = []
    rng = np.random.default_rng(576)
    for pair in argv:
        a_name, b_name = pair.split(":")
        sets = [{s for s in seeds_of(e) if finished(e, s)} for e in (a_name, b_name) if e != "template"]
        shared = sorted(set.intersection(*sets)) if sets else []
        if a_name == "template" or b_name == "template":
            shared = [s for s in shared if "template_auc" in per_graph("E0_base", s, "alpha").columns]
        if not shared:
            print(f"{pair}: no shared finished seeds")
            continue
        for band in ("alpha", "theta"):
            a, a_seeds = load(a_name, band, shared)
            b, b_seeds = load(b_name, band, shared)
            d = (a - b).to_numpy()
            boot = d[rng.integers(0, len(d), (2000, len(d)))].mean(axis=1)
            rows.append({"A": a_name, "B": b_name, "band": band, "seeds": ",".join(shared), "n_graphs": len(d),
                         "A_auc": a.mean(), "B_auc": b.mean(), "diff": d.mean(),
                         "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
                         "A_seed_sd": float(np.std(a_seeds, ddof=1)) if len(a_seeds) > 1 else float("nan"),
                         "B_seed_sd": float(np.std(b_seeds, ddof=1)) if len(b_seeds) > 1 else float("nan")})
    df = pd.DataFrame(rows)
    if df.empty:
        return 1
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.4f}".format):
        print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
