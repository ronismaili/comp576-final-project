"""Summarise the Euclidean GCN Aim 2 results (group-level numbers only) next to the hyperbolic arm's published results.

Reads  euclidean_gcn/results/aim2_gcn_summary_*.csv  and  VCI_FHNN/results/aim2/[theta/]aim2_fhnn_summary_<task>.csv.
Writes euclidean_gcn/results/aim2_gcn_vs_fhnn.csv (primary, side by side) and aim2_gcn_stability.csv (seeds and sizes).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FHNN = ROOT.parent / "VCI_FHNN" / "results" / "aim2"
RES = ROOT / "results"
MODELS = ["M3", "M1", "M4", "M2"]


def main() -> int:
    g = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("aim2_gcn_summary_*.csv"))], ignore_index=True)
    rows = []
    for band, sub in (("alpha", ""), ("theta", "theta")):
        for task in ("current", "moca6m"):
            f = pd.read_csv(FHNN / sub / f"aim2_fhnn_summary_{task}.csv").set_index("model")
            p = g[(g.band == band) & (g.task == task) & (g.hidden == 128) & (g.seed == 0)].set_index("model")
            for m in MODELS + [x for x in p.index if x.startswith("ref_")]:
                r = {"band": band, "task": task, "model": m, "n": int(p.loc[m, "n"])}
                for lab, d in (("gcn", p), ("fhnn", f)):
                    if m in d.index:
                        for c in ("balanced_accuracy", "ba_ci_lo", "ba_ci_hi", "auc", "perm_p", "holm_p"):
                            r[f"{lab}_{c}"] = d.loc[m, c] if c in d.columns else float("nan")
                rows.append(r)
    cmp_ = pd.DataFrame(rows)
    cmp_.to_csv(RES / "aim2_gcn_vs_fhnn.csv", index=False)

    st = g[g.model.isin(MODELS)].copy()
    stab = st.groupby(["band", "task", "model", "hidden"]).agg(
        seeds=("seed", "count"), ba_mean=("balanced_accuracy", "mean"), ba_min=("balanced_accuracy", "min"),
        ba_max=("balanced_accuracy", "max"), auc_mean=("auc", "mean"), auc_min=("auc", "min"), auc_max=("auc", "max")).reset_index()
    stab.to_csv(RES / "aim2_gcn_stability.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = ["band", "task", "model", "n", "gcn_balanced_accuracy", "gcn_ba_ci_lo", "gcn_ba_ci_hi", "gcn_auc", "gcn_perm_p",
            "gcn_holm_p", "fhnn_balanced_accuracy", "fhnn_auc", "fhnn_holm_p"]
    print("PRIMARY (hidden 128, seed 0) next to the hyperbolic arm's published pre-specified results")
    print(cmp_[show].round(3).to_string(index=False))
    print("\nSTABILITY over seeds 0-2 (balanced accuracy / AUC: mean [min, max])")
    print(stab.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
