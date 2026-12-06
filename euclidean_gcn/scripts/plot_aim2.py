"""Figure for the Euclidean GCN Aim 2 results (group-level only): balanced accuracy with 95% CIs, Euclidean GCN vs the
hyperbolic models' published pre-specified results, plus the reference rows.

Reads euclidean_gcn/results/aim2_gcn_vs_fhnn.csv (summarize_aim2.py).  Writes euclidean_gcn/figures/fig5_aim2_balanced_accuracy.png
Usage (repo root):  euclidean_gcn\\.venv\\Scripts\\python.exe euclidean_gcn\\scripts\\plot_aim2.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import pandas as pd   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "results" / "aim2_gcn_vs_fhnn.csv")
MODELS = ["M3", "M1", "M4", "M2"]
NAMES = {"M3": "M3\ndistance\nkernel SVM", "M1": "M1\nnorms\nrandom forest", "M4": "M4\ncoordinates\nlogistic/ridge", "M2": "M2\nnorms\nRBF SVM",
         "ref_linreg_1m_moca": "Reference:\n1-month MoCA\nalone", "ref_graph_alpha_hgb": "Reference:\nraw graph\nmetrics (alpha)",
         "ref_graph_theta_hgb": "Reference:\nraw graph\nmetrics (theta)"}
TASK = {"current": "1-month class (71 subjects, 29 impaired)", "moca6m": "6-month class (52 subjects, 16 impaired)"}

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharey=True)
for i, band in enumerate(("alpha", "theta")):
    for j, task in enumerate(("current", "moca6m")):
        ax = axes[i, j]
        t = d[(d.band == band) & (d.task == task)].set_index("model")
        order = MODELS + [m for m in (["ref_linreg_1m_moca"] if task == "moca6m" else []) + [f"ref_graph_{band}_hgb"]]
        for x, m in enumerate(order):
            r = t.loc[m]
            ax.errorbar(x - 0.12, r.gcn_balanced_accuracy, yerr=[[r.gcn_balanced_accuracy - r.gcn_ba_ci_lo], [r.gcn_ba_ci_hi - r.gcn_balanced_accuracy]],
                        fmt="o", color="#1b78b4", capsize=3, label="Euclidean GCN" if x == 0 else None)
            if pd.notna(r.get("fhnn_balanced_accuracy")):
                ax.errorbar(x + 0.12, r.fhnn_balanced_accuracy, yerr=[[r.fhnn_balanced_accuracy - r.fhnn_ba_ci_lo], [r.fhnn_ba_ci_hi - r.fhnn_balanced_accuracy]],
                            fmt="s", color="#d95f02", capsize=3, label="Hyperbolic (published)" if x == 0 else None)
            if m in MODELS and pd.notna(r.gcn_holm_p):
                ax.annotate(f"Holm p {r.gcn_holm_p:.2f}", (x - 0.12, 0.30), ha="center", fontsize=7, color="#1b78b4")
        ax.axhline(0.5, color="k", ls="--", lw=0.8)
        ax.axvline(len(MODELS) - 0.5, color="#bbb", lw=0.8)
        ax.set_xticks(range(len(order)), [NAMES[m] for m in order], fontsize=7)
        ax.set_ylim(0.25, 1.0)
        ax.set_title(f"{band.capitalize()}, {TASK[task]}", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        if j == 0:
            ax.set_ylabel("Balanced accuracy")
        if i == 0 and j == 0:
            ax.legend(loc="upper left", fontsize=8)
fig.suptitle("Aim 2: pre-specified models (left of the grey line, Holm-corrected) and reference rows. Dashed line = chance", fontsize=10)
fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "fig5_aim2_balanced_accuracy.png", dpi=170)
print("wrote fig5")
