"""Figures for the Euclidean GCN Aim 1 results (group-level only; no patient data).

  fig1_aim1_auc_by_method.png        test ROC-AUC per method and band, 95% graph-bootstrap CI, one dot per seed
  fig2_aim1_paired_differences.png   paired differences in test ROC-AUC with 95% CIs (forest plot)
  fig3_unit_ball_clipping.png        validation ROC-AUC per epoch, unit-ball clipping on vs off (why it was dropped)
  fig4_aim1_learning_curves.png      GCN train and validation ROC-AUC per epoch (no clipping), all folds

Reads results/aim1_compare_summary.csv, aim1_compare_paired.csv (aim1_compare.py), runs/compare/per_graph.csv and runs/gcn/*/curves.csv.
Usage (repo root):  euclidean_gcn\\.venv\\Scripts\\python.exe euclidean_gcn\\scripts\\plot_aim1.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, RUNS, FIG = ROOT / "results", ROOT / "runs", ROOT / "figures"
FIG.mkdir(exist_ok=True)

LABEL = {"CN": "Common\nneighbours", "AA": "Adamic-\nAdar", "fhnn_cfg00": "Hyperbolic\nbaseline\n(2287)",
         "fhnn_tuned": "Hyperbolic\ntuned\n(12169)", "gcn_h24": "Euclidean\nGCN\n(2259)", "gcn_h128": "Euclidean\nGCN\n(12035)",
         "template": "Group\ntemplate"}
COLOR = {"CN": "#9e9e9e", "AA": "#9e9e9e", "fhnn_cfg00": "#d95f02", "fhnn_tuned": "#a33f00", "gcn_h24": "#1b78b4",
         "gcn_h128": "#0b4a7a", "template": "#4d4d4d"}
ORDER = list(LABEL)


def fig1() -> None:
    sm = pd.read_csv(RES / "aim1_compare_summary.csv")
    pg = pd.read_csv(RUNS / "compare" / "per_graph.csv")
    seeds = pg[pg.seed >= 0].groupby(["band", "method", "seed"]).auc.mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, band in zip(axes, ("Alpha", "Theta")):
        t = sm[(sm.variant == "seedmean") & (sm.subset == "all") & (sm.band == band)].set_index("method")
        for i, m in enumerate(ORDER):
            r = t.loc[m]
            ax.errorbar(i, r.roc_auc, yerr=[[r.roc_auc - r.roc_auc_ci_lo], [r.roc_auc_ci_hi - r.roc_auc]], fmt="o", ms=7,
                        color=COLOR[m], capsize=4, lw=1.6, zorder=3)
            s = seeds[(seeds.band == band) & (seeds.method == m)].auc.values
            ax.scatter(np.full(len(s), i) + np.linspace(-0.18, 0.18, len(s)) if len(s) else [], s, s=14, color=COLOR[m],
                       alpha=0.5, marker="x", zorder=2) if len(s) else None
            ax.annotate(f"{r.roc_auc:.3f}", (i, r.roc_auc_ci_hi), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8)
        ax.set_xticks(range(len(ORDER)), [LABEL[m] for m in ORDER], fontsize=7.5)
        ax.set_title(f"{band} band")
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0.90, 1.0)
    axes[0].set_ylabel("Test ROC-AUC (mean over 257 graphs)")
    fig.suptitle("Link prediction on held-out edges: 95% bootstrap CI (dot) and individual seeds (x)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_aim1_auc_by_method.png", dpi=170)
    plt.close(fig)


def fig2() -> None:
    d = pd.read_csv(RES / "aim1_compare_paired.csv")
    d = d[d.variant == "seedmean"]
    rows = [("gcn_h24", "fhnn_cfg00", "all", "GCN − hyperbolic, baseline size"),
            ("gcn_h128", "fhnn_tuned", "all", "GCN (untuned) − hyperbolic tuned, large size"),
            ("gcn_h24", "template", "all", "GCN − group template"),
            ("fhnn_tuned", "template", "all", "Hyperbolic tuned − group template"),
            ("gcn_h24", "gcn_h128", "all", "GCN small − GCN large"),
            ("fhnn_tuned", "fhnn_cfg00", "all", "Hyperbolic tuned − baseline"),
            ("gcn_h24", "gcn_h24_vci", "VCI", "GCN trained with MCI − VCI only (VCI test graphs)")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, band in zip(axes, ("Alpha", "Theta")):
        for i, (A, B, sub, lab) in enumerate(rows):
            r = d[(d.band == band) & (d.A == A) & (d.B == B) & (d.subset == sub)].iloc[0]
            ax.errorbar(r.diff_roc_auc, i, xerr=[[r.diff_roc_auc - r.diff_roc_auc_ci_lo], [r.diff_roc_auc_ci_hi - r.diff_roc_auc]],
                        fmt="o", color="#1b78b4" if r.diff_roc_auc_ci_lo > 0 else "#d95f02" if r.diff_roc_auc_ci_hi < 0 else "#777",
                        capsize=4)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(range(len(rows)), [r[3] for r in rows], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"{band} band")
        ax.set_xlabel("Difference in test ROC-AUC (A − B), paired 95% CI")
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Paired differences, mean over 3 seeds (blue: A better, orange: B better, grey: no clear difference)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_aim1_paired_differences.png", dpi=170)
    plt.close(fig)


def curves(path: Path, split: str) -> pd.DataFrame:
    c = pd.read_csv(path)
    return c[c.split == split]


def fig3() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, band in zip(axes, ("alpha", "theta")):
        for variant, col, lab in (("noball", "#1b78b4", "no clipping (used)"), ("ball", "#d95f02", "unit-ball clipping")):
            for k in range(1, 6):
                c = curves(RUNS / "gcn" / band / "VCI+MCI" / variant / f"fold{k}" / "curves.csv", "val")
                ax.plot(c.epoch, c.roc_auc, color=col, alpha=0.6, lw=1.1, label=lab if k == 1 else None)
        ax.set_title(f"{band.capitalize()} band, VCI+MCI (5 folds)")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0.8, 1.0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Validation ROC-AUC")
    axes[0].legend(loc="lower right")
    fig.suptitle("Rescaling embeddings into the unit ball lowers validation ROC-AUC in every fold", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_unit_ball_clipping.png", dpi=170)
    plt.close(fig)


def fig4() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, band in zip(axes, ("alpha", "theta")):
        for split, col, lab in (("train", "#4d4d4d", "train"), ("val", "#1b78b4", "validation")):
            for k in range(1, 6):
                c = curves(RUNS / "gcn" / band / "VCI+MCI" / "noball" / f"fold{k}" / "curves.csv", split)
                ax.plot(c.epoch, c.roc_auc, color=col, alpha=0.6, lw=1.1, label=lab if k == 1 else None)
        ax.set_title(f"{band.capitalize()} band, VCI+MCI, no clipping")
        ax.set_xlabel("Epoch")
        ax.set_ylim(0.9, 1.0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_aim1_learning_curves.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4):
        f()
        print("wrote", f.__name__)
