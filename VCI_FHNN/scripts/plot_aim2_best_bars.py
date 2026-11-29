"""Bar chart of the best Aim 2 results for the 1-month and 6-month MoCA class (aggregate summary files only).

Panels: 1-month class (task `current`, 71 subjects) and 6-month class (task `moca6m`, 52 subjects).
Bars: BA, sensitivity, specificity, F1 (impaired class) and ROC-AUC of each model. Whiskers: 95% bootstrap CI
(BA and AUC only). Below each panel: a short description of each model and its values (table view).

Data: results/aim2/aim2_fhnn_summary_<task>.csv (pre-specified FHNN models and the 1-month MoCA reference) and
results/aim2/explore/explore_summary_<task>[_new|_extra].csv (exploratory models). The max-T p of the exploratory
models is the joint p over all model families of the task (aim2_explore_wiki_build.load).

Usage:  conda run -n vci-fhnn python -X utf8 scripts/plot_aim2_best_bars.py [--out figures/aim2_best_results_bars]
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from aim2_explore_wiki_build import load as load_explore  # noqa: E402

A2 = ROOT / "results" / "aim2"

# Validated categorical palette (dataviz reference, light mode). Color follows the model's role in both panels.
C_EXPL, C_EXPL_REG, C_FHNN, C_MOCA_BRAIN, C_MOCA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

METRICS = [("balanced_accuracy", "BA"), ("sensitivity", "Sensitivity"), ("specificity", "Specificity"),
           ("f1_impaired", "F1"), ("auc", "ROC-AUC")]
CI = {"balanced_accuracy": ("ba_ci_lo", "ba_ci_hi"), "auc": ("auc_ci_lo", "auc_ci_hi")}

# (task in the summary file, family, model id, legend name, color, description, kind of p)
PANELS = {
    "1-month MoCA class  (71 subjects, 29 impaired)": [
        ("current", "new", "graph_alpha|hgb", "Exploratory: graph_alpha + gradient boosting", C_EXPL,
         "Alpha-band PLV graph metrics (node strength and clustering of the 90 ROIs, plus 4 global values) "
         "→ histogram gradient boosting (depth-2 trees, 200 rounds). Classifier.", "maxT"),
        ("current_reg", "new", "graph_alpha|et", "Exploratory: graph_alpha + extra trees (score)", C_EXPL_REG,
         "The same alpha graph metrics → extra-trees regressor (1000 randomised trees) predicts the 1-month MoCA "
         "score. Impaired if the prediction is < 25.5.", "maxT"),
        ("current", "fhnn", "M3", "Pre-specified FHNN: M3", C_FHNN,
         "FHNN hyperbolic embeddings (alpha) → geodesic distance between subjects → SVM with an exponential "
         "distance kernel. Primary pre-specified model.", "holm"),
    ],
    "6-month MoCA class  (52 subjects, 16 impaired)": [
        ("moca6m", "extra", "fhnn_tan|bayes", "Exploratory: fhnn_tan + Bayesian ridge", C_EXPL,
         "FHNN tangent-space features (180) → Bayesian ridge regression of the 6-month MoCA. "
         "Impaired if the prediction is < 25.5. Best exploratory brain-only model.", "maxT"),
        ("moca6m", "fhnn", "M4", "Pre-specified FHNN: M4", C_FHNN,
         "FHNN tangent-space features (180) → ridge regression of the 6-month MoCA (alpha ≤ 100). "
         "Impaired if the prediction is < 25.5.", "holm"),
        ("moca6m", "base", "subnet_ab|resid", "1-month MoCA + brain (resid)", C_MOCA_BRAIN,
         "Linear regression on the 1-month MoCA, then ridge on the subnetwork PLV blocks (alpha + theta, 90) "
         "for the residual. Tests if the brain adds to the 1-month MoCA.", "maxT"),
        ("moca6m", "fhnn", "ref_linreg_1m_moca", "Reference: 1-month MoCA alone", C_MOCA,
         "Linear regression of the 6-month MoCA on the 1-month MoCA. No brain data.", "none"),
    ],
}


def get_row(task: str, family: str, model: str) -> pd.Series:
    if family == "fhnn":
        d = pd.read_csv(A2 / f"aim2_fhnn_summary_{task}.csv")
    else:
        d = load_explore(task, family)
    r = d[d.model == model]
    if len(r) != 1:
        sys.exit(f"{task}/{family}: model {model} found {len(r)} times")
    return r.iloc[0]


def p_text(r: pd.Series, kind: str, n_models: dict[str, int], task: str) -> str:
    if kind == "maxT":
        return f"max-T p {r.maxT_all_p:.3f} ({n_models[task]} models)"
    if kind == "holm":
        return f"Holm p {r.holm_p:.3f} (4 models)"
    return "no test (reference)"


def draw_bars(ax, rows, title):
    n = len(rows)
    width = 0.84 / n
    for i, (spec, r) in enumerate(rows):
        color = spec[4]
        for j, (col, _) in enumerate(METRICS):
            x = j - 0.42 + width * (i + 0.5)
            ax.bar(x, r[col], width, color=color, edgecolor="white", linewidth=1.5, zorder=3,
                   label=spec[3] if j == 0 else None)
            if col in CI:
                lo, hi = r[CI[col][0]], r[CI[col][1]]
                ax.errorbar(x, r[col], yerr=[[r[col] - lo], [hi - r[col]]], fmt="none", ecolor=INK, elinewidth=0.9,
                            capsize=2.2, capthick=0.9, zorder=4)
    ax.axhline(0.5, color=INK, linestyle=(0, (4, 3)), linewidth=0.8, alpha=0.6, zorder=3.5)
    ax.set_xticks(range(len(METRICS)), [m[1] for m in METRICS], fontsize=9.5, color=INK)
    ax.set_xlim(-0.5, len(METRICS) - 0.5)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="y", labelsize=8.5, colors=INK2, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=44, fontweight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8, handlelength=1.0,
              handleheight=1.0, columnspacing=1.2, labelcolor=INK)


def draw_descriptions(ax, rows, n_models):
    ax.axis("off")
    y = 1.0
    line = 0.052
    for spec, r in rows:
        task, kind = spec[0], spec[6]
        ax.add_patch(Rectangle((0, y - 0.045), 0.022, 0.045, color=spec[4], transform=ax.transAxes, clip_on=False))
        ax.text(0.035, y, spec[3], fontsize=8.8, fontweight="bold", color=INK, va="top", transform=ax.transAxes)
        body = textwrap.wrap(spec[5], 92)
        vals = (f"BA {r.balanced_accuracy:.3f} · Sens {r.sensitivity:.3f} · Spec {r.specificity:.3f} · "
                f"F1 {r.f1_impaired:.3f} · AUC {r.auc:.3f} · {p_text(r, kind, n_models, task)}")
        ax.text(0.035, y - line, "\n".join(body), fontsize=8, color=INK2, va="top", transform=ax.transAxes,
                linespacing=1.25)
        ax.text(0.035, y - line * (1 + len(body)), vals, fontsize=8, color=INK, va="top", transform=ax.transAxes)
        y -= line * (2.4 + len(body))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "figures" / "aim2_best_results_bars")
    a = ap.parse_args()
    n_models = {t: int((~load_explore(t).model.str.startswith("ref_")).sum()) for t in ("current", "current_reg",
                                                                                          "moca6m")}
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig = plt.figure(figsize=(14, 10.8), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 0.72], hspace=0.14, wspace=0.12,
                  left=0.045, right=0.985, top=0.85, bottom=0.015)
    for k, (title, specs) in enumerate(PANELS.items()):
        rows = [(s, get_row(s[0], s[1], s[2])) for s in specs]
        draw_bars(fig.add_subplot(gs[0, k]), rows, title)
        draw_descriptions(fig.add_subplot(gs[1, k]), rows, n_models)
    fig.text(0.045, 0.965, "Aim 2: best models for the MoCA class (1 month and 6 months)", fontsize=14,
             fontweight="bold", color=INK)
    fig.text(0.045, 0.948,
             "Pooled out-of-fold results. Whiskers: 95% bootstrap CI (BA and AUC). Dashed line: chance (0.5) for BA "
             "and AUC. F1 = F1 of the impaired class.\n"
             "Exploratory models were chosen after the main results were known; "
             "no exploratory brain-only model passes the max-T correction.", fontsize=8.8, color=INK2, va="top",
             linespacing=1.4)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(a.out.with_suffix(f".{ext}"), dpi=200)
    print(f"Wrote {a.out.with_suffix('.png')} and .pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
