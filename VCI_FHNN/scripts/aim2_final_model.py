"""Final Aim 2 model: every test metric with a 95% CI, and the bar chart of the report.

Final model (chosen 2026-12-05): pre-specified M4 on the 52 subnetwork ROIs, alpha band, task moca6m.
  frozen cfg36 FHNN encoders (Aim 1) -> tangent features of the 52 ROIs in a Baker 2024 subnetwork (104)
  -> standardise -> ridge (alpha by inner 3-fold CV) predicts the 6-month MoCA -> impaired if the prediction < 25.5.
Report: deep_learning_wiki/wiki/final-model/final-model-report.md (figure copy: final-model-bars.png in the same folder).

Inputs (nothing is refitted):
  results/aim2/subnet_regions/aim2_fhnn_predictions_moca6m.csv   LOCAL ONLY (subject keys): out-of-fold predictions
  results/aim2/subnet_regions/aim2_fhnn_summary_moca6m.csv       permutation p, Holm p, MAE, R^2 (check values)
  results/aim2/aim2_fhnn_summary_moca6m.csv                      M4 on 90 ROIs (for the text only)
  results/aim1/aim1_fhnn_summary.csv, aim1_threshold_metrics.csv  Aim 1 encoder (cfg36) test metrics
  data/interim/roi_labels.txt                                     AAL names (the 52 subnetwork ROIs)
CI: 2000 class-stratified bootstrap resamples of subjects, numpy default_rng(0), the resampling of
aim2_classify.boot_ba / auc_metrics, so the BA and AUC CIs equal the summary file. All metrics share the resamples.

Usage:  conda run -n vci-fhnn python -X utf8 scripts/aim2_final_model.py
Output (aggregate only):
  results/aim2/final_model/final_model_metrics.csv     metric, estimate, CI, chance level (final model only)
  results/aim2/final_model/final_model_by_site.csv     per-site counts, confusion matrix and BA
  results/aim2/final_model/subnet_rois.csv             the 52 ROIs: AAL index, name, subnetworks
  figures/aim2_final_model_bars.png / .pdf, and a PNG copy in deep_learning_wiki/wiki/final-model/final-model-bars.png
  figures/aim2_final_model_bars_concise.png / .pdf (same figure without the group-template baseline bars in panel B),
    and a PNG copy in deep_learning_wiki/wiki/final-model/final-model-bars-concise.png (for final-model-report-concise.md)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy.stats import hypergeom, spearmanr
from sklearn.metrics import r2_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.subnetworks import SUBNETWORKS, subnetwork_indices   # noqa: E402

A2, A1 = ROOT / "results" / "aim2", ROOT / "results" / "aim1"
OUT = A2 / "final_model"
FIG = ROOT / "figures" / "aim2_final_model_bars"
WIKI_FIG = ROOT / "deep_learning_wiki" / "wiki" / "final-model" / "final-model-bars.png"
FIG_CONCISE = ROOT / "figures" / "aim2_final_model_bars_concise"
WIKI_FIG_CONCISE = ROOT / "deep_learning_wiki" / "wiki" / "final-model" / "final-model-bars-concise.png"
CUT, B, SEED = 25.5, 2000, 0

# dataviz palette of scripts/plot_aim2_best_bars.py (light mode)
C_FINAL, C_AIM1, C_TEMPLATE = "#00b894", "#257de0", "#f2a600"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def class_stats(y: np.ndarray, p: np.ndarray) -> dict:
    tp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 0) & (y == 1)).sum())
    tn, fp = int(((p == 0) & (y == 0)).sum()), int(((p == 1) & (y == 0)).sum())
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    f1n = 2 * tn / (2 * tn + fn + fp) if tn + fn + fp else 0.0
    return {"balanced_accuracy": (sens + spec) / 2, "sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv,
            "accuracy": (tp + tn) / len(y), "f1_impaired": f1, "macro_f1": (f1 + f1n) / 2}


def all_metrics(y, p, score, val, ytrue):
    m = class_stats(y, p)
    m["auc"] = roc_auc_score(y, score)
    m["mae"] = float(np.abs(val - ytrue).mean())
    m["r2"] = r2_score(ytrue, val)
    m["spearman"] = spearmanr(ytrue, val).statistic
    return m


def with_ci(y, p, score, val, ytrue) -> pd.DataFrame:
    est = all_metrics(y, p, score, val, ytrue)
    rng = np.random.default_rng(SEED)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    bs = []
    for _ in range(B):
        i = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        bs.append(all_metrics(y[i], p[i], score[i], val[i], ytrue[i]))
    bs = pd.DataFrame(bs)
    return pd.DataFrame({"metric": list(est), "estimate": list(est.values()),
                         "ci_lo": [np.nanpercentile(bs[k], 2.5) for k in est],
                         "ci_hi": [np.nanpercentile(bs[k], 97.5) for k in est]})


def chance(y: np.ndarray, p: np.ndarray) -> dict:
    """Expected value when the same number of 'impaired' calls is given to random subjects."""
    n, pi, q = len(y), y.mean(), p.mean()
    return {"balanced_accuracy": 0.5, "sensitivity": q, "specificity": 1 - q, "ppv": pi, "npv": 1 - pi,
            "accuracy": q * pi + (1 - q) * (1 - pi), "f1_impaired": 2 * q * pi / (q + pi),
            "macro_f1": np.nan, "auc": 0.5, "mae": np.nan, "r2": 0.0, "spearman": 0.0}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    pr = pd.read_csv(A2 / "subnet_regions" / "aim2_fhnn_predictions_moca6m.csv")
    sm = pd.read_csv(A2 / "subnet_regions" / "aim2_fhnn_summary_moca6m.csv").set_index("model")
    y = pr.true_class_impaired.values.astype(int)
    ytrue = pr.true_moca_6m.values.astype(float)
    assert ((ytrue < CUT).astype(int) == y).all()

    tabs = []
    for model, name in (("M4", "final: M4, 52 subnetwork ROIs"),):
        val = pr[f"pred_{model}"].values.astype(float)
        p = pr[f"pred_class_{model}"].values.astype(int)
        assert ((val < CUT).astype(int) == p).all()
        t = with_ci(y, p, pr[f"score_{model}"].values.astype(float), val, ytrue)
        t["chance"] = t.metric.map(chance(y, p))
        t.insert(0, "model", name)
        tabs.append(t)
        # the BA and AUC CIs must equal the summary file (same resampling, same seed)
        s = sm.loc[model]
        for col, lo, hi in (("balanced_accuracy", "ba_ci_lo", "ba_ci_hi"), ("auc", "auc_ci_lo", "auc_ci_hi")):
            r = t.set_index("metric").loc[col]
            assert np.allclose([r.estimate, r.ci_lo, r.ci_hi], [s[col], s[lo], s[hi]]), (model, col)
    met = pd.concat(tabs, ignore_index=True)

    # tests of the final model
    p4 = pr.pred_class_M4.values.astype(int)
    tp, npred = int(((p4 == 1) & (y == 1)).sum()), int(p4.sum())
    s4 = sm.loc["M4"]
    tests = pd.DataFrame({"model": "final: M4, 52 subnetwork ROIs",
                          "metric": ["perm_p_ba", "holm_p_ba", "perm_p_mae", "null_ba_mean", "null_ba_95",
                                     "fisher_p_true_positives"],
                          "estimate": [s4.perm_p, s4.holm_p, s4.perm_p_mae, s4.null_ba_mean, s4.null_ba_95,
                                       hypergeom.sf(tp - 1, len(y), int(y.sum()), npred)]})
    met = pd.concat([met, tests], ignore_index=True)
    met.to_csv(OUT / "final_model_metrics.csv", index=False)

    # per site (aggregate counts)
    rows = []
    for site in sorted(pr.site.unique()):
        i = (pr.site == site).values
        yy, pp = y[i], p4[i]
        st = class_stats(yy, pp) if len(set(yy)) == 2 else {}
        rows.append({"site": site, "n": int(i.sum()), "n_impaired": int(yy.sum()),
                     "tn": int(((pp == 0) & (yy == 0)).sum()), "fp": int(((pp == 1) & (yy == 0)).sum()),
                     "fn": int(((pp == 0) & (yy == 1)).sum()), "tp": int(((pp == 1) & (yy == 1)).sum()),
                     "balanced_accuracy": st.get("balanced_accuracy", np.nan),
                     "auc": roc_auc_score(yy, pr.score_M4.values[i]) if len(set(yy)) == 2 else np.nan,
                     "n_pred_impaired": int(pp.sum())})
    folds = pr.groupby("fold").agg(n=("fold", "size"), n_impaired=("true_class_impaired", "sum")).reset_index()
    pd.DataFrame(rows).to_csv(OUT / "final_model_by_site.csv", index=False)

    # the 52 ROIs
    labs = [l.strip() for l in (ROOT / "data" / "interim" / "roi_labels.txt").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    nets = subnetwork_indices(ROOT / "data" / "interim" / "roi_labels.txt")
    u = np.unique(np.concatenate(list(nets.values())))
    pd.DataFrame({"feature_order": range(len(u)), "aal_index_0based": u, "aal_name": [labs[i] for i in u],
                  "subnetworks": [", ".join(n for n in SUBNETWORKS if i in nets[n]) for i in u]}
                 ).to_csv(OUT / "subnet_rois.csv", index=False)

    # Aim 1 encoder (cfg36) test metrics
    a1s = pd.read_csv(A1 / "aim1_fhnn_summary.csv")
    a1t = pd.read_csv(A1 / "aim1_threshold_metrics.csv")

    def a1(method):
        s = a1s[(a1s.method == method) & (a1s.subset == "all")].iloc[0]
        t = a1t[(a1t.method == method) & (a1t.subset == "all")].iloc[0]
        return [("ROC-AUC", s.roc_auc, s.roc_auc_ci_lo, s.roc_auc_ci_hi), ("AP", s.ap, s.ap_ci_lo, s.ap_ci_hi)] + \
               [(lab, t[c], t[c + "_ci_lo"], t[c + "_ci_hi"]) for c, lab in
                (("sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("precision", "Precision"),
                 ("f1", "F1"), ("accuracy", "Accuracy"))]

    plot(met, a1("fhnn_tuned"), a1("template"), s4, tp, npred, y, FIG, WIKI_FIG)
    plot(met, a1("fhnn_tuned"), None, s4, tp, npred, y, FIG_CONCISE, WIKI_FIG_CONCISE)
    print(met.round(3).to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))
    print("subjects per fold:", folds.to_dict("records"))
    print(f"wrote {OUT}, {FIG}.png/.pdf and {FIG_CONCISE}.png/.pdf")
    return 0


def bars(ax, groups, labels, series, ylim=(0, 1.0), chance_vals=None):
    """series: [(name, color, [(est, lo, hi) per label])]."""
    n = len(series)
    w = 0.8 / n
    for i, (name, color, vals) in enumerate(series):
        for j, (e, lo, hi) in enumerate(vals):
            x = j - 0.4 + w * (i + 0.5)
            ax.bar(x, e, w, color=color, edgecolor="white", linewidth=1.5, zorder=3, label=name if j == 0 else None)
            ax.errorbar(x, e, yerr=[[e - lo], [hi - e]], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.4,
                        capthick=0.9, zorder=4)
            if i == 0:
                ax.text(x, hi + 0.015 * (ylim[1] - ylim[0]), f"{e:.2f}", ha="center", va="bottom", fontsize=7.6,
                        color=INK, zorder=5)
    if chance_vals is not None:
        for j, c in enumerate(chance_vals):
            if np.isfinite(c):
                ax.plot([j - 0.44, j + 0.44], [c, c], color=INK, linestyle=(0, (3, 2)), linewidth=1.0, zorder=4.5,
                        label="chance (same number of impaired calls)" if j == 0 else None)
    ax.set_xticks(range(len(labels)), labels, fontsize=9, color=INK)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_ylim(*ylim)
    ax.tick_params(axis="y", labelsize=8.5, colors=INK2, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.2, handlelength=1.2,
              columnspacing=1.4, labelcolor=INK)


def plot(met, a1_fhnn, a1_template, s4, tp, npred, y, fig_path, wiki_path):
    """a1_template = None leaves the group-template baseline bars out of panel B."""
    keys = [("balanced_accuracy", "BA"), ("auc", "ROC-AUC"), ("f1_impaired", "F1\n(impaired)"),
            ("macro_f1", "Macro-F1"), ("sensitivity", "Sensitivity"), ("specificity", "Specificity"),
            ("ppv", "PPV"), ("npv", "NPV"), ("accuracy", "Accuracy")]
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig = plt.figure(figsize=(14, 9.6), facecolor="white")
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 0.78], hspace=0.62, left=0.05, right=0.985, top=0.855,
                  bottom=0.06)
    ax = fig.add_subplot(gs[0])
    fin = met[met.model == "final: M4, 52 subnetwork ROIs"].set_index("metric")
    series = [("Final model: FHNN tangent features (52 subnetwork ROIs) + ridge (brain only)", C_FINAL,
               [tuple(fin.loc[k, ["estimate", "ci_lo", "ci_hi"]]) for k, _ in keys])]
    bars(ax, None, [l for _, l in keys], series, chance_vals=[fin.loc[k, "chance"] for k, _ in keys])
    ax.set_title("A   Aim 2 final model: 6-month MoCA class (52 subjects, 16 impaired), pooled out-of-fold test "
                 "predictions", fontsize=11, color=INK, loc="left", pad=30, fontweight="bold")
    r = fin
    ax.text(0.0, -0.2, f"Final model: MAE {r.loc['mae', 'estimate']:.2f} [{r.loc['mae', 'ci_lo']:.2f}, "
            f"{r.loc['mae', 'ci_hi']:.2f}] MoCA points · R² {r.loc['r2', 'estimate']:.2f} · Spearman "
            f"{r.loc['spearman', 'estimate']:.2f} [{r.loc['spearman', 'ci_lo']:.2f}, {r.loc['spearman', 'ci_hi']:.2f}] · "
            f"{tp} of {int(y.sum())} impaired found with {npred} impaired calls · permutation p {s4.perm_p:.3f} "
            f"(1000 within-site shuffles, full refit) · Holm p {s4.holm_p:.3f} (4 pre-specified models)",
            transform=ax.transAxes, fontsize=8.4, color=INK2, va="top")

    ax2 = fig.add_subplot(gs[1])
    labels = [l for l, *_ in a1_fhnn]
    series2 = [("Aim 1 encoder: tuned FHNN (cfg36), 12169 parameters", C_AIM1, [v[1:] for v in a1_fhnn])]
    if a1_template is not None:
        series2.append(("Baseline: group template (edge frequency in training subjects)", C_TEMPLATE,
                        [v[1:] for v in a1_template]))
    bars(ax2, None, labels, series2, ylim=(0.5, 1.02))
    ax2.set_title("B   Aim 1 encoder that makes the features: link prediction on 257 held-out test graphs "
                  "(185 subjects), alpha band", fontsize=11, color=INK, loc="left", pad=30, fontweight="bold")
    ax2.text(0.0, -0.13, "Threshold metrics at edge probability 0.5. Whiskers: 95% bootstrap CI over graphs. "
             "y axis starts at 0.5.", transform=ax2.transAxes, fontsize=8.4, color=INK2, va="top")

    fig.text(0.05, 0.965, "Final model: FHNN hyperbolic embeddings predict the 6-month MoCA class", fontsize=14,
             fontweight="bold", color=INK)
    fig.text(0.05, 0.945, "Whiskers: 95% CI from 2000 class-stratified subject bootstraps. Dashed line: the value "
             "expected by chance with the same number of impaired calls (BA and AUC: 0.5). "
             "Impaired = 6-month MoCA ≤ 25.", fontsize=8.8, color=INK2, va="top")
    for ext in ("png", "pdf"):
        fig.savefig(fig_path.with_suffix(f".{ext}"), dpi=200)
    wiki_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(wiki_path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
