"""Plain-English versions of the Euclidean-model figures, for an audience without a machine-learning background.

Writes euclidean_gcn/figures/plain/*.png (group-level numbers only; no patient data). The technical figures (fig1-fig5) are unchanged.
Design rules: a headline that states the take-away, no abbreviations, scores shown as "out of 100" or percent, a short
"how to read this" line under every figure, colour-blind-safe colours.

  plain0_how_it_works.png        what we did, in four boxes
  plain1_link_guessing.png       how often each method picks the real connection (study part 1)
  plain2_flat_vs_curved.png      is flat space better than curved space? (differences in points out of 100)
  plain3_predicting_impairment.png  can brain-network patterns tell who is impaired? (study part 2, original model)
  plain4_random_start.png        the one promising result changes a lot with the model's random start
  plain5_built_in_setting.png    why we switched off one built-in setting

Reads results/aim1_compare_summary.csv, aim1_compare_paired.csv, improve_paired.csv, aim2_gcn_vs_fhnn.csv, results/improve_aim2_*.csv
and runs/improve/E4_prior_d8_lr003/*/test_per_graph.csv (per-graph scores, no subject identifiers).
Usage (from euclidean_gcn/):  .venv\\Scripts\\python.exe scripts\\plot_plain.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, RUNS = ROOT / "results", ROOT / "runs"
OUT = ROOT / "figures" / "plain"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12, "figure.dpi": 100,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, GREY, DARK = "#0072B2", "#D55E00", "#009E73", "#8c8c8c", "#333333"
BAND = {"Alpha": "Alpha rhythm (about 8-13 waves per second)", "Theta": "Theta rhythm (about 4-8 waves per second)"}


def save(fig, name: str, note: str | None = None) -> None:
    if note:
        fig.text(0.01, -0.03, note, fontsize=10.5, color="#444", va="top", ha="left")
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# --------------------------------------------------------------------------------------- 0. how it works
def how_it_works() -> None:
    fig, ax = plt.subplots(figsize=(15, 5.4))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6)
    ax.axis("off")
    titles = ["1. Record the brain", "2. Turn it into a network", "3. Hide some links", "4. Ask for guesses"]
    caps = ["Patients' brain activity\nis recorded while resting\n(257 recordings)",
            "90 brain regions = dots.\nThe 200 most 'in sync' pairs\nbecome links",
            "Hide 30 of the 200 links.\nThe model sees only the\nremaining 170",
            "Can it tell the real hidden\nlinks from fake ones?\nHigher score = better"]
    xs = [0.2, 4.3, 8.4, 12.5]
    th = np.linspace(0, 2 * np.pi, 9, endpoint=False)
    nodes = np.c_[np.cos(th), np.sin(th)] * 1.05
    chords = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 0), (0, 3), (2, 6), (4, 8), (1, 5)]
    hidden = [(0, 3), (2, 6), (1, 5)]
    for i, x in enumerate(xs):
        ax.add_patch(FancyBboxPatch((x, 0.3), 3.3, 5.4, boxstyle="round,pad=0.05,rounding_size=0.2", fc="#f4f7fb", ec="#9db4cc", lw=1.5))
        ax.text(x + 1.65, 5.2, titles[i], ha="center", va="center", fontsize=12, weight="bold")
        ax.text(x + 1.65, 1.0, caps[i], ha="center", va="center", fontsize=11)
        cx, cy = x + 1.65, 3.1
        if i == 0:
            t = np.linspace(0, 1, 200)
            for k, (f, c) in enumerate([(7, BLUE), (11, GREEN), (5, ORANGE)]):
                ax.plot(x + 0.4 + 3.0 * t, cy + 0.9 - k * 0.9 + 0.28 * np.sin(2 * np.pi * f * t + k), color=c, lw=1.8)
        else:
            for a, b in chords:
                is_hidden = (a, b) in hidden
                if i == 1 or (i == 2 and not is_hidden) or i == 3:
                    style = "-"
                    col = "#555"
                    if i == 3 and is_hidden:
                        style, col = "--", GREEN
                    if i == 3 and not is_hidden:
                        style, col = "-", "#bbb"
                    ax.plot([cx + nodes[a, 0], cx + nodes[b, 0]], [cy + nodes[a, 1], cy + nodes[b, 1]], style, color=col, lw=1.6, zorder=1)
                elif i == 2 and is_hidden:
                    ax.plot([cx + nodes[a, 0], cx + nodes[b, 0]], [cy + nodes[a, 1], cy + nodes[b, 1]], ":", color=ORANGE, lw=2, zorder=1)
            ax.scatter(cx + nodes[:, 0], cy + nodes[:, 1], s=95, color=DARK, zorder=3)
            if i == 3:
                for a, b in hidden:
                    ax.text(cx + (nodes[a, 0] + nodes[b, 0]) / 2, cy + (nodes[a, 1] + nodes[b, 1]) / 2, "?", color=GREEN, fontsize=17,
                            weight="bold", ha="center", va="center", bbox=dict(fc="#f4f7fb", ec="none", pad=0.5))
            if i == 2:
                ax.text(cx, cy - 1.55, "dotted orange = hidden links", ha="center", fontsize=10, color=ORANGE)
        if i < 3:
            ax.add_patch(FancyArrowPatch((x + 3.4, 3.0), (x + 4.2, 3.0), arrowstyle="-|>", mutation_scale=28, color="#444", lw=3))
    ax.set_title("What we did, in four steps (illustration uses 9 dots instead of 90)", pad=10)
    save(fig, "plain0_how_it_works.png")


# --------------------------------------------------------------------------------------- 1. link guessing
def prior_model_auc(band: str):
    """Mean and 95% interval of the improved model's per-graph score (3 seeds averaged, graphs resampled)."""
    cols = []
    for s in ("s0", "s1", "s2"):
        fs = sorted((RUNS / "improve" / "E4_prior_d8_lr003" / s / band.lower()).glob("fold*/test_per_graph.csv"))
        cols.append(pd.concat([pd.read_csv(f) for f in fs]).set_index("row").sort_index().roc_auc)
    v = pd.concat(cols, axis=1).mean(axis=1).to_numpy()
    rng = np.random.default_rng(576)
    boot = v[rng.integers(0, len(v), (2000, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def link_guessing() -> None:
    sm = pd.read_csv(RES / "aim1_compare_summary.csv")
    rows = [("AA", "Simple rule: 'friends of friends'", GREY),
            ("fhnn_cfg00", "Curved-space AI, basic", ORANGE),
            ("fhnn_tuned", "Curved-space AI, tuned", ORANGE),
            ("gcn_h24", "Flat-space AI", BLUE),
            ("prior", "Flat-space AI + group average (improved)", GREEN),
            ("template", "Group average alone (no AI)", DARK)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
    for ax, band in zip(axes, ("Alpha", "Theta")):
        t = sm[(sm.variant == "seedmean") & (sm.subset == "all") & (sm.band == band)].set_index("method")
        for y, (m, lab, col) in enumerate(rows):
            if m == "prior":
                v, lo, hi = prior_model_auc(band)
            else:
                v, lo, hi = t.loc[m, ["roc_auc", "roc_auc_ci_lo", "roc_auc_ci_hi"]]
            ax.errorbar(100 * v, y, xerr=[[100 * (v - lo)], [100 * (hi - v)]], fmt="o", ms=10, color=col, capsize=5, lw=2.2)
            ax.text(100 * hi + 0.25, y, f"{100 * v:.1f}", va="center", fontsize=12, weight="bold" if m in ("gcn_h24", "prior") else None)
        ax.set_yticks(range(len(rows)), [r[1] for r in rows])
        ax.invert_yaxis()
        ax.set_xlim(90, 100.8)
        ax.set_title(BAND[band], fontsize=13)
        ax.grid(axis="x", alpha=0.3)
    fig.supxlabel("Out of 100 tries, how often the real hidden link is ranked above a fake one", fontsize=12.5)
    fig.suptitle("Part 1: guessing which brain regions are linked. Flat-space AI beats curved-space AI;\n"
                 "only a plain group average does as well as our improved version", fontsize=15, y=1.04)
    save(fig, "plain1_link_guessing.png",
         "\nHow to read this: each dot is a method's score (higher = better, 100 = perfect, 50 = coin flip). The short line through each dot is the range of\n"
         "uncertainty (95% interval): if two lines barely overlap, the gap is probably real. 'Group average' = how often each link appears across the training patients.")


# --------------------------------------------------------------------------------------- 2. flat vs curved
def flat_vs_curved() -> None:
    d = pd.read_csv(RES / "aim1_compare_paired.csv")
    d = d[(d.variant == "seedmean") & (d.subset == "all")]
    ip = pd.read_csv(RES / "improve_paired.csv")
    rows = [("a", "gcn_h24", "fhnn_cfg00", "Flat-space AI vs curved-space AI (basic)"),
            ("a", "gcn_h24", "fhnn_tuned", "Flat-space AI vs curved-space AI (tuned)"),
            ("a", "gcn_h24", "template", "Flat-space AI vs group average"),
            ("i", "E4_prior_d8_lr003", "E0_base", "Improved flat-space AI vs flat-space AI"),
            ("i", "E4_prior_d8_lr003", "template", "Improved flat-space AI vs group average")]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    for ax, band in zip(axes, ("Alpha", "Theta")):
        for y, (src, A, B, lab) in enumerate(rows):
            if src == "a":
                r = d[(d.band == band) & (d.A == A) & (d.B == B)].iloc[0]
                v, lo, hi = r.diff_roc_auc, r.diff_roc_auc_ci_lo, r.diff_roc_auc_ci_hi
            else:
                r = ip[(ip.band == band.lower()) & (ip.A == A) & (ip.B == B)].iloc[0]
                v, lo, hi = r["diff"], r.ci_lo, r.ci_hi
            col = BLUE if lo > 0 else ORANGE if hi < 0 else GREY
            ax.errorbar(100 * v, y, xerr=[[100 * (v - lo)], [100 * (hi - v)]], fmt="o", ms=10, color=col, capsize=5, lw=2.2)
            verdict = "first is better" if lo > 0 else "second is better" if hi < 0 else "no clear difference"
            ax.text(100 * hi + 0.12, y, f"{100 * v:+.1f}  ({verdict})", va="center", fontsize=11)
        ax.axvline(0, color="k", lw=1)
        ax.set_yticks(range(len(rows)), [r[3] for r in rows])
        ax.invert_yaxis()
        ax.set_xlim(-4.2, 6.2)
        ax.set_title(BAND[band], fontsize=13)
        ax.set_xlabel("Difference in score, in points out of 100\n(right of zero = the first method is better)")
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Is curved (hyperbolic) space better than flat space for brain networks? In our tests, no.", fontsize=15, y=1.02)
    save(fig, "plain2_flat_vs_curved.png",
         "\nHow to read this: each dot is the average score difference on the same test networks. Blue = the first method wins clearly, orange = the second wins clearly,\n"
         "grey = the gap is within noise. Averaged over 3 random starts; the last row uses 2 random starts. A difference of 1 point = 1 more correct guess per 100 tries.")


# --------------------------------------------------------------------------------------- 3. predicting impairment
def predicting_impairment() -> None:
    d = pd.read_csv(RES / "aim2_gcn_vs_fhnn.csv")
    names = {"M3": "Compare\nwhole brain\nmaps", "M4": "Every region's\nposition", "M1": "Distance from\ncentre\n(forest)", "M2": "Distance from\ncentre\n(curve fit)"}
    order = ["M3", "M4", "M1", "M2"]
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharey=True)
    fig.subplots_adjust(hspace=0.5, wspace=0.08)
    for i, band in enumerate(("alpha", "theta")):
        for j, task in enumerate(("current", "moca6m")):
            ax = axes[i, j]
            t = d[(d.band == band) & (d.task == task)].set_index("model")
            refs = (["ref_linreg_1m_moca"] if task == "moca6m" else []) + [f"ref_graph_{band}_hgb"]
            labels = [names[m] for m in order] + [{"ref_linreg_1m_moca": "Memory test\nat 1 month", f"ref_graph_{band}_hgb": "Basic network\nstatistics\n(no AI map)"}[r] for r in refs]
            ax.axhspan(0.5, 0.63, color="#ececec", zorder=0)
            ax.axhline(0.5, color="k", ls="--", lw=1)
            for x, m in enumerate(order + refs):
                r = t.loc[m]
                ax.errorbar(x - 0.11, r.gcn_balanced_accuracy, yerr=[[r.gcn_balanced_accuracy - r.gcn_ba_ci_lo], [r.gcn_ba_ci_hi - r.gcn_balanced_accuracy]],
                            fmt="o", ms=9, color=BLUE if m in order else DARK, capsize=4, lw=2, label="Flat-space AI (ours)" if x == 0 else None)
                if pd.notna(r.get("fhnn_balanced_accuracy")):
                    ax.errorbar(x + 0.11, r.fhnn_balanced_accuracy, yerr=[[r.fhnn_balanced_accuracy - r.fhnn_ba_ci_lo], [r.fhnn_ba_ci_hi - r.fhnn_balanced_accuracy]],
                                fmt="s", ms=8, color=ORANGE, capsize=4, lw=2, label="Curved-space AI" if x == 0 else None)
            ax.axvline(len(order) - 0.5, color="#bbb", lw=1)
            ax.set_xticks(range(len(labels)), labels, fontsize=10)
            ax.set_ylim(0.25, 1.0)
            n, imp = (71, 29) if task == "current" else (52, 16)
            ax.set_title(f"{band.capitalize()} rhythm: {'impaired at 1 month' if task == 'current' else 'impaired at 6 months'}  ({imp} of {n} patients)", fontsize=12.5)
            ax.grid(axis="y", alpha=0.25)
            ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["30", "40", "50", "60", "70", "80", "90", "100"])
            if j == 0:
                ax.set_ylabel("Score (%): 50 = coin flip")
            if i == 0 and j == 0:
                ax.legend(loc="upper left", fontsize=10)
            ax.text(len(order) - 0.55, 0.265, "AI brain-map methods", ha="right", fontsize=9.5, color="#555")
    fig.suptitle("Part 2: can the brain-network patterns tell which patients are cognitively impaired?\n"
                 "Mostly no: the AI methods stay inside the grey 'could be luck' zone", fontsize=15, y=1.03)
    save(fig, "plain3_predicting_impairment.png",
         "How to read this: the score averages 'impaired patients correctly flagged' and 'healthy patients correctly cleared', so 50 = a coin flip. Vertical lines are 95% uncertainty ranges.\n"
         "Grey zone = scores that shuffled-label tests produce by luck about 1 time in 20. No AI method passed the formal test after correcting for trying several methods.\n"
         "A simple memory test at 1 month predicts 6-month status far better than any brain-network method. 'Basic network statistics' was picked after the fact, so treat it as a hint only.")


# --------------------------------------------------------------------------------------- 4. random start
def random_start() -> None:
    pv = {}
    for feat in ("inv", "orig"):
        for s in (0, 1, 2):
            r = pd.read_csv(RES / f"improve_aim2_A2_P_alpha_s{s}_{feat}_moca6m.csv")
            pv[(feat, s)] = r[r.model == "M4"].iloc[0]
    fig, ax = plt.subplots(figsize=(12.5, 6.6))
    ax.axhspan(0.5, 0.63, color="#ececec", zorder=0)
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.axhline(0.806, color=DARK, ls=":", lw=1.8)
    ax.text(4.9, 0.815, "A memory test at 1 month alone scores 81", ha="right", fontsize=11, color=DARK)
    ax.text(4.9, 0.505, "coin flip", ha="right", va="bottom", fontsize=10.5)
    ax.text(-0.55, 0.625, "grey zone: could be luck", ha="left", va="bottom", fontsize=10, color="#666")
    ax.errorbar(0, 0.490, yerr=[[0.490 - 0.36], [0.64 - 0.490]], fmt="o", ms=10, color=GREY, capsize=5, lw=2)
    ax.text(0, 0.255, "49", ha="center", va="center", fontsize=11, weight="bold")
    for feat, mk, col, off, ty in (("inv", "o", GREEN, -0.12, 0.305), ("orig", "s", BLUE, 0.12, 0.265)):
        for s in (0, 1, 2):
            r = pv[(feat, s)]
            x = 1.4 + s * 1.3
            ax.errorbar(x + off, r.balanced_accuracy, yerr=[[r.balanced_accuracy - r.ba_ci_lo], [r.ba_ci_hi - r.balanced_accuracy]], fmt=mk, ms=10,
                        color=col, capsize=4, lw=2, label={"inv": "Improved model, features that ignore rotation", "orig": "Improved model, plain features"}[feat] if s == 0 else None)
            luck = f"{100 * r.perm_p:.1f}%" if r.perm_p < 0.1 else f"{100 * r.perm_p:.0f}%"
            ax.text(x, ty, f"{100 * r.balanced_accuracy:.0f}  (luck chance {luck})", ha="center", va="center", fontsize=10, color=col, weight="bold")
    ax.set_xticks([0, 1.4, 2.7, 4.0], ["Original\nflat-space AI\n(one run)", "Improved model\nrandom start 1\n(planned in advance)", "Improved model\nrandom start 2", "Improved model\nrandom start 3"])
    ax.set_xlim(-0.6, 4.95)
    ax.set_ylim(0.23, 1.0)
    ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["30", "40", "50", "60", "70", "80", "90", "100"])
    ax.set_ylabel("Score (%) for predicting 6-month impairment\n(alpha rhythm; 50 = coin flip)")
    ax.set_title("The one promising result swings by 14 points when only the\nmodel's random starting point changes", fontsize=14)
    ax.legend(loc="upper left", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "plain4_random_start.png",
         "How to read this: same 52 patients, same method; only the AI's random starting point differs. 'luck %' = how often shuffled labels score this well by chance.\n"
         "The planned run (start 1) is not convincing; later runs look better, but they use the same patients, so this is NOT independent confirmation. It was also one of\n"
         "64 results we looked at, and we picked it after seeing them. Treat it as an idea to test on new patients, not a finding.")


# --------------------------------------------------------------------------------------- 5. built-in setting
def built_in_setting() -> None:
    vals = {"Alpha": (89.4, 96.7), "Theta": (89.8, 96.7)}
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    x = np.arange(2)
    w = 0.34
    ax.bar(x - w / 2, [v[0] for v in vals.values()], w, color=ORANGE, label="With the original code's built-in squeeze (shrinks every point into a small ball)")
    ax.bar(x + w / 2, [v[1] for v in vals.values()], w, color=BLUE, label="Without it (what we used)")
    for xi, (a, b) in zip(x, vals.values()):
        ax.text(xi - w / 2, a + 0.2, f"{a:.1f}", ha="center", weight="bold")
        ax.text(xi + w / 2, b + 0.2, f"{b:.1f}", ha="center", weight="bold")
    ax.set_xticks(x, ["Alpha rhythm", "Theta rhythm"])
    ax.set_ylim(85, 100)
    ax.set_ylabel("Out of 100 tries, how often the real link\nis ranked above a fake one")
    ax.set_title("Switching off one built-in setting added about 7 points", fontsize=13.5)
    ax.legend(loc="upper center", fontsize=9.5, bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="y", alpha=0.3)
    save(fig, "plain5_built_in_setting.png")


if __name__ == "__main__":
    for f in (how_it_works, link_guessing, flat_vs_curved, predicting_impairment, random_start, built_in_setting):
        f()
