"""Plot one run's learning curves: curves.csv -> curves.png (2 x 2: Loss, Accuracy, Precision, ROC-AUC).

Lines: train / validation / test (when present). In the Precision panel, AP is solid and precision at
probability 0.5 is dashed. A vertical dashed line marks the best epoch (from result.json).
aim1_train_fold.py calls plot_run() at the end of every run.

Usage:
    conda run -n vci-fhnn python scripts/plot_curves.py <run_folder> [<run_folder> ...]
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import pandas as pd               # noqa: E402

# Reference categorical palette, slots 1-3 (validated: CVD dE 12.6, normal dE 28.1). Orange and aqua are
# below 3:1 contrast on white, so every line also carries a direct label.
COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
NAMES = {"train": "train", "val": "validation", "test": "test"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
PANELS = [("loss", "Loss"), ("accuracy", "Accuracy (p ≥ 0.5)"),
          ("ap", "Precision: AP (solid), at p = 0.5 (dashed)"), ("roc_auc", "ROC-AUC")]


def _label_ends(ax, ends):
    lo, hi = ax.get_ylim()
    gap, placed = 0.07 * (hi - lo), []
    for name, y in sorted(ends, key=lambda t: t[1]):
        if placed and y - placed[-1][1] < gap:
            y = placed[-1][1] + gap
        placed.append((name, y))
    x = ax.get_xlim()[1]
    for name, y in placed:
        ax.annotate(name, xy=(x, y), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK, annotation_clip=False)


def plot_run(run: Path, out: Path | None = None, res: dict | None = None) -> Path:
    """res: the run's result dict (default: read result.json from the run folder)."""
    run = Path(run)
    df = pd.read_csv(run / "curves.csv")
    if res is None:
        res = json.loads((run / "result.json").read_text()) if (run / "result.json").exists() else {}
    best = res.get("best_epoch")
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True)
    splits = [s for s in ("train", "val", "test") if s in set(df.split)]
    for ax, (col, title) in zip(axes.ravel(), PANELS):
        ends = []
        for s in splits:
            d = df[df.split == s].sort_values("epoch")
            ax.plot(d.epoch, d[col], color=COLORS[s], lw=1.6, label=NAMES[s])
            if col == "ap" and "precision_05" in d:
                ax.plot(d.epoch, d["precision_05"], color=COLORS[s], lw=1.2, ls=(0, (4, 3)))
            ends.append((NAMES[s], float(d[col].iloc[-1])))
        if best:
            ax.axvline(best, color=INK2, lw=1, ls=(0, (3, 3)))
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.margins(x=0.01)
        _label_ends(ax, ends)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    if best:
        axes[0, 0].annotate(f"best epoch {best}", xy=(best, axes[0, 0].get_ylim()[1]), xytext=(-4, -4),
                            textcoords="offset points", ha="right", va="top", fontsize=8, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=len(splits), frameon=False, fontsize=9, bbox_to_anchor=(0.99, 0.995))
    st = res.get("settings", {})
    sub = (f"fold {res.get('fold', '?')}, band {res.get('band', '?')}, status {res.get('status', '?')}. "
           + ", ".join(f"{k}={v}" for k, v in st.items())
           + ". Validation/test = held-out edges + fixed non-edges, mean over graphs; train = training edges, "
             "evaluation mode.")
    fig.suptitle(f"FHNN learning curves: {run.name}", x=0.01, y=0.985, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.945, textwrap.fill(sub, 140), ha="left", va="top", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 0.97, 0.87))
    out = out or run / "curves.png"
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(plot_run(Path(p)))
