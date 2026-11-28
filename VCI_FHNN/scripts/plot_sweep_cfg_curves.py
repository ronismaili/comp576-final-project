"""Plot the learning curves of one sweep setting across the S2 folds.

Usage: python scripts/plot_sweep_cfg_curves.py cfg36 [--stage S2] [--out figures/<name>.png]

Reads logs/fhnn/sweep/<cfg>_<stage>_fold<k>/curves.csv and result.json. One panel for each metric
(loss, accuracy, average precision, ROC-AUC). Train = blue, validation = orange. One thin line for each fold.
A dot marks the best epoch of each fold on its validation line. No test data is read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "logs" / "fhnn" / "sweep"
TRAIN, VAL = "#257de0", "#f47230"          # categorical slots 1 and 2 of the reference palette
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = [("loss", "Loss"), ("accuracy", "Accuracy (threshold 0.5)"), ("ap", "Average precision"),
           ("roc_auc", "ROC-AUC")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg")
    ap.add_argument("--stage", default="S2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--band", default=None, help="alternative band (e.g. Theta): reads logs/fhnn/sweep_<band>/")
    a = ap.parse_args()
    global RUNS
    import sys
    sys.path.insert(0, str(ROOT))
    from src.fhnn_data import band_subdir, load_config
    sub = band_subdir(load_config(), a.band)
    if sub:
        RUNS = ROOT / "logs" / "fhnn" / f"sweep_{sub}"

    runs = sorted(RUNS.glob(f"{a.cfg}_{a.stage}_fold*"))
    if not runs:
        raise SystemExit(f"no runs found for {a.cfg} {a.stage}")
    data = []
    for r in runs:
        fold = int(r.name.rsplit("fold", 1)[1])
        c = pd.read_csv(r / "curves.csv")
        c = c[c.split.isin(["train", "val"])]                       # never test
        best = json.loads((r / "result.json").read_text(encoding="utf-8"))["best_epoch"]
        data.append((fold, c, best))

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True)
    for ax, (m, title) in zip(axes.ravel(), METRICS):
        for fold, c, best in data:
            for split, col in (("train", TRAIN), ("val", VAL)):
                s = c[c.split == split]
                ax.plot(s.epoch, s[m], color=col, lw=1.2, alpha=0.85, solid_capstyle="round")
            v = c[(c.split == "val") & (c.epoch == best)]
            ax.plot(v.epoch, v[m], "o", ms=6, mfc=VAL, mec="white", mew=1.5, zorder=5)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    handles = [plt.Line2D([], [], color=TRAIN, lw=2, label="Train (one line for each fold)"),
               plt.Line2D([], [], color=VAL, lw=2, label="Validation (one line for each fold)"),
               plt.Line2D([], [], marker="o", ls="", mfc=VAL, mec="white", ms=7, label="Best epoch of a fold")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(f"{a.cfg}{f' ({sub})' if sub else ''}: learning curves, {a.stage}, folds {', '.join(str(d[0]) for d in data)}",
                 x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    out = Path(a.out) if a.out else ROOT / "figures" / sub / f"sweep_{a.cfg}_{a.stage}_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
