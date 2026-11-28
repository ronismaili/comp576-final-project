"""Stage A: compare TRAIN and VALIDATION metrics across epochs for cfg36 (tuned) and cfg00 (baseline).

Reads logs/fhnn/fold{k}/curves.csv and logs/fhnn/baseline_cfg00/fold{k}/curves.csv. No test rows are used.
Outputs: figures/stageA_train_val_curves.png and results/aim1/stageA_train_val_gap.csv.
Usage: conda run -n vci-fhnn python scripts/aim1_stageA_train_val.py [--band Theta]
With --band <alternative band>: winner from fhnn_tuned_<band>, runs from logs/fhnn/<band>/,
outputs to figures/<band>/ and results/aim1/<band>/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fhnn_data import band_path, band_subdir, load_config, tuned_block   # noqa: E402

LOGS = ROOT / "logs" / "fhnn"
STYLE = {"train": (1.0, (0, (3, 2))), "val": (1.4, "-")}  # line style = split: train dashed, validation solid
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = [("loss", "Loss"), ("accuracy", "Accuracy (0.5)"), ("ap", "Average precision"), ("roc_auc", "ROC-AUC")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", default=None, help="alternative band (e.g. Theta); default = the primary band")
    band = ap.parse_args().band
    cfg_all = load_config()
    sub = band_subdir(cfg_all, band)
    win = tuned_block(cfg_all, band)["winner"]
    logs = band_path(LOGS, cfg_all, band)
    SETS = {win: (f"{win} (tuned)", logs / "fold{k}"), "cfg00": ("cfg00 (baseline)", logs / "baseline_cfg00" / "fold{k}")}
    COLORS = {win: "#257de0", "cfg00": "#f47230"}      # colour = setting
    fig_dir = band_path(ROOT / "figures", cfg_all, band)
    res_dir = band_path(ROOT / "results" / "aim1", cfg_all, band)
    band_note = f" ({sub})" if sub else ""
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharex=True)
    rows = []
    for cfg, (label, pat) in SETS.items():
        col = COLORS[cfg]
        for k in range(1, 6):
            d = Path(str(pat).format(k=k))
            c = pd.read_csv(d / "curves.csv")
            c = c[c.split.isin(["train", "val"])]
            r = json.loads((d / "result.json").read_text(encoding="utf-8"))
            b = r["best_epoch"]
            at = c[c.epoch == b].set_index("split")
            for j, (m, _) in enumerate(METRICS):
                ax = axes[j]
                for sp, (lw, ls) in STYLE.items():
                    s = c[c.split == sp]
                    ax.plot(s.epoch, s[m], color=col, lw=lw, ls=ls, alpha=0.8)
                ax.plot([b], [at.loc["val", m]], "o", ms=5.5, mfc=col, mec="white", mew=1.3, zorder=5)
            rows.append({"cfg": cfg, "fold": k, "best_epoch": b,
                         **{f"train_{m}": at.loc["train", m] for m, _ in METRICS},
                         **{f"val_{m}": at.loc["val", m] for m, _ in METRICS}})
    for j, (m, t) in enumerate(METRICS):
        ax = axes[j]
        ax.set_title(t, loc="left", fontsize=10.5)
        ax.set_xlabel("Epoch")
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    h = [plt.Line2D([], [], color=COLORS[c], lw=2, label=SETS[c][0]) for c in SETS]
    h += [plt.Line2D([], [], color=INK2, lw=1.2, ls=STYLE["train"][1], label="Train"),
          plt.Line2D([], [], color=INK2, lw=1.6, ls="-", label="Validation"),
          plt.Line2D([], [], marker="o", ls="", mfc=INK2, mec="white", ms=7, label="Best epoch")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(f"Train and validation metrics against epoch{band_note}, {win} and cfg00, folds 1-5 "
                 "(one line for each fold, no test data)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / "stageA_train_val_curves.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print(out)
    t = pd.DataFrame(rows)
    res_dir.mkdir(parents=True, exist_ok=True)
    t.to_csv(res_dir / "stageA_train_val_gap.csv", index=False)
    pd.set_option("display.width", 200)
    for cfg in SETS:
        x = t[t.cfg == cfg]
        print(f"\n{cfg}: best-epoch metrics (mean over 5 folds, SE)")
        for m, _ in METRICS:
            tr, va = x[f"train_{m}"], x[f"val_{m}"]
            print(f"  {m:9s} train {tr.mean():.4f} (±{tr.std()/np.sqrt(5):.4f})  val {va.mean():.4f} (±{va.std()/np.sqrt(5):.4f})  gap {tr.mean()-va.mean():+.4f}")
        print("  best epochs:", x.best_epoch.tolist())
    print("\nPer fold, ROC-AUC train / val")
    print(t.pivot(index="fold", columns="cfg", values=["train_roc_auc", "val_roc_auc"]).round(4).to_string())


if __name__ == "__main__":
    main()
