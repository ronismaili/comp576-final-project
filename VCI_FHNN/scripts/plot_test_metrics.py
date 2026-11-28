"""Plot TEST metrics (accuracy, loss, precision/AP, ROC-AUC) vs epoch, one line per run ("iteration").

Each input is a per-epoch curves CSV with a `split` column. Only the rows with split == "test" are used.
Two CSV formats are accepted:
  - Run 0 (plot_learning_curves.py): columns epoch, precision (= AP), roc, loss, accuracy
  - aim1_train_fold.py curves.csv:   columns epoch, ap, roc, loss, acc (and prec05)
The best (selected) epoch of each run is read from summary.json (best_val.epoch) or result.json
(best_epoch) in the CSV's folder, if present, and marked with a dot.

Rules (implementation plan, "Learning curves"): sweep runs have no test rows. Test curves exist only for
Run 0 (reference, NOT held-out) and for runs after the S3 freeze (Stage A onward). The test curve is for
display only. It must not change the best epoch, the winner or any other choice.

Usage (from VCI_FHNN/):
    conda run -n vci-fhnn python scripts/plot_test_metrics.py                       # Run 0 saved + rerun
    conda run -n vci-fhnn python scripts/plot_test_metrics.py \
        --run "Stage A fold 1=runs/aim1/stageA/fold1/curves.csv" --run "..." --name stageA
Output:
    figures/<name>_test_metrics.png       2 x 2 panels
    results/<name>_test_metrics.csv       the plotted values (table view) + one best-epoch row per run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Validated categorical slots (dataviz default palette, light surface): blue, orange, aqua, yellow, ...
# Orange is below 3:1 contrast on white, so each line also has a direct label, a line style and a table view.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STYLES = ["-", "--", "-.", ":"] * 2
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

PANELS = [("accuracy", "Accuracy"), ("loss", "Loss"), ("ap", "Precision (AP)"), ("roc", "ROC-AUC")]

DEFAULT_RUNS = [
    "Run 0 saved (2025)=results/run0_original/saved/run0_saved_learning_curves.csv",
    "Run 0 rerun (vci-fhnn)=results/run0_original/rerun/run0_rerun_learning_curves.csv",
]


def load_run(label: str, path: Path) -> tuple[pd.DataFrame, int | None]:
    d = pd.read_csv(path)
    d = d[d["split"].astype(str).str.lower() == "test"].copy()
    if d.empty:
        raise SystemExit(f"{path}: no test rows (sweep runs have none by design)")
    d = d.rename(columns={"acc": "accuracy"})
    if "ap" not in d.columns:
        d = d.rename(columns={"precision": "ap"})               # Run 0: 'precision' is average precision
    d = d[["epoch", "accuracy", "loss", "ap", "roc"]].sort_values("epoch")
    d.insert(0, "run", label)
    best = None
    for name in ("summary.json", "result.json"):
        f = path.parent / name
        if f.exists():
            j = json.loads(f.read_text(encoding="utf-8"))
            best = j.get("best_epoch") or (j.get("best_val") or {}).get("epoch")
            break
    return d, (int(best) if best is not None else None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", help='"label=path/to/curves.csv" (repeat); default: Run 0 saved + rerun')
    ap.add_argument("--name", default="run0", help="output tag")
    ap.add_argument("--note", default="Run 0 is a reference: the original code scores edges the encoder saw, "
                                       "so these test metrics are not held-out link prediction.")
    ap.add_argument("--band", default=None,
                    help="alternative band (e.g. Theta): default run = Run 0 rerun_<band>; outputs in figures/<band>/, results/<band>/")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from src.fhnn_data import band_subdir, load_config
    sub = band_subdir(load_config(), a.band)
    default = ([f"Run 0 rerun ({sub})=results/run0_original/rerun_{sub}/run0_rerun_learning_curves.csv"] if sub
               else DEFAULT_RUNS)
    specs = a.run or default
    if len(specs) > len(SERIES):
        raise SystemExit(f"at most {len(SERIES)} runs in one figure; use small multiples for more")

    runs = []
    for s in specs:
        label, p = s.split("=", 1)
        p = Path(p) if Path(p).is_absolute() else ROOT / p
        runs.append((label, *load_run(label, p)))

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True)
    for ax, (col, title) in zip(axes.flat, PANELS):
        for i, (label, d, best) in enumerate(runs):
            ax.plot(d["epoch"], d[col], color=SERIES[i], ls=STYLES[i], lw=2, label=label)
            if best is not None and (d["epoch"] == best).any():
                y = float(d.loc[d["epoch"] == best, col].iloc[0])
                ax.plot([best], [y], "o", ms=8, color=SERIES[i], mec="white", mew=2, zorder=3)
            # direct label at the line end (2 runs or fewer per panel stay readable)
            if len(runs) <= 4:
                ax.annotate(f"{d[col].iloc[-1]:.3f}", (d["epoch"].iloc[-1], d[col].iloc[-1]),
                            xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK2)
        ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.margins(x=0.08)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="o", ls="", ms=8, color=INK2, mec="white", mew=2))
    labels.append("Selected epoch (best validation)")
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Test metrics by epoch, for each run", x=0.01, ha="left", fontsize=12, fontweight="bold", y=0.995)
    fig.text(0.01, 0.005, a.note, fontsize=8, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))

    out_png = ROOT / "figures" / sub / f"{a.name}_test_metrics.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, facecolor="white")

    table = pd.concat([d for _, d, _ in runs], ignore_index=True)
    best_rows = []
    for label, d, best in runs:
        if best is not None and (d["epoch"] == best).any():
            r = d[d["epoch"] == best].iloc[0].to_dict()
            r["run"] = f"{label} [selected epoch]"
            best_rows.append(r)
    table = pd.concat([table, pd.DataFrame(best_rows)], ignore_index=True)
    out_csv = ROOT / "results" / sub / f"{a.name}_test_metrics.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    print(out_png)
    print(out_csv)
    if best_rows:
        print(pd.DataFrame(best_rows).set_index("run").round(3).to_string())


if __name__ == "__main__":
    main()
