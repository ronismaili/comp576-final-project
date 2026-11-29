"""Plot FHNN learning curves: accuracy, loss, precision (AP) and ROC-AUC vs epoch,
for train, validation and test, from a step2 log.txt.

The log needs 'Train Epoch:' lines (run0_original_reference.py adds them to its working copy),
plus the original 'Val Epoch:' / 'Test Epoch:' lines and 'Val set results:' (the selected epoch).

Usage:
    conda run -n vci-fhnn python scripts/plot_learning_curves.py                 # both Run 0 modes
    conda run -n vci-fhnn python scripts/plot_learning_curves.py --log <log.txt> --name <tag>
Output:
    figures/<name>_learning_curves.png   2 x 2 panels
    results/<...>/<name>_learning_curves.csv   the plotted values (table view)
"""

from __future__ import annotations

import argparse
import re
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"

LINE = re.compile(r"(Train|Val|Test) Epoch: (\d+) \w+ Phase of Epoch \d+: Precision ([\d.]+), ROC ([\d.]+), "
                  r"Loss ([\d.]+), Accuracy ([\d.]+)")
SELECTED = re.compile(r"Val set results: val Phase of Epoch (\d+):")

# Reference categorical palette, slots 1-3 (validated: CVD dE 12.6, normal dE 28.1; orange/aqua
# are below 3:1 contrast on white, so every line also carries a direct label).
COLORS = {"train": "#257de0", "validation": "#f47230", "test": "#00b894"}
NAMES = {"Train": "train", "Val": "validation", "Test": "test"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
PANELS = [("accuracy", "Accuracy"), ("loss", "Loss (margin)"),
          ("precision", "Precision (average precision)"), ("roc", "ROC-AUC")]


def parse(log: Path) -> tuple[pd.DataFrame, int | None]:
    rows, selected = [], None
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = LINE.search(line)
        if m:
            split, ep, ap, roc, loss, acc = m.groups()
            rows.append({"split": NAMES[split], "epoch": int(ep), "precision": float(ap),
                         "roc": float(roc), "loss": float(loss), "accuracy": float(acc)})
        s = SELECTED.search(line)
        if s:
            selected = int(s.group(1)) + 1                  # logged 0-based; plotted 1-based
    df = pd.DataFrame(rows)
    if df.empty or "train" not in set(df.split):
        sys.exit(f"{log}: no 'Train Epoch:' lines. Run run0_original_reference.py without --no-train-log.")
    return df, selected


def label_ends(ax, ends: list[tuple[str, float]]) -> None:
    """Direct labels at the right end of each line, nudged apart so they do not collide."""
    lo, hi = ax.get_ylim()
    gap = 0.07 * (hi - lo)
    placed = []
    for name, y in sorted(ends, key=lambda t: t[1]):
        if placed and y - placed[-1][1] < gap:
            y = placed[-1][1] + gap
        placed.append((name, y))
    x = ax.get_xlim()[1]
    for name, y in placed:
        ax.annotate(name, xy=(x, y), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK, annotation_clip=False)


def plot(df: pd.DataFrame, selected: int | None, title: str, subtitle: str, out: Path) -> None:
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True)
    for ax, (col, label) in zip(axes.ravel(), PANELS):
        ends = []
        for split in ("train", "validation", "test"):
            d = df[df.split == split].sort_values("epoch")
            ax.plot(d.epoch, d[col], color=COLORS[split], lw=1.6, label=split, solid_capstyle="round")
            ends.append((split, float(d[col].iloc[-1])))
        if selected:
            ax.axvline(selected, color=INK2, lw=1, ls=(0, (3, 3)))
        ax.set_title(label, loc="left", fontsize=10, color=INK)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.margins(x=0.01)
        label_ends(ax, ends)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    if selected:
        axes[0, 0].annotate(f"selected epoch {selected}\n(best validation)", xy=(selected, axes[0, 0].get_ylim()[0]),
                            xytext=(-6, 6), textcoords="offset points", ha="right", va="bottom",
                            fontsize=8, color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.99, 0.995))
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.945, textwrap.fill(subtitle, 125), ha="left", va="top", fontsize=8.5, color=INK2)
    fig.text(0.01, 0.012,
             "Train: training mode (dropout on), averaged over batches. Validation/test: all edges of the held-out "
             "graphs, most of which the encoder sees as input,\nso these are NOT held-out link-prediction scores "
             "(original code). Precision = average precision.", ha="left", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 0.97, 0.89))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", type=Path, help="a step2 log.txt (default: both Run 0 modes)")
    ap.add_argument("--name", default=None, help="output name tag")
    ap.add_argument("--band", default=None, help="alternative band (e.g. Theta): Run 0 rerun_<band>, figure in figures/<band>/")
    args = ap.parse_args()
    import json
    sys.path.insert(0, str(ROOT))
    from src.fhnn_data import band_subdir, load_config
    sub = band_subdir(load_config(), args.band)
    fig_dir = FIG / sub if sub else FIG

    jobs = []
    if args.log:
        jobs.append((args.log, args.name or args.log.parent.name, args.log.parent, args.name or "custom"))
    else:
        modes = ((("rerun", "step1 run again on this drive"),) if sub else
                 (("saved", "exact reproduction of the June 2025 run"),
                  ("rerun", "step1 run again on this drive (different test recordings)")))
        for mode, desc in modes:
            d = f"{mode}_{sub}" if sub else mode
            logs = sorted((ROOT / "runs" / "run0_original" / d / "repo" / "logs" / "lp").rglob("log.txt"))
            if logs:
                jobs.append((logs[-1], f"run0_{mode}", ROOT / "results" / "run0_original" / d, desc))
    for log, name, res_dir, desc in jobs:
        df, selected = parse(log)
        n = df.groupby("split").size().to_dict()
        sj = res_dir / "summary.json"
        thr = json.loads(sj.read_text(encoding="utf-8")).get("threshold_value") if sj.exists() else None
        band = (sub or "alpha")
        out = fig_dir / f"{name}_learning_curves.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        thr_txt = f", global threshold {thr:.3f}" if thr is not None else ""
        plot(df, selected,
             f"FHNN learning curves, Run 0 ({name.replace('run0_', '')}{', ' + sub if sub else ''})",
             f"Original pipeline: 29 recordings (20 train / 5 validation / 4 test), {band} band{thr_txt}, "
             f"HyboNet dim 3. {desc}. Epochs logged: {n.get('train', 0)}.",
             out)
        res_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(res_dir / f"{name}_learning_curves.csv", index=False)
        print(f"{out}  (selected epoch {selected}, {len(df)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
