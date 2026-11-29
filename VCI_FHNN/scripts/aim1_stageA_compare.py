"""Stage A: compare the tuned setting (cfg36) with the baseline (cfg00) on the TEST pairs, across epochs.

Inputs (after the S3 freeze):
    logs/fhnn/fold{k}/curves.csv, result.json                   tuned setting, folds 1-5, run with --with-test
    logs/fhnn/baseline_cfg00/fold{k}/curves.csv, result.json    baseline, folds 1-5, run with --with-test
    logs/fhnn/sweep/<cfg>_S2_fold{k}/result.json                the S2 runs, for the reproduction check

Outputs:
    figures/stageA_test_curves_cfg36_vs_cfg00.png    test loss, accuracy, AP and ROC-AUC against epoch (one thin line for each fold)
    results/aim1/stageA_test_compare.csv             test and validation metrics at the best epoch, for each fold and setting
    results/aim1/stageA_repro_check.csv              Stage A against S2: best epoch and validation AUC (tolerance 1e-4)

The best epoch comes from the VALIDATION score (as in training). The test curve is for display only.
Usage (from anywhere):  conda run -n vci-fhnn python scripts/aim1_stageA_compare.py [--band Theta]
With --band <alternative band>: the winner comes from fhnn_tuned_<band>, runs from logs/fhnn/<band>/, S2 runs from
logs/fhnn/sweep_<band>/, outputs go to results/aim1/<band>/ and figures/<band>/.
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
SETS: dict = {}   # filled in main(): {winner: (label, run folder pattern, colour), "cfg00": (...)}


def make_sets(win: str, logs: Path) -> dict:
    return {win: (f"{win} (tuned)", logs / "fold{k}", "#257de0"),
            "cfg00": ("cfg00 (baseline)", logs / "baseline_cfg00" / "fold{k}", "#f47230")}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = [("loss", "Test loss"), ("accuracy", "Test accuracy (threshold 0.5)"), ("ap", "Test average precision"),
           ("roc_auc", "Test ROC-AUC")]
FOLDS = [1, 2, 3, 4, 5]


def load(cfg: str, k: int):
    d = Path(str(SETS[cfg][1]).format(k=k))
    return pd.read_csv(d / "curves.csv"), json.loads((d / "result.json").read_text(encoding="utf-8"))


def main() -> None:
    global SETS
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", default=None, help="alternative band (e.g. Theta); default = the primary band")
    band = ap.parse_args().band
    cfg_all = load_config()
    sub = band_subdir(cfg_all, band)
    win = tuned_block(cfg_all, band)["winner"]
    SETS = make_sets(win, band_path(LOGS, cfg_all, band))
    sweep_dir = LOGS / (f"sweep_{sub}" if sub else "sweep")
    res_dir = band_path(ROOT / "results" / "aim1", cfg_all, band)
    fig_dir = band_path(ROOT / "figures", cfg_all, band)
    band_note = f" ({sub})" if sub else ""
    rows, repro = [], []
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True)
    for cfg, (label, _, col) in SETS.items():
        for k in FOLDS:
            c, r = load(cfg, k)
            t = c[c.split == "test"]
            assert len(t) > 0, f"{cfg} fold {k}: no test rows"
            for ax, (m, _) in zip(axes.ravel(), METRICS):
                ax.plot(t.epoch, t[m], color=col, lw=1.2, alpha=0.85, solid_capstyle="round")
                b = t[t.epoch == r["best_epoch"]]
                ax.plot(b.epoch, b[m], "o", ms=6, mfc=col, mec="white", mew=1.5, zorder=5)
            rows.append({"cfg": cfg, "fold": k, "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                         **{f"test_{m}": r["test"][m] for m in ("roc_auc", "ap", "accuracy", "loss")},
                         **{f"val_{m}": r["val"][m] for m in ("roc_auc", "ap")}, "n_test_graphs": r["n_graphs"]["test"]})
            s2 = json.loads((sweep_dir / f"{cfg}_S2_fold{k}" / "result.json").read_text(encoding="utf-8"))
            repro.append({"cfg": cfg, "fold": k, "stageA_best_epoch": r["best_epoch"], "s2_best_epoch": s2["best_epoch"],
                          "stageA_val_auc": r["val"]["roc_auc"], "s2_val_auc": s2["val"]["roc_auc"],
                          "match": r["best_epoch"] == s2["best_epoch"] and abs(r["val"]["roc_auc"] - s2["val"]["roc_auc"]) <= 1e-4})
    for ax, (_, title) in zip(axes.ravel(), METRICS):
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    handles = [plt.Line2D([], [], color=v[2], lw=2, label=f"{v[0]} (one line for each fold)") for v in SETS.values()]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="#999999", mec="white", ms=7, label="Best epoch (by validation)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(f"Test metrics against epoch{band_note}: {win} (tuned) and cfg00 (baseline), folds 1-5",
                 x=0.01, ha="left", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / f"stageA_test_curves_{win}_vs_cfg00.png"
    fig.savefig(out, dpi=160, facecolor="white")
    print(out)

    tab = pd.DataFrame(rows)
    res_dir.mkdir(parents=True, exist_ok=True)
    tab.to_csv(res_dir / "stageA_test_compare.csv", index=False)
    rp = pd.DataFrame(repro)
    rp.to_csv(res_dir / "stageA_repro_check.csv", index=False)

    w = tab.pivot(index="fold", columns="cfg", values="test_roc_auc")
    wa = tab.pivot(index="fold", columns="cfg", values="test_ap")
    print("\nTest ROC-AUC at the best epoch\n", w.round(4).to_string())
    print("\nTest AP at the best epoch\n", wa.round(4).to_string())
    for name, x in (("ROC-AUC", w), ("AP", wa)):
        d = x[win] - x["cfg00"]
        print(f"\n{win} - cfg00, test {name}: mean {d.mean():+.4f}, SE {d.std() / np.sqrt(len(d)):.4f}, folds better {(d > 0).sum()}/{len(d)}")
        print(f"  means: {win} {x[win].mean():.4f}  cfg00 {x['cfg00'].mean():.4f}")
    print("\nReproduction check (Stage A against S2)\n", rp.to_string(index=False))


if __name__ == "__main__":
    main()
