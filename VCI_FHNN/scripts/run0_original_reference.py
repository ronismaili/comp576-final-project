"""Run 0: the ORIGINAL FHNN pipeline, unchanged, as a reference run.

This is the first run in the run order (config/study_config.yaml -> run_order).
It copies fhnn_vci_public/ to runs/run0_original/repo/ and runs the copy, so the
original repository is never modified.

What "original" means (no code changes):
  step1  reads the 29 MAT files in data_matlab/phaseconnectivity_rois, band[2] = ALPHA,
         one global threshold = 95th percentile of all values pooled.
  step2  the .vscode/launch.json / README command (HyboNet, Lorentz, dim 3, lr 0.05, ...),
         random 70/20/10 split over recordings (seed 42).

The metrics this run logs are NOT held-out link prediction: the code scores all edges,
most of which the encoder sees as input. Use the numbers only to compare with the
saved run (logs/lp/2025_6_16/12: val ROC 0.957 / AP 0.916, test ROC 0.951 / AP 0.895)
and with the corrected pipeline (Stage A onward).

Two modes for step1:
  --step1 saved  (default) keep the repo's saved data/vci/*.npy from the original run. This is the
                 exact reproduction: os.listdir() gives a different file order on Google Drive, and
                 the seed-42 split assigns graphs by position, so a new step1 changes the split.
  --step1 rerun  run the original step1 again on this drive (same 29 matrices, new order).

Other band (reference for an alternative band; the only change is the band index read by step1, working copy only):
    conda run -n vci-fhnn python scripts/run0_original_reference.py --step1 rerun --band Theta
    -> runs/run0_original/rerun_theta/repo/, results/run0_original/rerun_theta/summary.json
Usage:
    conda run -n vci-fhnn python scripts/run0_original_reference.py [--step1 saved|rerun] [--force]
Output:
    runs/run0_original/<mode>/repo/             the working copy (logs inside it)
    results/run0_original/<mode>/summary.json   threshold, graph counts, best val/test metrics
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                     # .../VCI_FHNN
SRC = ROOT / "fhnn_vci_public"
WORK = OUT = None                                             # set in main() from --step1

# Exact arguments from fhnn_vci_public/.vscode/launch.json
STEP2_ARGS = ["--task", "lp", "--act", "None", "--dataset", "vci", "--model", "HyboNet",
              "--lr", "0.05", "--dim", "3", "--num-layers", "2", "--bias", "1",
              "--dropout", "0.25", "--weight-decay", "1e-3", "--manifold", "Lorentz",
              "--log-freq", "5", "--cuda", "-1", "--patience", "50", "--grad-clip", "0.1",
              "--seed", "1234", "--save", "1"]
SAVED_RUN = {"val_roc": 0.957, "val_ap": 0.916, "test_roc": 0.951, "test_ap": 0.895}
SKIP = shutil.ignore_patterns("logs", "old_code_unused", "__pycache__", ".git", "desktop.ini")


def run(cmd: list[str], log: Path) -> None:
    env = dict(os.environ, MPLBACKEND="Agg")                   # step1 calls plt.show()
    with log.open("w", encoding="utf-8") as fh:
        p = subprocess.run(cmd, cwd=WORK, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        sys.exit(f"Failed ({p.returncode}): {' '.join(cmd)}\nSee {log}")


TRAIN_LOG_TARGET = ("            train_index_to_embeddings_dict = batch_learning_for_index_to_embeddings_dict("
                    "model, train_graph_data_dicts, optimizer, lr_scheduler, args)\n")
TRAIN_LOG_PATCH = (
    "            model.epoch_stats = dict.fromkeys(['loss', 'roc', 'ap', 'acc', 'num_correct', 'num_true', 'num_false', "
    "'num_graphs', 'num_total', 'num_updates'], 0); model.epoch_stats.update(prefix='train', epoch=epoch)  # RUN0 TRAIN LOG\n"
    + TRAIN_LOG_TARGET +
    "            logging.info('Train Epoch: {:04d} {}'.format(epoch + 1, model.report_epoch_stats()[1]))  # RUN0 TRAIN LOG\n")


def add_train_log(step2: Path) -> None:
    """Log the training metrics of each epoch (the original code discards them).

    Only bookkeeping changes: epoch_stats is reset before the training batches and reported after them.
    epoch_stats is never used for gradients or random numbers, so training is unchanged
    (check: the best validation/test metrics stay identical to a run without the patch).
    """
    text = step2.read_text(encoding="utf-8")
    if text.count(TRAIN_LOG_TARGET) != 1:
        sys.exit("Cannot find the batch-learning call in step2; the training log patch was not applied")
    step2.write_text(text.replace(TRAIN_LOG_TARGET, TRAIN_LOG_PATCH), encoding="utf-8")


def parse_metrics(line: str) -> dict:
    """'Val set results: val Phase of Epoch 82: Precision 0.94, ROC 0.97, ...' -> {'epoch': 82, 'precision': 0.94, 'roc': 0.97, ...}
    In this code 'Precision' is sklearn average_precision_score (AP)."""
    out = {k.lower(): float(v) for k, v in re.findall(r"([A-Za-z]+) (-?\d+(?:\.\d+)?(?:e-?\d+)?)(?:,|$)", line)}
    ep = re.search(r"Epoch (\d+):", line)
    if ep:
        out["epoch"] = int(ep.group(1)) + 1                    # logged 0-based
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--step1", choices=["saved", "rerun"], default="saved",
                    help="saved = keep the original run's data/vci arrays (exact reproduction)")
    ap.add_argument("--force", action="store_true", help="delete an earlier working copy first")
    ap.add_argument("--no-train-log", action="store_true",
                    help="do not add the per-epoch training-metric log line to the working copy")
    ap.add_argument("--band", default=None,
                    help="alternative band (e.g. Theta): needs --step1 rerun; the working copy's step1 reads that band "
                         "instead of band[2] (alpha). Output folders get the suffix _<band>.")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from src.fhnn_data import BAND_NAMES, band_subdir, load_config
    sub = band_subdir(load_config(), args.band)
    if sub and args.step1 != "rerun":
        sys.exit("--band needs --step1 rerun (the saved data/vci arrays are alpha)")
    band_idx = {v.lower(): k for k, v in BAND_NAMES.items()}[sub] if sub else 2
    mode = f"{args.step1}_{sub}" if sub else args.step1
    global WORK, OUT
    WORK = ROOT / "runs" / "run0_original" / mode / "repo"
    OUT = ROOT / "results" / "run0_original" / mode

    if WORK.exists():
        if not args.force:
            sys.exit(f"{WORK} exists. Use --force to start again.")
        shutil.rmtree(WORK)
    WORK.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SRC, WORK, ignore=SKIP)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Copied {SRC} -> {WORK}")

    if sub:
        # the ONLY change to the original pipeline: step1 reads another band of the same MAT files (working copy only)
        s1 = WORK / "step1_ import_plv_matrices.py"
        text = s1.read_text(encoding="utf-8")
        if text.count("['band'][2]") != 2:
            sys.exit("Cannot find the two ['band'][2] reads in step1; the band patch was not applied")
        s1.write_text(text.replace("['band'][2]", f"['band'][{band_idx}]"), encoding="utf-8")
        print(f"step1: band[2] -> band[{band_idx}] ({BAND_NAMES[band_idx]}) in the working copy")
    if args.step1 == "rerun":
        print(f"step1 (original): {BAND_NAMES[band_idx].lower()}, 29 files, global 95th-percentile threshold")
        run([sys.executable, "step1_ import_plv_matrices.py"], OUT / "step1_stdout.txt")
    else:
        if not (WORK / "data" / "vci" / "vci_plv_rms.npy").exists():
            sys.exit("No saved data/vci/vci_plv_rms.npy in the repo copy; use --step1 rerun")
        print("step1: using the original run's saved data/vci arrays (exact reproduction)")
    if not args.no_train_log:
        add_train_log(WORK / "step2_train_graph_iteration.py")
        print("step2: added the per-epoch training-metric log line (working copy only)")
    print("step2 (original): launch.json command")
    run([sys.executable, "step2_train_graph_iteration.py", *STEP2_ARGS], OUT / "step2_stdout.txt")

    logs = sorted((WORK / "logs" / "lp").rglob("log.txt"), key=lambda p: p.stat().st_mtime)
    if not logs:
        sys.exit("step2 wrote no log.txt")
    text = logs[-1].read_text(encoding="utf-8", errors="replace")
    val = next((parse_metrics(l) for l in text.splitlines() if "Val set results:" in l), {})
    test = next((parse_metrics(l) for l in text.splitlines() if "Test set results:" in l), {})
    n = {s: re.search(rf"Number of {s} Graph Data Dicts in List: (\d+)", text) for s in ("Train", "Validation", "Test")}
    params = re.search(r"Total number of parameters: (\d+)", text)

    summary = {
        "run": "run0_original_reference",
        "step1_mode": args.step1,
        "band": (f"{BAND_NAMES[band_idx]} (band[{band_idx}]; the original step1 reads band[2] = Alpha)" if sub
                 else "Alpha (band[2], as in the original step1)"),
        "threshold": "global 95th percentile, pooled over the 29 files",
        "threshold_value": float((WORK / "data" / "vci" / "vci_threshold.txt").read_text().split()[0]),
        "graphs": {s.lower(): int(m.group(1)) if m else None for s, m in n.items()},
        "n_parameters": int(params.group(1)) if params else None,
        "best_val": val,
        "best_test": test,
        "saved_run_2025_6_16_12": SAVED_RUN,
        "log": str(logs[-1].relative_to(ROOT)),
        "warning": "Not held-out link prediction: the original code scores all edges, most of them "
                   "visible to the encoder. Reference only.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
