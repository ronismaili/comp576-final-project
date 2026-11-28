"""Stage A: retrain the frozen sweep winner and cfg00 on folds 1-5 with test scoring (any band).

Run it after `run_sweep.py freeze [--band <Band>]` wrote fhnn_tuned (primary) or fhnn_tuned_<band>:
  winner  settings from fhnn_tuned[_<band>]        -> logs/fhnn/[<band>/]fold{k}/
  cfg00   settings from sweep.baseline               -> logs/fhnn/[<band>/]baseline_cfg00/fold{k}/
The primary band (alpha) has no <band>/ level, so its folders are logs/fhnn/fold{k} and logs/fhnn/baseline_cfg00/fold{k}.
Budget = sweep.s2 (the S2 budget). --with-test scores the test edges for display and for aim1_eval.py only;
test metrics never change the training or the best epoch. The runs are deterministic, so each best epoch and
validation AUC must equal the matching S2 run (checked and written to results/aim1/[<band>/]stageA_run_repro_check.csv;
aim1_stageA_compare.py writes its own stageA_repro_check.csv).
--threads: default = the run_sweep.py default with 4 workers (physical cores / 4), the thread count of the sweep runs.

Usage:  conda run -n vci-fhnn python scripts/aim1_stageA_run.py --band Theta [--workers 5] [--threads N]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from src.fhnn_data import ROOT, band_subdir, load_config, tuned_block   # noqa: E402
from run_sweep import KEYS, child_env, flag, norm                       # noqa: E402

TRAIN = HERE / "aim1_train_fold.py"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--band", required=True)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2 // 4),
                    help="torch threads per run (default: as run_sweep.py with 4 workers)")
    a = ap.parse_args()
    cfg = load_config()
    sub = band_subdir(cfg, a.band)
    tuned = tuned_block(cfg, a.band)
    if not tuned:
        sys.exit(f"no {'fhnn_tuned_' + sub if sub else 'fhnn_tuned'} block in the config: "
                 f"run `run_sweep.py freeze --band {a.band}` first")
    sw = cfg["sweep"]
    win = tuned["winner"]
    sets = {win: tuned, "cfg00": sw["baseline"]}
    logs = ROOT / "logs" / "fhnn" / sub
    dirs = {win: logs / "fold{k}", "cfg00": logs / "baseline_cfg00" / "fold{k}"}
    budget = sw["s2"]

    jobs = []
    for c, s in sets.items():
        for k in budget["folds"]:
            out = Path(str(dirs[c]).format(k=k))
            cmd = [sys.executable, str(TRAIN), "--fold", str(k), "--out", str(out), "--band", a.band, "--with-test",
                   "--epochs", str(budget["epochs"]), "--patience", str(budget["patience"]),
                   "--min-epochs", str(budget["min_epochs"]), "--threads", str(a.threads)]
            for key in KEYS:
                v = norm(key, s[key])
                cmd += [flag(key), "None" if v is None else str(v)]
            jobs.append((c, k, out, cmd))

    def run(job):
        c, k, out, cmd = job
        out.mkdir(parents=True, exist_ok=True)
        with (out / "stdout.txt").open("w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=child_env()).returncode
        print(f"  {c} fold{k} exit {rc}", flush=True)
        return rc

    print(f"Stage A ({sub}): {win} and cfg00 on folds {budget['folds']}, {len(jobs)} runs", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        codes = list(ex.map(run, jobs))
    print("all exit codes:", codes)

    rows = []
    for c, k, out, _ in jobs:
        r = json.loads((out / "result.json").read_text(encoding="utf-8"))
        s2p = ROOT / "logs" / "fhnn" / (f"sweep_{sub}" if sub else "sweep") / f"{c}_S2_fold{k}" / "result.json"
        s2 = json.loads(s2p.read_text(encoding="utf-8")) if s2p.exists() else {}
        rows.append({"cfg": c, "fold": k, "stageA_best_epoch": r.get("best_epoch"), "s2_best_epoch": s2.get("best_epoch"),
                     "stageA_val_auc": r.get("val", {}).get("roc_auc"), "s2_val_auc": s2.get("val", {}).get("roc_auc"),
                     "stageA_test_auc": r.get("test", {}).get("roc_auc"), "status": r.get("status")})
    df = pd.DataFrame(rows)
    df["match"] = (df.stageA_best_epoch == df.s2_best_epoch) & ((df.stageA_val_auc - df.s2_val_auc).abs() < 1e-6)
    res = ROOT / "results" / "aim1" / sub
    res.mkdir(parents=True, exist_ok=True)
    df.to_csv(res / "stageA_run_repro_check.csv", index=False)
    print(df.to_string(index=False))
    return 0 if all(c == 0 for c in codes) else 1


if __name__ == "__main__":
    sys.exit(main())
