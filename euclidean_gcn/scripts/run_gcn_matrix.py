"""Euclidean GCN Aim 1 matrix: model size x seed x band x training cohorts x 5 folds (no clipping), in parallel on CPU.

  sizes    hidden 24  (2259 parameters, matches the FHNN baseline, 2287)
           hidden 128 (12035 parameters, matches the tuned FHNN size, 12169); all other settings stay at baseline
  seeds    0, 1, 2   (the seed changes initialisation and negative sampling; folds and fixed validation/test edges are fixed)
  cohorts  VCI,MCI (augmented) and VCI (ablation)

Output: euclidean_gcn/runs/gcn_matrix/h<hidden>/seed<s>/<band>/<cohorts>/fold<k>/   (git-ignored; resumable)
Usage (repo root):  euclidean_gcn\\.venv\\Scripts\\python.exe euclidean_gcn\\scripts\\run_gcn_matrix.py [--workers 8] [--threads 3]
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs" / "gcn_matrix"
TRAIN = HERE / "train_fold.py"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--bands", default="Alpha,Theta")
    ap.add_argument("--hidden", default="24,128")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--cohorts", default="VCI,MCI;VCI", help="semicolon-separated cohort settings")
    a = ap.parse_args()

    jobs = []
    for hid, seed, band, cohorts, fold in itertools.product(
            a.hidden.split(","), a.seeds.split(","), a.bands.split(","), a.cohorts.split(";"), range(1, 6)):
        out = RUNS / f"h{hid}" / f"seed{seed}" / band.lower() / cohorts.replace(",", "+") / f"fold{fold}"
        cmd = [sys.executable, "-W", "ignore", str(TRAIN), "--fold", str(fold), "--band", band, "--cohorts", cohorts,
               "--hidden-dim", hid, "--seed", seed, "--unit-ball", "0", "--out", str(out), "--with-test",
               "--threads", str(a.threads)]
        jobs.append((out, cmd))

    def run(job):
        out, cmd = job
        if (out / "result.json").exists():
            return 0
        out.mkdir(parents=True, exist_ok=True)
        with (out / "stdout.txt").open("w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        last = (out / "stdout.txt").read_text(encoding="utf-8").strip().splitlines()[-1:]
        print(f"exit {rc}  {last[0] if last else ''}", flush=True)
        return rc

    todo = sum(not (o / "result.json").exists() for o, _ in jobs)
    print(f"{len(jobs)} runs in the matrix, {todo} to do, {a.workers} workers x {a.threads} threads", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        codes = list(ex.map(run, jobs))
    print("failed runs:", sum(c != 0 for c in codes))
    return 0 if all(c == 0 for c in codes) else 1


if __name__ == "__main__":
    sys.exit(main())
