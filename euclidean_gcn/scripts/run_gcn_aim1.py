"""Run the Euclidean GCN Aim 1 grid: bands x training cohorts x unit-ball setting x 5 folds, in parallel on CPU.

  bands      Alpha, Theta
  cohorts    VCI,MCI (MCI-augmented training)   and   VCI (ablation: no MCI graphs)
  unit_ball  0 = unconstrained Euclidean embeddings (MAIN results)
             1 = upstream decoder rescales embeddings into the unit ball (SUPPLEMENTARY: it breaks training)
All runs use the FHNN baseline setting (cfg00 equivalent), dim 3, seed 0, the S2 budget, and score the test edges
once at the best epoch (--with-test; test scores never influence a choice).

Output: euclidean_gcn/runs/gcn/<band>/<cohorts>/<ball|noball>/fold<k>/   (git-ignored; resumable: finished runs are skipped)
Usage (repo root):  euclidean_gcn\\.venv\\Scripts\\python.exe euclidean_gcn\\scripts\\run_gcn_aim1.py [--workers 8] [--threads 3]
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs" / "gcn"
TRAIN = HERE / "train_fold.py"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--bands", default="Alpha,Theta")
    ap.add_argument("--only", default="", help="substring filter on the run directory, e.g. noball")
    a = ap.parse_args()

    jobs = []
    for band, cohorts, ball, fold in itertools.product(a.bands.split(","), ("VCI,MCI", "VCI"), (0, 1), range(1, 6)):
        out = RUNS / band.lower() / cohorts.replace(",", "+") / ("ball" if ball else "noball") / f"fold{fold}"
        if a.only and a.only not in str(out):
            continue
        cmd = [sys.executable, "-W", "ignore", str(TRAIN), "--fold", str(fold), "--band", band, "--cohorts", cohorts,
               "--unit-ball", str(ball), "--out", str(out), "--with-test", "--threads", str(a.threads)]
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
    print(f"{len(jobs)} runs in the grid, {todo} to do, {a.workers} workers x {a.threads} threads", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        codes = list(ex.map(run, jobs))
    print("failed runs:", sum(c != 0 for c in codes))
    return 0 if all(c == 0 for c in codes) else 1


if __name__ == "__main__":
    sys.exit(main())
