"""Retrain the hyperbolic (FHNN) reference models locally, for the paired comparison with the GCN.

The trained FHNN models are not stored in the repository, so they are retrained with the FHNN arm's OWN trainer
(VCI_FHNN/scripts/aim1_train_fold.py, called unchanged), the frozen settings in VCI_FHNN/config/study_config.yaml
(fhnn_tuned = cfg36 for alpha, fhnn_tuned_theta = cfg97 for theta; sweep.baseline = cfg00) and the S2 budget, exactly as
VCI_FHNN/scripts/aim1_stageA_run.py does. Nothing is written inside VCI_FHNN/.

  bands     Alpha, Theta       configs  tuned, cfg00       folds 1-5       seeds 0 (the FHNN report's seed), 1, 2
Output: euclidean_gcn/runs/fhnn/<band>/<cfg>/seed<s>/fold<k>/   (git-ignored; resumable)
Usage (repo root):  euclidean_gcn\\.venv\\Scripts\\python.exe euclidean_gcn\\scripts\\run_fhnn_repro.py [--workers 8] [--threads 3]
"""

from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
VCI_FHNN = HERE.parents[1] / "VCI_FHNN"
RUNS = HERE.parent / "runs" / "fhnn"
sys.path.insert(0, str(VCI_FHNN))
from src.fhnn_data import band_subdir, load_config, tuned_block   # noqa: E402

KEYS = ["lr", "dropout", "weight_decay", "margin", "r", "t", "grad_clip", "lr_reduce_freq",
        "loss", "neg_ratio", "learn_rt", "hidden_dim", "act"]
INT_KEYS = {"lr_reduce_freq", "neg_ratio", "learn_rt", "hidden_dim"}
STR_KEYS = {"loss", "act"}


def norm(k, v):
    if v is None or (isinstance(v, str) and v.lower() == "none"):
        return None
    return str(v) if k in STR_KEYS else int(float(v)) if k in INT_KEYS else float(v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--bands", default="Alpha,Theta")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--configs", default="tuned,cfg00")
    a = ap.parse_args()

    cfg = load_config()
    budget = cfg["sweep"]["s2"]
    jobs = []
    for seed, band, which, fold in itertools.product(a.seeds.split(","), a.bands.split(","), a.configs.split(","), budget["folds"]):
        s = cfg["sweep"]["baseline"] if which == "cfg00" else tuned_block(cfg, band)
        assert s, f"no tuned block for {band}"
        out = RUNS / band.lower() / which / f"seed{seed}" / f"fold{fold}"
        cmd = [sys.executable, "-W", "ignore", str(VCI_FHNN / "scripts" / "aim1_train_fold.py"), "--fold", str(fold),
               "--out", str(out), "--band", band, "--seed", seed, "--with-test", "--no-plot",
               "--epochs", str(budget["epochs"]), "--patience", str(budget["patience"]),
               "--min-epochs", str(budget["min_epochs"]), "--threads", str(a.threads)]
        for k in KEYS:
            v = norm(k, s[k])
            cmd += ["--" + k.replace("_", "-"), "None" if v is None else str(v)]
        jobs.append((out, cmd))

    env = dict(os.environ, PYTHONWARNINGS="ignore", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")

    def run(job):
        out, cmd = job
        if (out / "result.json").exists():
            return 0
        out.mkdir(parents=True, exist_ok=True)
        with (out / "stdout.txt").open("w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, cwd=VCI_FHNN, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
        last = (out / "stdout.txt").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
        print(f"exit {rc}  {out.relative_to(RUNS)}  {last[0] if last else ''}", flush=True)
        return rc

    todo = sum(not (o / "result.json").exists() for o, _ in jobs)
    print(f"{len(jobs)} runs, {todo} to do, {a.workers} workers x {a.threads} threads", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        codes = list(ex.map(run, jobs))
    print("failed runs:", sum(c != 0 for c in codes))
    return 0 if all(c == 0 for c in codes) else 1


if __name__ == "__main__":
    sys.exit(main())
