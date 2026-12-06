"""Run named improvement experiments (see IMPROVEMENT_LOG.md) over 5 folds x bands, in parallel on CPU. Resumable.

Experiments are defined in EXPERIMENTS below as extra arguments for improve_train_fold.py. Output:
euclidean_gcn/runs/improve/<experiment>/s<seed>/<band>/fold<k>/   (git-ignored)

Usage (from euclidean_gcn/):
  .venv\\Scripts\\python.exe scripts\\improve_run.py --exp E1_dim8,E1_dim16 [--seeds 0] [--bands Alpha,Theta] [--workers 8]
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs" / "improve"
TRAIN = HERE / "improve_train_fold.py"

EXPERIMENTS: dict[str, list[str]] = {
    "E0_base": [],                                              # reproduces the main-results GCN small
    # E1: embedding dimension (hidden 24 as in the baseline)
    "E1_dim8": ["--dim", "8"],
    "E1_dim16": ["--dim", "16"],
    "E1_dim32": ["--dim", "32"],
    # E2: group-template node features
    "E2_tmpl_d3": ["--feat", "template"],
    "E2_both_d3": ["--feat", "both"],
    "E2_tmpl_d16": ["--feat", "template", "--dim", "16"],
    "E2_both_d16": ["--feat", "both", "--dim", "16"],
    # E3: tuning around the best plain setting so far (dim 8, hidden 24)
    "E3_d8_do5": ["--dim", "8", "--dropout", "0.5"],
    "E3_d8_wd1e2": ["--dim", "8", "--weight-decay", "0.01"],
    "E3_d8_lr02": ["--dim", "8", "--lr", "0.02"],
    "E3_d8_bce": ["--dim", "8", "--loss", "bce"],
    "E3_d8_learnrt": ["--dim", "8", "--learn-rt", "1"],
    "E3_d8_h64": ["--dim", "8", "--hidden-dim", "64"],
    # E4: group template as a prior inside the decoder (the GCN learns the residual)
    "E4_prior_d8": ["--dim", "8", "--prior", "1"],
    "E4_prior_d8_lr01": ["--dim", "8", "--prior", "1", "--lr", "0.01"],
    "E4_prior_d8_lr003": ["--dim", "8", "--prior", "1", "--lr", "0.003"],
    "E4_prior_d3_lr01": ["--dim", "3", "--prior", "1", "--lr", "0.01"],
    "E4_prior_both_d8_lr01": ["--dim", "8", "--prior", "1", "--lr", "0.01", "--feat", "both"],
    "E4_prior_d8_lr01_wd": ["--dim", "8", "--prior", "1", "--lr", "0.01", "--weight-decay", "0.01"],
    # Aim 2 encoders (same settings as E4_prior_d8_lr003 and E3_d8_do5; trained again so the weights are saved)
    "A2_P": ["--dim", "8", "--prior", "1", "--lr", "0.003"],
    "A2_T": ["--dim", "8", "--dropout", "0.5"],
    # Round 3: combine the plain-GCN tweaks (E5_d8_* use no template information; E5_both_* use template node features)
    "E5_d8_do5_bce": ["--dim", "8", "--dropout", "0.5", "--loss", "bce"],
    "E5_both_d16_do5": ["--feat", "both", "--dim", "16", "--dropout", "0.5"],
    "E5_both_d16_do5_bce": ["--feat", "both", "--dim", "16", "--dropout", "0.5", "--loss", "bce"],
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exp", required=True, help="comma-separated experiment names, or 'list'")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--bands", default="Alpha,Theta")
    ap.add_argument("--cohorts", default="VCI,MCI")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    if a.exp == "list":
        for k, v in EXPERIMENTS.items():
            print(k, " ".join(v))
        return 0
    names = a.exp.split(",")
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        print("unknown experiments:", unknown, "(use --exp list)")
        return 2

    jobs = []
    for name, seed, band, fold in itertools.product(names, a.seeds.split(","), a.bands.split(","), range(1, 6)):
        out = RUNS / name / f"s{seed}" / band.lower() / f"fold{fold}"
        cmd = [sys.executable, "-W", "ignore", str(TRAIN), "--fold", str(fold), "--band", band, "--cohorts", a.cohorts,
               "--seed", seed, "--with-test", "--threads", str(a.threads), "--tag", name, "--out", str(out),
               *EXPERIMENTS[name]]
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
    print(f"{len(jobs)} runs, {todo} to do, {a.workers} workers x {a.threads} threads", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        codes = list(ex.map(run, jobs))
    print("failed runs:", sum(c != 0 for c in codes))
    return 0 if all(c == 0 for c in codes) else 1


if __name__ == "__main__":
    sys.exit(main())
