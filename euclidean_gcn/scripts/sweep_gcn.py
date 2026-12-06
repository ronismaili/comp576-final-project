"""Aim 1 hyperparameter sweep for the Euclidean GCN, run with the SAME protocol as the FHNN and HGCN sweeps.

PRE-SPECIFICATION (written before any sweep run; not changed after seeing results)
  Settings   the 150 settings of VCI_FHNN/results/aim1/sweep/sweep_configs.csv: cfg00 = the baseline, cfg01-cfg149 = 149 random
             draws (seed 0) from the shared space (lr, dropout, weight decay, margin, r, t, grad clip, LR-reduce frequency, loss,
             negatives per edge, learn r/t, hidden width, activation). The file is read, never regenerated; its hash is
             checked against the theta copy (both bands used the same list) and a copy is stored in results/.
             HGCN's config (HGCN/config/A1_03_hyperparameter_sweep.yaml) uses the same n_random and seed.
  Fixed      embedding dimension 3 (as in the main results). Dimension is a separate axis (dim 2 and dim 8 are controls, not swept).
             VCI + MCI training graphs, unit-ball clipping off, seed 0 for the whole sweep.
  S1         every setting on fold 1; budget epochs 200, patience 30, min epochs 50 (study_config.yaml sweep.s1).
             Keep the top 8 by the ranking rule below, plus cfg00.
  S2         the kept settings on folds 1-5; budget epochs 500, patience 50, min epochs 100 (sweep.s2).
             Winner = highest MEAN validation ROC-AUC over the 5 folds (only settings with all 5 folds finished are eligible).
  Ranking    ROC-AUC in fixed bins floor(auc / 0.002); inside a bin higher AP, then smaller hidden width, then lower lr
             (the rule of VCI_FHNN/scripts/run_sweep.py and of the HGCN sweep).
  Selection  validation edges only. Test edges are NOT scored in S1 or S2 (no --with-test). The sweep is run separately for alpha
             and theta; each band gets its own winner (as FHNN did: cfg36 alpha, cfg97 theta).
  Stage A    the frozen winner of each band, seeds 0, 1, 2, folds 1-5, S2 budget, test edges scored once (--with-test).
             The headline is the 3-seed mean test ROC-AUC, as in RESULTS.md. The validation AUC of the winner is biased upward
             (maximum over settings) and is not reported as performance.

Commands (from the repo root; run with euclidean_gcn\\.venv\\Scripts\\python.exe):
  scripts\\sweep_gcn.py status
  scripts\\sweep_gcn.py run --until S1|S2 [--bands Alpha,Theta] [--workers 10] [--threads 2] [--smoke]
  scripts\\sweep_gcn.py report            tables in results/sweep_gcn_*.csv and results/sweep_gcn_summary.md
  scripts\\sweep_gcn.py freeze            writes results/sweep_gcn_winner.json (one winner per band) after S2
  scripts\\sweep_gcn.py stageA [--workers 10]   runs the winners on seeds 0-2 with test scoring
  scripts\\sweep_gcn.py stageA-summary    results/sweep_gcn_stageA_summary.csv, by_model.csv

Runs are resumable: a run is finished when its result.json exists. Outputs: euclidean_gcn/runs/sweep/ (git-ignored),
aggregate tables in euclidean_gcn/results/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gcn_lib as L   # noqa: E402

OUT = HERE.parent
VCI_FHNN = HERE.parents[1] / "VCI_FHNN"
CONFIGS_SRC = VCI_FHNN / "results" / "aim1" / "sweep" / "sweep_configs.csv"
CONFIGS_THETA = VCI_FHNN / "results" / "aim1" / "sweep_theta" / "sweep_configs.csv"
RES = OUT / "results"
TRAIN = HERE / "train_fold.py"
KEYS = ["lr", "dropout", "weight_decay", "margin", "r", "t", "grad_clip", "lr_reduce_freq",
        "loss", "neg_ratio", "learn_rt", "hidden_dim", "act"]
INT_KEYS = {"lr_reduce_freq", "neg_ratio", "learn_rt", "hidden_dim"}
STR_KEYS = {"loss", "act"}
BANDS = ["Alpha", "Theta"]
SEEDS_A = [0, 1, 2]
SMOKE = False


def runs_root() -> Path:
    return OUT / "runs" / ("sweep_smoke" if SMOKE else "sweep")


def none(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return None if isinstance(v, str) and v.lower() in ("none", "nan", "") else v


def norm(k, v):
    v = none(v)
    if v is None:
        return None
    return str(v) if k in STR_KEYS else int(float(v)) if k in INT_KEYS else float(v)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- settings
def load_configs(smoke: bool = False) -> pd.DataFrame:
    if sha(CONFIGS_SRC) != sha(CONFIGS_THETA):
        raise SystemExit("the alpha and theta sweep_configs.csv of the FHNN sweep differ; decide which list to use")
    RES.mkdir(exist_ok=True)
    dst = RES / "sweep_gcn_configs.csv"
    if not dst.exists():
        shutil.copyfile(CONFIGS_SRC, dst)
    elif sha(dst) != sha(CONFIGS_SRC):
        raise SystemExit(f"{dst} differs from the FHNN sweep list; the list must not change")
    d = pd.read_csv(dst, keep_default_na=False).astype(object)
    for k in KEYS:
        d[k] = d[k].map(lambda v, k=k: norm(k, v))
    if smoke:
        d = d.head(3)
    return d


def sweep_cfg() -> dict:
    sw = L.load_config()["sweep"]
    return {"s1": sw["s1"], "s2": sw["s2"], "tol": sw["tie_tolerance"]}


# ----------------------------------------------------------------------------- runs
def run_dir(band: str, stage: str, cfg: str, fold: int, seed: int = 0) -> Path:
    if stage == "A":
        return runs_root() / "stageA" / band.lower() / f"s{seed}" / f"fold{fold}"
    return runs_root() / band.lower() / f"{cfg}_{stage}_fold{fold}"


def read_result(d: Path) -> dict | None:
    p = d / "result.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def status(d: Path) -> str:
    r = read_result(d)
    if r is not None:
        return "done" if r.get("status") == "ok" else "nan"
    return "failed" if (d / "failed.json").exists() else "pending"


def command(band: str, settings: dict, d: Path, fold: int, budget: dict, threads: int, seed: int, with_test: bool) -> list[str]:
    cmd = [sys.executable, "-W", "ignore", str(TRAIN), "--fold", str(fold), "--band", band, "--cohorts", "VCI,MCI",
           "--seed", str(seed), "--out", str(d), "--epochs", str(budget["epochs"]), "--patience", str(budget["patience"]),
           "--min-epochs", str(budget["min_epochs"]), "--threads", str(threads)]
    if with_test:
        cmd.append("--with-test")
    for k in KEYS:
        v = norm(k, settings[k])
        cmd += ["--" + k.replace("_", "-"), "None" if v is None else str(v)]
    return cmd


def launch(job):
    d, cmd = job
    d.mkdir(parents=True, exist_ok=True)
    (d / "failed.json").unlink(missing_ok=True)
    with (d / "stdout.txt").open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    if not (d / "result.json").exists():
        (d / "failed.json").write_text(json.dumps({"returncode": rc}), encoding="utf-8")
    return d, rc


def run_jobs(jobs: list, workers: int) -> None:
    """At most `workers` at a time. Stop starting new jobs after 3 failures in a row. A 'nan' status (diverged) is a result, not a failure."""
    jobs = [(d, c) for d, c in jobs if status(d) in ("pending", "failed")]
    if not jobs:
        print("nothing to run", flush=True)
        return
    print(f"{len(jobs)} runs, {workers} workers", flush=True)
    queue, running, fails, t0, n = list(jobs), set(), 0, time.time(), 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        while queue or running:
            while queue and len(running) < workers and fails < 3:
                running.add(ex.submit(launch, queue.pop(0)))
            if not running:
                break
            done, running = wait(running, return_when=FIRST_COMPLETED)
            for fut in done:
                d, rc = fut.result()
                st = status(d)
                n += 1
                fails = 0 if st in ("done", "nan") else fails + 1
                print(f"[{n}/{len(jobs)} {(time.time() - t0) / 60:.1f} min] {st:7s} {d.relative_to(runs_root())} (exit {rc})", flush=True)
    if fails >= 3:
        raise SystemExit("3 runs failed in a row; read the stdout.txt of the failed runs")


# ----------------------------------------------------------------------------- tables
def rank(df: pd.DataFrame, roc: str, ap: str, tol: float) -> pd.DataFrame:
    d = df.copy()
    d["_bin"] = np.floor(pd.to_numeric(d[roc], errors="coerce").fillna(-1) / tol)
    d["_ap"] = pd.to_numeric(d[ap], errors="coerce").fillna(-1)
    d = d.sort_values(["_bin", "_ap", "hidden_dim", "lr"], ascending=[False, False, True, True]).drop(columns=["_bin", "_ap"])
    d = d.reset_index(drop=True)
    d.insert(0, "rank", np.arange(1, len(d) + 1))
    return d


def row(cfgs_idx: dict, band: str, stage: str, cfg: str, fold: int) -> dict:
    d = run_dir(band, stage, cfg, fold)
    r = read_result(d) or {}
    v = r.get("val", {})
    return {"cfg": cfg, "stage": stage, "fold": fold, **cfgs_idx[cfg], "status": status(d),
            "val_roc_auc": v.get("roc_auc"), "val_ap": v.get("ap"), "best_epoch": r.get("best_epoch"),
            "epochs_run": r.get("epochs_run"), "minutes": r.get("minutes"), "n_parameters": r.get("n_parameters")}


def s1_table(cfgs: pd.DataFrame, band: str, sw: dict) -> pd.DataFrame:
    idx = cfgs.set_index("cfg").to_dict("index")
    t = pd.DataFrame([row(idx, band, "S1", c, sw["s1"]["fold"]) for c in cfgs.cfg])
    t.loc[t.status != "done", ["val_roc_auc", "val_ap"]] = np.nan
    return rank(t, "val_roc_auc", "val_ap", sw["tol"])


def kept(t1: pd.DataFrame, sw: dict) -> list[str]:
    top = t1[t1.status == "done"].cfg.head(1 if SMOKE else sw["s1"]["keep_top"]).tolist()
    return top + ([] if "cfg00" in top else ["cfg00"])


def s2_folds(sw: dict) -> list[int]:
    return [1, 2] if SMOKE else sw["s2"]["folds"]


def s2_table(cfgs: pd.DataFrame, band: str, sw: dict, keep: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = cfgs.set_index("cfg").to_dict("index")
    per = pd.DataFrame([row(idx, band, "S2", c, k) for c in keep for k in s2_folds(sw)])
    per.loc[per.status != "done", ["val_roc_auc", "val_ap"]] = np.nan
    g = per.assign(ok=per.status.eq("done")).groupby("cfg", sort=False)
    t2 = pd.DataFrame({"n_done": g["ok"].sum().astype(int), "mean_val_roc_auc": g["val_roc_auc"].mean(),
                       "sd_val_roc_auc": g["val_roc_auc"].std(), "mean_val_ap": g["val_ap"].mean(),
                       "n_parameters": g["n_parameters"].first(), "mean_best_epoch": g["best_epoch"].mean()}).reset_index()
    t2.loc[t2.n_done < len(s2_folds(sw)), ["mean_val_roc_auc", "mean_val_ap"]] = np.nan     # only complete settings are eligible
    t2 = rank(t2.merge(cfgs, on="cfg"), "mean_val_roc_auc", "mean_val_ap", sw["tol"])
    return t2, per


def md(df: pd.DataFrame) -> str:
    def f(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.4f}"
        return "" if v is None else str(v)
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


# ----------------------------------------------------------------------------- commands
def cmd_status(cfgs, bands, sw) -> None:
    for band in bands:
        n1 = [status(run_dir(band, "S1", c, sw["s1"]["fold"])) for c in cfgs.cfg]
        print(f"{band} S1: " + ", ".join(f"{s} {n1.count(s)}" for s in sorted(set(n1))))
        if "pending" in n1 or "failed" in n1:
            continue
        keep = kept(s1_table(cfgs, band, sw), sw)
        n2 = [status(run_dir(band, "S2", c, k)) for c in keep for k in s2_folds(sw)]
        print(f"{band} S2 ({len(keep)} settings x {len(s2_folds(sw))} folds): " + ", ".join(f"{s} {n2.count(s)}" for s in sorted(set(n2))))


def cmd_run(cfgs, bands, sw, until, workers, threads) -> None:
    idx = cfgs.set_index("cfg").to_dict("index")
    jobs = [(run_dir(b, "S1", c, sw["s1"]["fold"]),
             command(b, idx[c], run_dir(b, "S1", c, sw["s1"]["fold"]), sw["s1"]["fold"],
                     dict(sw["s1"], epochs=2, patience=1, min_epochs=1) if SMOKE else sw["s1"], threads, 0, False))
            for b in bands for c in cfgs.cfg]
    run_jobs(jobs, workers)
    if until == "S1":
        return
    jobs = []
    for b in bands:
        t1 = s1_table(cfgs, b, sw)
        if (t1.status.isin(["pending", "failed"])).any():
            raise SystemExit(f"S1 of {b} is not finished; run --until S1 first")
        keep = kept(t1, sw)
        print(f"{b}: S2 settings {keep}", flush=True)
        for c in keep:
            for k in s2_folds(sw):
                d = run_dir(b, "S2", c, k)
                jobs.append((d, command(b, idx[c], d, k, dict(sw["s2"], epochs=2, patience=1, min_epochs=1) if SMOKE else sw["s2"],
                                        threads, 0, False)))
    run_jobs(jobs, workers)


def cmd_report(cfgs, bands, sw) -> dict:
    lines, winners = ["# Euclidean GCN Aim 1 sweep (same protocol as the FHNN and HGCN sweeps)", "",
                      "Objective: validation ROC-AUC. Test edges are never scored in this sweep. Aggregate numbers only.", ""], {}
    for band in bands:
        t1 = s1_table(cfgs, band, sw)
        t1.to_csv(RES / f"sweep_gcn_{band.lower()}_s1.csv", index=False)
        lines += [f"## {band} S1 (fold 1): {int((t1.status == 'done').sum())}/{len(t1)} finished", "", md(t1.head(32)), ""]
        if t1.status.isin(["pending", "failed"]).any():
            continue
        keep = kept(t1, sw)
        t2, per = s2_table(cfgs, band, sw, keep)
        t2.to_csv(RES / f"sweep_gcn_{band.lower()}_s2.csv", index=False)
        per.to_csv(RES / f"sweep_gcn_{band.lower()}_s2_per_fold.csv", index=False)
        lines += [f"## {band} S2 (folds {s2_folds(sw)}): mean validation ROC-AUC", "", md(t2), ""]
        ok = t2[t2.mean_val_roc_auc.notna()]
        if len(ok) and not (per.status == "pending").any():
            w = ok.iloc[0]
            b0 = t2[t2.cfg == "cfg00"].iloc[0]
            winners[band] = {"cfg": w.cfg, "mean_val_roc_auc": float(w.mean_val_roc_auc), "n_parameters": int(w.n_parameters),
                             "cfg00_mean_val_roc_auc": float(b0.mean_val_roc_auc),
                             "settings": {k: norm(k, w[k]) for k in KEYS}}
            lines += [f"**{band} winner: {w.cfg}** (mean validation AUC {w.mean_val_roc_auc:.4f}; cfg00 {b0.mean_val_roc_auc:.4f}; "
                      f"{int(w.n_parameters)} parameters). Validation AUC of the winner is biased upward; report test AUC.", ""]
    (RES / "sweep_gcn_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return winners


def cmd_freeze(cfgs, bands, sw) -> None:
    winners = cmd_report(cfgs, bands, sw)
    if set(winners) != set(bands):
        raise SystemExit(f"S2 is not complete for {sorted(set(bands) - set(winners))}")
    (RES / "sweep_gcn_winner.json").write_text(json.dumps(winners, indent=2), encoding="utf-8")
    print("wrote", RES / "sweep_gcn_winner.json")


def cmd_stage_a(bands, sw, workers, threads) -> None:
    wf = RES / "sweep_gcn_winner.json"
    if not wf.exists():
        raise SystemExit("run `freeze` first")
    win = json.loads(wf.read_text(encoding="utf-8"))
    jobs = []
    for b in bands:
        s = win[b]["settings"]
        for seed in SEEDS_A:
            for k in range(1, 6):
                d = run_dir(b, "A", win[b]["cfg"], k, seed)
                jobs.append((d, command(b, s, d, k, sw["s2"], threads, seed, True)))
    run_jobs(jobs, workers)


def cmd_stage_a_summary(bands) -> None:
    rows = []
    for b in bands:
        for seed in SEEDS_A:
            res = [read_result(run_dir(b, "A", "", k, seed)) for k in range(1, 6)]
            if any(r is None or r["status"] != "ok" for r in res):
                print(f"skip {b} seed {seed}: not finished")
                continue
            nt = np.array([r["n_graphs"]["test"] for r in res], float)
            nv = np.array([r["n_graphs"]["val"] for r in res], float)
            wt = lambda key, sub, n: float(np.average([r[sub][key] for r in res], weights=n))   # noqa: E731
            rows.append({"band": b, "seed": seed, "n_parameters": res[0]["n_parameters"], "folds": 5,
                         "val_auc": wt("roc_auc", "val", nv), "test_auc": wt("roc_auc", "test", nt),
                         "test_ap": wt("ap", "test", nt), "train_auc": float(np.mean([r["train"]["roc_auc"] for r in res])),
                         "mean_best_epoch": float(np.mean([r["best_epoch"] for r in res])), "n_test_graphs": int(nt.sum())})
    ps = pd.DataFrame(rows)
    if ps.empty:
        raise SystemExit("no finished Stage A seeds")
    by = ps.groupby("band").agg(n_parameters=("n_parameters", "first"), seeds=("seed", "count"), val_auc=("val_auc", "mean"),
                                test_auc=("test_auc", "mean"), test_auc_min=("test_auc", "min"), test_auc_max=("test_auc", "max"),
                                test_auc_sd=("test_auc", lambda x: x.std(ddof=1) if len(x) > 1 else np.nan),
                                test_ap=("test_ap", "mean"), train_auc=("train_auc", "mean")).reset_index()
    ps.to_csv(RES / "sweep_gcn_stageA_summary.csv", index=False)
    by.to_csv(RES / "sweep_gcn_stageA_by_model.csv", index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.4f}".format):
        print(ps.to_string(index=False))
        print(by.to_string(index=False))


def main() -> int:
    global SMOKE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["status", "run", "report", "freeze", "stageA", "stageA-summary"])
    ap.add_argument("--until", choices=["S1", "S2"], default="S2")
    ap.add_argument("--bands", default="Alpha,Theta")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="3 settings, 2 epochs, 2 folds, separate folder (wiring test only)")
    a = ap.parse_args()
    SMOKE = a.smoke
    bands = [b.strip().capitalize() for b in a.bands.split(",")]
    cfgs, sw = load_configs(SMOKE), sweep_cfg()
    if a.command == "status":
        cmd_status(cfgs, bands, sw)
    elif a.command == "run":
        cmd_run(cfgs, bands, sw, a.until, a.workers, a.threads)
    elif a.command == "report":
        cmd_report(cfgs, bands, sw)
    elif a.command == "freeze":
        cmd_freeze(cfgs, bands, sw)
    elif a.command == "stageA":
        cmd_stage_a(bands, sw, a.workers, a.threads)
    else:
        cmd_stage_a_summary(bands)
    return 0


if __name__ == "__main__":
    sys.exit(main())
