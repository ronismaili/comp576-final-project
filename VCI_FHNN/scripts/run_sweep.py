"""Aim 1 hyperparameter sweep for FHNN: S1 screen -> S2 full -> S3 freeze. Deterministic and resumable.

Implements "Aim 1 hyperparameter sweep" -> "Loop definition" in
deep_learning_wiki/wiki/final-project/final-project-implementation-plan.md:
  S1  the baseline cfg00 + sweep.n_random random settings (149, seed 0, config `sweep:`), fold 1, screening budget.
      Keep the top 8 by the ranking rule below (sweep.s1.keep_top), plus cfg00.
  S2  those settings x folds 1-5, full budget. Winner = highest MEAN validation ROC-AUC over the folds.
      Eligible: only settings with all 5 folds done (one failed fold already makes a setting ineligible).
      A setting with 2 or more failed folds is also flagged `dropped` in the table. The sweep continues.
  S3  `freeze` writes the winner into config/study_config.yaml as an `fhnn_tuned:` block
      (aim1_train_fold.py reads fhnn, then overrides it with fhnn_tuned). Freeze is a separate command,
      so a person can check the S2 table first.
Ranking rule (S1 and S2): the ROC-AUC is put in fixed bins of width sweep.tie_tolerance (floor(auc / 0.002));
a higher bin ranks first; inside a bin: higher AP, then smaller hidden width, then lower lr. This is NOT a
'within 0.002 of the leader' rule: two values 0.0001 apart can fall in different bins. Kept as run (2026-11-25).
Stop: S2 complete; 3 failed runs in a row; or --max-hours of wall-clock time. Test edges are never scored.

Every run is one call of scripts/aim1_train_fold.py in its own folder. A run is finished when its
result.json exists, so `run` can stop at any time and continue later; it skips finished runs.

Commands (from anywhere):
    conda run -n vci-fhnn python scripts/run_sweep.py status
    conda run -n vci-fhnn python scripts/run_sweep.py run [--workers 4] [--until S1|S2] [--retry-failed] [--max-hours 8]
    conda run -n vci-fhnn python scripts/run_sweep.py freeze          # after S2; writes fhnn_tuned
State and outputs:
    results/aim1/sweep/sweep_configs.csv   the 150 settings (written once, before the first run; never changed)
    results/aim1/sweep/sweep_log.csv       one row per (config, stage, fold): flags, val AUC/AP, best epoch,
                                           minutes, constraint error, status (done / failed / nan / pending)
    results/aim1/sweep/sweep_summary.md    S1 ranking, S2 mean +- SD, per-fold winners, winner vs cfg00
    logs/fhnn/sweep/<cfg>_<stage>_fold<k>/ per-run result.json, curves.csv, curves.png, best_model.pth, stdout.txt
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fhnn_data import CONFIG, ROOT, band_subdir, load_config   # noqa: E402

RES = ROOT / "results" / "aim1" / "sweep"
RUNS = ROOT / "logs" / "fhnn" / "sweep"
TRAIN = ROOT / "scripts" / "aim1_train_fold.py"
KEYS = ["lr", "dropout", "weight_decay", "margin", "r", "t", "grad_clip", "lr_reduce_freq",
        "loss", "neg_ratio", "learn_rt", "hidden_dim", "act"]
INT_KEYS = {"lr_reduce_freq", "neg_ratio", "learn_rt", "hidden_dim"}
STR_KEYS = {"loss", "act"}
SMOKE_FLAGS: list[str] = []                                   # set by --smoke
BAND_FLAGS: list[str] = []                                    # set by --band (alternative band)
BAND_SUB = ""                                                 # '' (primary band) or the band tag
REF_AUC = ROOT / "results" / "aim1" / "reference_auc.csv"
warnings.simplefilter("ignore", FutureWarning)              # pandas concat of all-NaN columns (harmless)


def none(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return None if isinstance(v, str) and v.lower() in ("none", "nan", "") else v


def norm(k, v):
    """One canonical Python value per setting, so CSV round trips compare equal."""
    v = none(v)
    if v is None:
        return None
    return str(v) if k in STR_KEYS else int(float(v)) if k in INT_KEYS else float(v)


def flag(k: str) -> str:
    return "--" + k.replace("_", "-")


# ----------------------------------------------------------------------------- settings
def make_configs(sw: dict) -> pd.DataFrame:
    """cfg00 = baseline; cfg01..cfgNN = distinct random draws (never equal to the baseline)."""
    rng = np.random.default_rng(sw["seed"])
    space = {k: [norm(k, v) for v in sw["space"][k]] for k in KEYS}
    base = {k: norm(k, sw["baseline"][k]) for k in KEYS}
    rows, seen = [dict(cfg="cfg00", **base)], {tuple(base[k] for k in KEYS)}
    while len(rows) < sw["n_random"] + 1:
        d = {k: space[k][rng.integers(len(space[k]))] for k in KEYS}
        key = tuple(d[k] for k in KEYS)
        if key not in seen:
            seen.add(key)
            rows.append(dict(cfg=f"cfg{len(rows):02d}", **d))
    return pd.DataFrame(rows).astype(object)


def load_configs(sw: dict) -> pd.DataFrame:
    """Write the list once; afterwards always read it (warn if the config would now draw a different list)."""
    path = RES / "sweep_configs.csv"
    new = make_configs(sw)
    if not path.exists():
        RES.mkdir(parents=True, exist_ok=True)
        new.to_csv(path, index=False)
        return new
    old = pd.read_csv(path, keep_default_na=False).astype(object)
    for k in KEYS:
        old[k] = old[k].map(lambda v, k=k: norm(k, v))
    if list(old.columns) != list(new.columns) or not old[KEYS].astype(str).equals(new[KEYS].astype(str)):
        print("WARNING: config `sweep:` now draws a different list; using the saved sweep_configs.csv unchanged")
    return old


# ----------------------------------------------------------------------------- runs
def run_dir(stage: str, cfg: str, fold: int) -> Path:
    return RUNS / f"{cfg}_{stage}_fold{fold}"


def read_result(stage: str, cfg: str, fold: int) -> dict | None:
    p = run_dir(stage, cfg, fold) / "result.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def run_status(stage: str, cfg: str, fold: int) -> str:
    r = read_result(stage, cfg, fold)
    if r is not None:
        return "done" if r.get("status") == "ok" else ("nan" if r.get("status") == "nan" else "failed")
    return "failed" if (run_dir(stage, cfg, fold) / "failed.json").exists() else "pending"


def command(cfg: str, settings: dict, stage: str, fold: int, budget: dict, threads: int) -> list[str]:
    cmd = [sys.executable, str(TRAIN), "--fold", str(fold), "--out", str(run_dir(stage, cfg, fold)),
           "--epochs", str(budget["epochs"]), "--patience", str(budget["patience"]),
           "--min-epochs", str(budget["min_epochs"]), "--threads", str(threads)] + SMOKE_FLAGS + BAND_FLAGS
    for k in KEYS:
        v = norm(k, settings[k])
        cmd += [flag(k), "None" if v is None else str(v)]
    return cmd


def child_env() -> dict:
    """Environment for training subprocesses: the conda env's DLL folders first on PATH, as `conda activate` does.

    Without this, a sweep started with python.exe directly (not via `conda run`) makes torch fail to load
    in the children on Windows (exit 0xC06D007E, delay-load DLL not found).
    """
    prefix = Path(sys.executable).resolve().parent
    extra = [prefix, prefix / "Library" / "mingw-w64" / "bin", prefix / "Library" / "usr" / "bin",
             prefix / "Library" / "bin", prefix / "Scripts", prefix / "bin"]
    env = dict(os.environ, PYTHONWARNINGS="ignore", CONDA_PREFIX=str(prefix))
    env["PATH"] = os.pathsep.join([str(p) for p in extra if p.exists()] + [env.get("PATH", "")])
    return env


def launch(job) -> tuple[tuple[str, str, int], int]:
    stage, cfg, fold, cmd = job
    d = run_dir(stage, cfg, fold)
    d.mkdir(parents=True, exist_ok=True)
    with (d / "stdout.txt").open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=child_env()).returncode
    if not (d / "result.json").exists():
        (d / "failed.json").write_text(json.dumps({"returncode": rc}), encoding="utf-8")
    return (stage, cfg, fold), rc


class Stop(Exception):
    pass


class AlreadyRunning(Exception):
    pass


def run_jobs(jobs: list, workers: int, deadline: float) -> None:
    """Run jobs, at most `workers` at a time. Stop starting new jobs after 3 failures in a row or the deadline."""
    if not jobs:
        return
    print(f"Running {len(jobs)} runs with {workers} workers", flush=True)
    queue, running, fails = list(jobs), set(), 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        while queue or running:
            while queue and len(running) < workers and time.time() < deadline and fails < 3:
                running.add(ex.submit(launch, queue.pop(0)))
            if not running:
                break
            done, running = wait(running, return_when=FIRST_COMPLETED)
            for fut in done:
                (stage, cfg, fold), rc = fut.result()
                st = run_status(stage, cfg, fold)
                fails = 0 if st == "done" else fails + 1
                print(f"  {st:7s} {cfg} {stage} fold{fold} (exit {rc})", flush=True)
    if fails >= 3:
        raise Stop("3 runs failed in a row. Read logs/fhnn/sweep/*/stdout.txt")
    if queue:
        raise Stop(f"wall-clock limit reached; {len(queue)} runs not started (run again to continue)")


def pending(stage: str, cfgs: list[str], folds: list[int], retry_failed: bool) -> list[tuple[str, int]]:
    out = []
    for c in cfgs:
        for k in folds:
            st = run_status(stage, c, k)
            if st == "pending":
                out.append((c, k))
            elif st in ("failed", "nan") and retry_failed:
                for f in ("failed.json", "result.json"):
                    (run_dir(stage, c, k) / f).unlink(missing_ok=True)
                out.append((c, k))
    return out


# ----------------------------------------------------------------------------- tables
def log_row(cfgs_idx: dict, stage: str, cfg: str, fold: int) -> dict:
    r = read_result(stage, cfg, fold) or {}
    v = r.get("val", {})
    return {"cfg": cfg, "stage": stage, "fold": fold, **cfgs_idx[cfg], "status": run_status(stage, cfg, fold),
            "val_roc_auc": v.get("roc_auc"), "val_ap": v.get("ap"), "best_epoch": r.get("best_epoch"),
            "epochs_run": r.get("epochs_run"), "minutes": r.get("minutes"), "n_parameters": r.get("n_parameters"),
            "constraint_error": r.get("lorentz_constraint_max_error")}


def rank(df: pd.DataFrame, roc: str, ap: str, tol: float) -> pd.DataFrame:
    """Sort by ROC in fixed bins floor(roc / tol); inside a bin: higher AP, smaller hidden width, lower lr. Missing last."""
    d = df.copy()
    d["_bin"] = np.floor(pd.to_numeric(d[roc], errors="coerce").fillna(-1) / tol)
    d["_ap"] = pd.to_numeric(d[ap], errors="coerce").fillna(-1)
    d = d.sort_values(["_bin", "_ap", "hidden_dim", "lr"], ascending=[False, False, True, True])
    d = d.drop(columns=["_bin", "_ap"]).reset_index(drop=True)
    d.insert(0, "rank", np.arange(1, len(d) + 1))
    return d


def tables(cfgs: pd.DataFrame, sw: dict):
    idx = cfgs.set_index("cfg").to_dict("index")
    f1 = sw["s1"]["fold"]
    t1 = pd.DataFrame([log_row(idx, "S1", c, f1) for c in cfgs.cfg])
    t1.loc[t1.status != "done", ["val_roc_auc", "val_ap"]] = np.nan
    t1 = rank(t1, "val_roc_auc", "val_ap", sw["tie_tolerance"])
    log = [t1.drop(columns="rank")]
    t2 = per = keep = None
    if (t1.status != "pending").all():
        ok = t1[t1.status == "done"]
        keep = ok.cfg.head(sw["s1"]["keep_top"]).tolist()
        keep += ["cfg00"] if "cfg00" not in keep else []
        per = pd.DataFrame([log_row(idx, "S2", c, k) for c in keep for k in sw["s2"]["folds"]])
        per.loc[per.status != "done", ["val_roc_auc", "val_ap"]] = np.nan
        per["fold_rank"] = per.groupby("fold")["val_roc_auc"].rank(ascending=False, method="min")
        log.append(per.drop(columns="fold_rank"))
        g = per.assign(ok=per.status.eq("done"), bad=per.status.isin(["failed", "nan"])).groupby("cfg", sort=False)
        t2 = pd.DataFrame({"n_done": g["ok"].sum().astype(int), "n_failed": g["bad"].sum().astype(int),
                           "mean_val_roc_auc": g["val_roc_auc"].mean(), "sd_val_roc_auc": g["val_roc_auc"].std(),
                           "mean_val_ap": g["val_ap"].mean(), "mean_fold_rank": g["fold_rank"].mean()}).reset_index()
        t2["dropped"] = t2.n_failed >= 2                                   # drop rule
        incomplete = t2.n_done < len(sw["s2"]["folds"])
        t2.loc[incomplete, ["mean_val_roc_auc", "mean_val_ap"]] = np.nan  # only complete settings are eligible
        t2 = rank(t2.merge(cfgs, on="cfg"), "mean_val_roc_auc", "mean_val_ap", sw["tie_tolerance"])
    pd.concat(log, ignore_index=True).to_csv(RES / "sweep_log.csv", index=False)
    return t1, keep, t2, per


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    def fmt(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.4f}"
        return "" if v is None else str(v)
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def run_extras(stage: str, cfg: str, fold: int) -> dict:
    """Train AUC at the best epoch (from curves.csv) and the SD of the validation AUC over graphs (result.json)."""
    r = read_result(stage, cfg, fold) or {}
    out = {"train_auc": np.nan, "val_sd_graphs": r.get("val_roc_sd_over_graphs", np.nan)}
    p = run_dir(stage, cfg, fold) / "curves.csv"
    if p.exists() and r.get("best_epoch") is not None:
        c = pd.read_csv(p)
        m = c[(c.split == "train") & (c.epoch == r["best_epoch"])]
        if len(m):
            out["train_auc"] = float(m.roc_auc.iloc[0])
    return out


def _tcrit(n: int) -> float:
    try:
        from scipy import stats
        return float(stats.t.ppf(0.975, n - 1)) if n > 1 else np.nan
    except Exception:                                          # scipy missing: normal approximation
        return 1.96


def extra_report(cfgs, t1, keep, t2, per, sw) -> list[str]:
    """Extra statistics for the person who picks the winner. Also writes four CSV files next to the summary."""
    L: list[str] = []
    tol = sw["tie_tolerance"]
    ok1 = t1[t1.status == "done"].copy()
    ok1["val_roc_auc"] = pd.to_numeric(ok1.val_roc_auc)
    # ---- S1 overview
    if len(ok1):
        a = ok1.val_roc_auc
        ex = pd.DataFrame([run_extras("S1", c, sw["s1"]["fold"]) for c in ok1.cfg], index=ok1.index)
        ok1 = ok1.join(ex)
        ok1["gap"] = ok1.train_auc - ok1.val_roc_auc
        b = t1[t1.cfg == "cfg00"]
        within = int((a >= a.max() - tol).sum())
        L += ["## S1 statistics (fold 1 only, one run for each setting)", "",
              f"- Settings done: {len(ok1)} of {len(t1)}. Failed or NaN: {int(t1.status.isin(['failed', 'nan']).sum())}.",
              f"- Validation ROC-AUC over settings: mean {a.mean():.4f}, SD {a.std():.4f}, min {a.min():.4f}, "
              f"quartiles {a.quantile(.25):.4f} / {a.median():.4f} / {a.quantile(.75):.4f}, max {a.max():.4f}.",
              f"- Settings within {tol} of the best: {within}. If this number is large, S1 cannot separate them. "
              "S2 decides."]
        if len(b) and b.status.iloc[0] == "done":
            L.append(f"- cfg00 (baseline): rank {int(b['rank'].iloc[0])} of {len(ok1)}, AUC {float(b.val_roc_auc.iloc[0]):.4f}.")
        L.append(f"- Mean train−validation AUC gap at the best epoch: {ok1.gap.mean():.4f}. "
                 "A large gap means overfitting. A gap near 0 with a low AUC means underfitting.")
        L.append("")
        ok1.to_csv(RES / "s1_ranking.csv", index=False)
        # ---- S1 effect of each flag (marginal means; random search, so each value has about the same n)
        rows = []
        for k in KEYS:
            for v, g in ok1.groupby(ok1[k].astype(str)):
                rows.append({"flag": k, "value": v, "n": len(g), "mean_auc": g.val_roc_auc.mean(),
                             "median_auc": g.val_roc_auc.median(), "best_auc": g.val_roc_auc.max(),
                             "mean_gap": g.gap.mean()})
        eff = pd.DataFrame(rows)
        eff.to_csv(RES / "s1_flag_effects.csv", index=False)
        spread = eff.groupby("flag").mean_auc.agg(lambda s: s.max() - s.min()).sort_values(ascending=False)
        L += ["### S1: effect of each flag", "",
              "Mean S1 validation ROC-AUC for each value of a flag, over all settings with that value. "
              "The flags are sorted by the spread (largest mean − smallest mean). A flag with a small spread "
              "does not matter. The other flags vary at the same time, so this is a rough guide only.", ""]
        L += [md_table(eff.set_index("flag").loc[spread.index].reset_index()), ""]
    # ---- S2 statistics
    if t2 is not None and per is not None:
        p = per.copy()
        ex = pd.DataFrame([run_extras("S2", r.cfg, int(r.fold)) for r in p.itertuples()], index=p.index)
        p = p.join(ex)
        p["val_roc_auc"] = pd.to_numeric(p.val_roc_auc)
        p["gap"] = p.train_auc - p.val_roc_auc
        p["constraint_error"] = pd.to_numeric(p.constraint_error)
        p.to_csv(RES / "s2_per_fold.csv", index=False)
        folds = list(sw["s2"]["folds"])
        wide = p.pivot_table(index="cfg", columns="fold", values="val_roc_auc", aggfunc="first")
        wide.columns = [f"fold{k}" for k in wide.columns]
        done = p[p.status == "done"]
        g = done.groupby("cfg")
        n = g.val_roc_auc.count()
        sd = g.val_roc_auc.std()
        se = sd / np.sqrt(n)
        st = pd.DataFrame({
            "mean_auc": g.val_roc_auc.mean(), "sd": sd, "se": se, "min_fold": g.val_roc_auc.min(),
            "ci95_low": g.val_roc_auc.mean() - se * n.map(_tcrit), "ci95_high": g.val_roc_auc.mean() + se * n.map(_tcrit),
            "mean_ap": g.val_ap.mean(), "sd_over_graphs": g.val_sd_graphs.mean(), "train_auc": g.train_auc.mean(),
            "gap": g.gap.mean(), "best_epoch": g.best_epoch.mean(), "minutes": g.minutes.mean(),
            "n_params": g.n_parameters.first(), "max_constraint_err": g.constraint_error.max()})
        st["mean_fold_rank"] = t2.set_index("cfg").mean_fold_rank
        win = done.loc[done.groupby("fold").val_roc_auc.idxmax()].cfg.value_counts()
        st["folds_won"] = win.reindex(st.index).fillna(0).astype(int)
        st = st.join(wide)
        # paired differences against cfg00 and against the top setting
        order = t2[t2.mean_val_roc_auc.notna() & ~t2.dropped].cfg.tolist()
        top = order[0] if order else None

        def paired(a: str, b: str) -> dict:
            x = done[done.cfg == a].set_index("fold").val_roc_auc
            y = done[done.cfg == b].set_index("fold").val_roc_auc
            d = (x - y).dropna()
            if len(d) < 2:
                return {"mean_diff": np.nan, "se_diff": np.nan, "folds_better": ""}
            return {"mean_diff": d.mean(), "se_diff": d.std() / np.sqrt(len(d)), "folds_better": f"{int((d > 0).sum())}/{len(d)}"}
        if "cfg00" in st.index:
            for c in st.index:
                pr = paired(c, "cfg00")
                st.loc[c, ["vs_cfg00_diff", "vs_cfg00_se", "vs_cfg00_folds_better"]] = [pr["mean_diff"], pr["se_diff"], pr["folds_better"]]
        if top is not None:
            for c in st.index:
                pr = paired(c, top)
                st.loc[c, ["vs_top_diff", "vs_top_se", "vs_top_folds_better"]] = [pr["mean_diff"], pr["se_diff"], pr["folds_better"]]
        st = st.reset_index().merge(cfgs, on="cfg").sort_values("mean_auc", ascending=False)
        st.to_csv(RES / "s2_summary_extended.csv", index=False)

        def cols(*c):
            return st[["cfg", *c]]
        L += [f"## S2 statistics (folds {folds}, full budget)", "",
              "### Validation ROC-AUC for each fold", "",
              md_table(cols(*[f"fold{k}" for k in folds if f"fold{k}" in st], "mean_auc", "sd", "se", "min_fold",
                            "ci95_low", "ci95_high")), "",
              "SD and SE are over folds (n = 5, so they are rough). The 95% interval uses the t distribution with "
              "4 degrees of freedom. The folds share training data, so the true uncertainty is larger.", "",
              "### Fit quality and cost", "",
              md_table(cols("mean_ap", "sd_over_graphs", "train_auc", "gap", "best_epoch", "minutes", "n_params",
                            "max_constraint_err", "mean_fold_rank", "folds_won")), "",
              "`sd_over_graphs` is the SD of the validation AUC over validation graphs (a subject-level spread). "
              "`gap` = train AUC − validation AUC at the best epoch. `folds_won` counts the folds in which the "
              "setting has the best validation AUC.", ""]
        if top is not None:
            L += ["### Paired differences", "",
                  f"Difference in validation AUC for each fold, setting − reference. `vs_cfg00` uses the baseline. "
                  f"`vs_top` uses {top}. A mean difference smaller than its SE is not a real difference.", "",
                  md_table(cols("vs_cfg00_diff", "vs_cfg00_se", "vs_cfg00_folds_better",
                                "vs_top_diff", "vs_top_se", "vs_top_folds_better")), ""]
            tb = st.set_index("cfg").loc[top]
            cand = st[(st.mean_auc >= tb.mean_auc - tb.se) & ~st.cfg.isin(t2[t2.dropped].cfg)]
            cand = cand.sort_values(["hidden_dim", "lr"])
            L += ["### Candidates for the decision (one-SE rule)", "",
                  f"Settings with a mean AUC within 1 SE of the best ({top}, SE {tb.se:.4f}). "
                  "Among these, the first row is the simplest (smallest hidden width, then lowest lr). "
                  "This table is advice. The script does not use it.", "",
                  md_table(cand[["cfg", "mean_auc", "se", "sd", "gap", "n_params", "minutes", "hidden_dim", "lr", "dropout", "loss"]]), ""]
        # ---- did S1 select noise? compare S1 and S2 on fold 1
        s1f = ok1.set_index("cfg").val_roc_auc if len(ok1) else pd.Series(dtype=float)
        f1 = done[done.fold == sw["s1"]["fold"]].set_index("cfg").val_roc_auc
        both = pd.DataFrame({"s1_fold1": s1f.reindex(f1.index), "s2_fold1": f1}).dropna()
        if len(both):
            both["change"] = both.s2_fold1 - both.s1_fold1
            L += ["### S1 against S2 on fold 1", "",
                  "Same fold and same seed. The S2 budget is longer (more epochs, more patience), so a rise is normal. "
                  "A fall for most settings means that S1 chose settings that were lucky on the short budget.", "",
                  md_table(both.reset_index()), ""]
    # ---- reference AUCs (template, CN, AA)
    ref = REF_AUC
    if ref.exists():
        r = pd.read_csv(ref)
        w = r.pivot(index="reference", columns="fold", values="val_roc_auc")
        w.columns = [f"fold{c}" for c in w.columns]
        L += ["## Reference AUCs (no training; same validation pairs)", "",
              md_table(w.reset_index()), "",
              "A tuned FHNN must beat the group template to show that it learns more than the group-average connectome.", ""]
    return L


def write_summary(cfgs, t1, keep, t2, per, sw) -> dict:
    n1 = int((t1.status != "pending").sum())
    lines = [f"# Aim 1 FHNN sweep summary ({dt.datetime.now():%Y-%m-%d %H:%M})", "",
             "Objective: mean held-out validation-edge ROC-AUC. Aggregate numbers only.", "",
             f"## S1 (fold {sw['s1']['fold']}): {n1}/{len(t1)} runs finished", "",
             md_table(t1[["rank", "cfg", "status", "val_roc_auc", "val_ap", "best_epoch", "minutes"] + KEYS]), ""]
    out = {"S1_done": n1, "S1_total": len(t1)}
    if t2 is not None:
        n2 = int((per.status != "pending").sum())
        out.update(S2_kept=keep, S2_done=n2, S2_total=len(per))
        lines += [f"## S2 (folds {sw['s2']['folds']}): {n2}/{len(per)} runs finished", "",
                  md_table(t2[["rank", "cfg", "n_done", "n_failed", "dropped", "mean_val_roc_auc", "sd_val_roc_auc",
                               "mean_val_ap", "mean_fold_rank"]]), ""]
        fw = per[per.status == "done"].sort_values("val_roc_auc", ascending=False).groupby("fold").head(1)
        lines += ["Winner of each fold: " + ", ".join(f"fold {r.fold}: {r.cfg}" for r in fw.sort_values("fold").itertuples()), ""]
        if n2 == len(per):
            top = t2.iloc[0]
            win = top.cfg if pd.notna(top.mean_val_roc_auc) and not top.dropped else None
            out["proposed_winner"] = win
            if win:
                base, w = cfgs.set_index("cfg").loc["cfg00"], cfgs.set_index("cfg").loc[win]
                diff = [f"{k}: {base[k]} -> {w[k]}" for k in KEYS if str(base[k]) != str(w[k])]
                b2 = t2.set_index("cfg").loc["cfg00"]
                lines += [f"## Proposed winner: {win}", "",
                          f"Mean validation ROC-AUC {top.mean_val_roc_auc:.4f} (cfg00: {b2.mean_val_roc_auc:.4f}). "
                          "This value is biased upward (maximum over settings); report the test AUC.", "",
                          "Differences from cfg00: " + ("; ".join(diff) if diff else "none (cfg00 won)"), "",
                          "Freeze with `run_sweep.py freeze` after a check."]
    try:
        lines += [""] + extra_report(cfgs, t1, keep, t2, per, sw)
    except Exception as e:                                     # the extra statistics must never stop the sweep
        lines += ["", f"(Extra statistics failed: {type(e).__name__}: {e})"]
    (RES / "sweep_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# ----------------------------------------------------------------------------- commands
LOCK_STALE_SECONDS = 300                                      # a lock without a heartbeat for 5 min is stale


def lock_path() -> Path:
    return RES / "run.lock"


def lock_state() -> dict | None:
    """The running sweep's lock, or None. A lock whose heartbeat is older than LOCK_STALE_SECONDS is stale."""
    p = lock_path()
    if not p.exists():
        return None
    try:
        info = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    age = time.time() - p.stat().st_mtime
    return None if age > LOCK_STALE_SECONDS else {**info, "heartbeat_age_s": round(age)}


class SweepLock:
    """One `run` at a time. The lock file is touched every 30 s; status reads it to tell whether a sweep runs."""

    def __enter__(self):
        held = lock_state()
        if held:
            raise AlreadyRunning(f"another sweep is running (pid {held['pid']}, started {held['started']}); not starting a second one")
        p = lock_path()
        if p.exists() and time.time() - p.stat().st_mtime > LOCK_STALE_SECONDS:
            p.unlink(missing_ok=True)                          # stale lock (no heartbeat for 5 min)
        try:                                                   # atomic: only one process can create the file
            fd = os.open(lock_path(), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise AlreadyRunning("another sweep created the lock at the same time; not starting a second one")
        self._token = {"pid": os.getpid(), "started": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"}
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(self._token))
        self._stop = threading.Event()
        self._beat = threading.Thread(target=self._heartbeat, daemon=True)
        self._beat.start()
        return self

    def _heartbeat(self):
        while not self._stop.wait(30):
            try:
                os.utime(lock_path())
            except OSError:
                pass

    def __exit__(self, *exc):
        self._stop.set()
        try:                                                   # delete the lock only if it is still ours
            if json.loads(lock_path().read_text(encoding="utf-8")) == self._token:
                lock_path().unlink(missing_ok=True)
        except (OSError, json.JSONDecodeError):
            pass
        return False


def cmd_status(cfgs, sw, quiet=False) -> dict:
    t1, keep, t2, per = tables(cfgs, sw)
    out = write_summary(cfgs, t1, keep, t2, per, sw)
    out["running"] = lock_state()
    if not quiet:
        lk = out["running"]
        print(f"SWEEP RUNNING (pid {lk['pid']}, started {lk['started']})" if lk else "SWEEP NOT RUNNING")
        print(f"S1: {out['S1_done']}/{out['S1_total']} finished, "
              f"{int(t1.status.isin(['failed', 'nan']).sum())} failed or nan")
        if out["S1_done"]:
            print(t1[["rank", "cfg", "status", "val_roc_auc", "val_ap", "best_epoch", "minutes"]].head(8)
                  .to_string(index=False))
        if t2 is not None:
            print(f"\nS2 ({', '.join(keep)}): {out['S2_done']}/{out['S2_total']} finished")
            print(t2[["rank", "cfg", "n_done", "dropped", "mean_val_roc_auc", "sd_val_roc_auc", "mean_val_ap"]]
                  .to_string(index=False))
        if out.get("proposed_winner"):
            print(f"\nProposed winner: {out['proposed_winner']}. Check {RES / 'sweep_summary.md'}, then run `freeze`.")
        mins = pd.to_numeric(t1.minutes, errors="coerce").dropna()
        if len(mins):
            print(f"\nMean minutes per S1 run: {mins.mean():.1f}")
    return out


def cmd_run(cfgs, sw, workers, threads, until, retry, max_hours) -> int:
    deadline = time.time() + max_hours * 3600
    idx = cfgs.set_index("cfg").to_dict("index")
    try:
        with SweepLock():
            todo = pending("S1", cfgs.cfg.tolist(), [sw["s1"]["fold"]], retry)
            run_jobs([("S1", c, k, command(c, idx[c], "S1", k, sw["s1"], threads)) for c, k in todo], workers, deadline)
            _, keep, _, _ = tables(cfgs, sw)
            if until != "S1" and keep:
                todo = pending("S2", keep, sw["s2"]["folds"], retry)
                run_jobs([("S2", c, k, command(c, idx[c], "S2", k, sw["s2"], threads)) for c, k in todo],
                         workers, deadline)
    except AlreadyRunning as e:
        print(f"ALREADY RUNNING: {e}")
        return 3
    except Stop as e:
        print(f"\nSTOPPED: {e}")
        cmd_status(cfgs, sw)
        return 2
    cmd_status(cfgs, sw)
    return 0


def cmd_freeze(cfgs, sw) -> int:
    st = cmd_status(cfgs, sw, quiet=True)
    win = st.get("proposed_winner")
    if not win:
        sys.exit("S2 is not complete, or no setting is eligible; nothing to freeze")
    row = cfgs.set_index("cfg").loc[win]
    t2 = tables(cfgs, sw)[2].set_index("cfg")
    block = f"fhnn_tuned_{BAND_SUB}" if BAND_SUB else "fhnn_tuned"
    lines = ["", f"{block}:" + " " * max(1, 39 - len(block)) + "# written by scripts/run_sweep.py freeze; overrides fhnn:",
             "  tuned_by: aim1_sweep" + (f"_{BAND_SUB}" if BAND_SUB else ""), f"  date: {dt.date.today().isoformat()}", f"  winner: {win}",
             f"  mean_val_roc_auc: {t2.loc[win, 'mean_val_roc_auc']:.4f}   # biased upward (max over settings); report test AUC"]
    for k in KEYS:
        v = norm(k, row[k])
        lines.append(f"  {k}: {'None' if v is None else v}")
    for k in ("epochs", "patience", "min_epochs"):
        lines.append(f"  {k}: {sw['s2'][k]}")
    text = CONFIG.read_text(encoding="utf-8")
    text = re.sub(r"\n" + re.escape(block) + r":.*?(?=\n\S|\Z)", "", text, flags=re.S)     # replace an earlier freeze
    CONFIG.write_text(text.rstrip("\n") + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Froze {win} into {CONFIG} ({block}).")
    return 0


def main() -> int:
    global RES, RUNS, CONFIG, SMOKE_FLAGS, BAND_FLAGS, BAND_SUB, REF_AUC
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["status", "run", "freeze"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=None, help="torch threads per run (default: physical cores / workers)")
    ap.add_argument("--until", choices=["S1", "S2"], default="S2")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--band", default=None,
                    help="alternative band (e.g. Theta): own folders results/aim1/sweep_<band>, logs/fhnn/sweep_<band>; "
                         "freeze writes fhnn_tuned_<band>")
    ap.add_argument("--smoke", action="store_true",
                    help="logic test: 3 settings, folds 1-2, 2 epochs, 10 training graphs; separate output folders "
                         "(results/aim1/sweep_smoke, logs/fhnn/sweep_smoke) and a config copy")
    a = ap.parse_args()
    full = load_config()
    sw = full["sweep"]
    BAND_SUB = band_subdir(full, a.band)
    if BAND_SUB:
        RES = ROOT / "results" / "aim1" / f"sweep_{BAND_SUB}"
        RUNS = ROOT / "logs" / "fhnn" / f"sweep_{BAND_SUB}"
        REF_AUC = ROOT / "results" / "aim1" / BAND_SUB / "reference_auc.csv"
        BAND_FLAGS = ["--band", a.band]
    if a.smoke:
        suf = f"_{BAND_SUB}" if BAND_SUB else ""
        RES, RUNS = ROOT / "results" / "aim1" / f"sweep_smoke{suf}", ROOT / "logs" / "fhnn" / f"sweep_smoke{suf}"
        RES.mkdir(parents=True, exist_ok=True)
        cfg_copy = RES / "study_config_copy.yaml"
        if not cfg_copy.exists():
            cfg_copy.write_text(CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
        CONFIG = cfg_copy
        sw = dict(sw, n_random=2, s1=dict(sw["s1"], epochs=2, patience=1, min_epochs=1, keep_top=1),
                  s2=dict(sw["s2"], folds=[1, 2], epochs=2, patience=1, min_epochs=1))
        SMOKE_FLAGS = ["--max-train-graphs", "10"]
    RES.mkdir(parents=True, exist_ok=True)
    cfgs = load_configs(sw)
    threads = a.threads or max(1, (os.cpu_count() or 2) // 2 // a.workers)
    if a.command == "status":
        cmd_status(cfgs, sw)
        return 0
    if a.command == "run":
        return cmd_run(cfgs, sw, a.workers, threads, a.until, a.retry_failed, a.max_hours)
    return cmd_freeze(cfgs, sw)


if __name__ == "__main__":
    sys.exit(main())
