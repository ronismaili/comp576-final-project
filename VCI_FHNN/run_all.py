"""One-click runner for the FHNN arm: every step of Aims 1 and 2, for the alpha (primary) and theta bands.

The runner is resumable. It skips a step when the step's output already exists, so a second run continues
where the first one stopped. Each step writes its console output to logs/run_all/<step>.log.

Usage (from any folder; run_all.bat / run_all.sh start it in the conda env vci-fhnn):
    python run_all.py                    run every step that has no output yet
    python run_all.py --list             show each step and its status (done / to do); runs nothing
    python run_all.py --dry-run          print the commands of the steps to do; runs nothing
    python run_all.py --only aim2        run only the steps whose name contains "aim2" (repeatable)
    python run_all.py --from aim1_eval   start at the first step whose name contains "aim1_eval"
    python run_all.py --force            run the selected steps again, also when their output exists
    python run_all.py --bands Alpha      one band only (default: Alpha Theta)
    python run_all.py --workers 4        parallel training runs for the sweep and Stage A

Time: the two Aim 1 sweeps (195 training runs each) take most of the time (many hours on a CPU).
The sweep is resumable: if it stops, run this script again.

Note on the freeze steps: `run_sweep.py freeze` writes the sweep winner into config/study_config.yaml.
The wiki says to read results/aim1/sweep*/sweep_summary.md before the freeze. The runner freezes
automatically when no fhnn_tuned block exists; it never replaces an existing block unless --force is given.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from src.aim2_outputs import SOURCES, estimate_complete, metrics_complete

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
CONFIG = ROOT / "config" / "study_config.yaml"
FHNN_REPO = ROOT / "fhnn_vci_public"
FHNN_URL = "https://github.com/dimitriospantazis/fhnn_vci_public.git"
PLV_ROOT = ROOT / "data" / "PLV mats"
LABELS = ROOT / "data" / "labels" / "labels.csv"
INTERIM = ROOT / "data" / "interim"
RUN_LOGS = ROOT / "logs" / "run_all"
PRIMARY = "Alpha"
TASKS = ("current", "moca6m")


@dataclass
class Step:
    name: str
    cmd: list[str]
    done: Callable[[], bool]
    note: str = ""
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers
def load_config() -> dict:
    import yaml
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def sub(band: str) -> str:
    """'' for the primary band, else the lower-case tag (theta): the folder level the scripts use."""
    return "" if band == PRIMARY else band.lower()


def tuned_block_name(band: str) -> str:
    return f"fhnn_tuned_{sub(band)}" if sub(band) else "fhnn_tuned"


def winner(band: str) -> str | None:
    blk = load_config().get(tuned_block_name(band)) or {}
    return blk.get("winner")


def exists(*paths: Path) -> Callable[[], bool]:
    return lambda: all(p.exists() for p in paths)


def estimate_done(directory: Path, task: str, estimate: str, summary: Path) -> Callable[[], bool]:
    predictions = directory / SOURCES[estimate].format(task=task)
    return lambda: estimate_complete(summary, predictions, estimate, task)


def newer_than(path: Path, ref: Path) -> Callable[[], bool]:
    """Done when path exists and is newer than ref (or ref does not exist)."""
    return lambda: path.exists() and (not ref.exists() or path.stat().st_mtime >= ref.stat().st_mtime)


def py(script: str, *args: str) -> list[str]:
    return [sys.executable, "-X", "utf8", str(SCRIPTS / script), *args]


def band_args(band: str) -> list[str]:
    return [] if band == PRIMARY else ["--band", band]


def child_env() -> dict:
    """The conda env's DLL folders first on PATH, as `conda activate` does (torch needs them on Windows)."""
    prefix = Path(sys.executable).resolve().parent
    extra = [prefix, prefix / "Library" / "mingw-w64" / "bin", prefix / "Library" / "usr" / "bin",
             prefix / "Library" / "bin", prefix / "Scripts", prefix / "bin"]
    env = dict(os.environ, PYTHONWARNINGS="ignore", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg",
               CONDA_PREFIX=str(prefix))
    env["PATH"] = os.pathsep.join([str(p) for p in extra if p.exists()] + [env.get("PATH", "")])
    return env


# ----------------------------------------------------------------------------- the pipeline
def build_steps(bands: list[str], workers: int) -> list[Step]:
    R1, R2, LOGS, FIG = ROOT / "results" / "aim1", ROOT / "results" / "aim2", ROOT / "logs" / "fhnn", ROOT / "figures"
    run0 = ROOT / "results" / "run0_original"
    steps: list[Step] = [
        # Run 0: the unchanged original pipeline on a copy (reference only, not held-out)
        Step("run0_saved", py("run0_original_reference.py", "--step1", "saved"),
             exists(run0 / "saved" / "summary.json")),
        Step("run0_rerun", py("run0_original_reference.py", "--step1", "rerun"),
             exists(run0 / "rerun" / "summary.json")),
        # Step 0 needs the manifest before the labels exist; the labels then stratify the folds
        Step("step0_manifest", py("step0_build_dataset.py"), exists(INTERIM / "manifest.csv"),
             "first pass: manifest.csv for make_labels.py"),
        Step("labels", py("make_labels.py"), exists(LABELS), "reads data/PLV mats/VCI/JHU VCI REDCap deID.csv"),
    ]
    for band in bands:
        s, t = sub(band), band.lower()
        r1, r2, logs, fig = R1 / s, R2 / s, LOGS / s, FIG / s
        sweep_res = R1 / (f"sweep_{s}" if s else "sweep")
        tag = f"_{t}"
        step0_args = ["--write-target"] if band == PRIMARY else ["--band", band]
        steps += [
            Step(f"step0{tag}", py("step0_build_dataset.py", *step0_args),
                 newer_than(INTERIM / f"step0_summary_{t}.json", LABELS), "graphs and folds, with labels"),
        ]
        if band != PRIMARY:
            steps.append(Step(f"run0_rerun{tag}", py("run0_original_reference.py", "--step1", "rerun", "--band", band),
                              exists(run0 / f"rerun_{t}" / "summary.json")))
        steps += [
            Step(f"aim1_reference_auc{tag}", py("aim1_reference_auc.py", *band_args(band)),
                 exists(r1 / "reference_auc.csv")),
            Step(f"aim1_sweep{tag}", py("run_sweep.py", "run", "--workers", str(workers), "--max-hours", "1000",
                                        *band_args(band)),
                 lambda b=band: winner(b) is not None, "hours; resumable"),
            Step(f"aim1_freeze{tag}", py("run_sweep.py", "freeze", *band_args(band)),
                 lambda b=band: winner(b) is not None, f"writes {tuned_block_name(band)} into the config"),
            Step(f"aim1_stageA{tag}", py("aim1_stageA_run.py", "--band", band, "--workers", str(workers)),
                 exists(logs / "fold5" / "result.json", logs / "baseline_cfg00" / "fold5" / "result.json")),
            Step(f"aim1_stageA_compare{tag}", py("aim1_stageA_compare.py", *band_args(band)),
                 exists(r1 / "stageA_test_compare.csv")),
            Step(f"aim1_stageA_train_val{tag}", py("aim1_stageA_train_val.py", *band_args(band)),
                 exists(r1 / "stageA_train_val_gap.csv")),
            Step(f"aim1_eval{tag}", py("aim1_eval.py", *band_args(band)), exists(r1 / "aim1_fhnn_summary.csv")),
            Step(f"aim1_threshold_metrics{tag}", py("aim1_threshold_metrics.py", *band_args(band)),
                 exists(r1 / "aim1_threshold_metrics.csv")),
            Step(f"aim2_embed{tag}", py("aim2_embed.py", *band_args(band)),
                 exists(r2 / "aim2_embed_summary.json", INTERIM / f"aim2_embeddings_{t}.npz")),
        ]
        for task in TASKS:
            steps += [
                Step(f"aim2_classify_{task}{tag}", py("aim2_classify.py", "--task", task, *band_args(band)),
                     estimate_done(r2, task, "protocol", r2 / f"aim2_fhnn_summary_{task}.csv")),
                Step(f"aim2_tune_{task}{tag}", py("aim2_tune.py", "--task", task, *band_args(band)),
                     estimate_done(r2, task, "grid_best", r2 / "tune" / f"{task}_best.csv"), "exhaustive grid (optimistic)"),
                Step(f"aim2_tune_nested_{task}{tag}", py("aim2_tune.py", "--task", task, "--nested", *band_args(band)),
                     estimate_done(r2, task, "nested", r2 / "tune" / f"{task}_nested.csv"), "nested check"),
                Step(f"aim2_threshold_metrics_{task}{tag}", py("aim2_threshold_metrics.py", "--task", task,
                                                               "--require-complete", *band_args(band)),
                     lambda d=r2, task=task: metrics_complete(d, task)),
            ]
            for feats in ("subnet_means", "subnet_regions"):
                steps.append(Step(f"aim2_classify_{task}_{feats}{tag}",
                                  py("aim2_classify.py", "--task", task, "--features", feats, *band_args(band)),
                                  exists(r2 / feats / f"aim2_fhnn_summary_{task}.csv")))
        steps += [
            Step(f"plot_learning_curves{tag}", py("plot_learning_curves.py", *band_args(band)),
                 exists(fig / "run0_rerun_learning_curves.png")),
            Step(f"plot_test_metrics{tag}", py("plot_test_metrics.py", *band_args(band)),
                 exists(fig / "run0_test_metrics.png")),
            Step(f"plot_sweep_curves_cfg00{tag}", py("plot_sweep_cfg_curves.py", "cfg00", *band_args(band)),
                 exists(fig / "sweep_cfg00_S2_curves.png")),
            Step(f"plot_sweep_curves_winner{tag}", [], lambda f=fig, b=band: (winner(b) is not None and
                 (f / f"sweep_{winner(b)}_S2_curves.png").exists()), extra={"winner_plot": band}),
            Step(f"wiki_aim2{tag}", py("aim2_wiki_build.py", t),
                 lambda d=r2, page=ROOT / "deep_learning_wiki" / "wiki" / "results" / f"results-aim2-{t}.md":
                 page.is_file() and all(newer_than(page, d / f"aim2_threshold_metrics_{task}.csv")() for task in TASKS),
                 "rebuilds the wiki results page"),
        ]
    steps.append(Step("wiki_aim2_subnetworks", py("aim2_subnet_wiki_build.py"),
                      newer_than(ROOT / "deep_learning_wiki" / "wiki" / "results" / "results-aim2-subnetworks.md",
                                 R2 / "subnet_regions" / "aim2_fhnn_summary_moca6m.csv")))
    return steps


def resolve(step: Step) -> list[str]:
    """Commands that depend on earlier steps (the sweep winner) are built just before they run."""
    if "winner_plot" in step.extra:
        band = step.extra["winner_plot"]
        w = winner(band)
        if w is None:
            raise RuntimeError(f"no sweep winner for {band}: run the freeze step first")
        return py("plot_sweep_cfg_curves.py", w, *band_args(band))
    return step.cmd


# ----------------------------------------------------------------------------- checks
def preflight(fix: bool) -> None:
    if not FHNN_REPO.exists():
        if not fix:
            sys.exit(f"Missing {FHNN_REPO}. Run without --list/--dry-run to clone it, or clone {FHNN_URL} there.")
        print(f"Cloning {FHNN_URL} -> {FHNN_REPO}")
        subprocess.run(["git", "clone", FHNN_URL, str(FHNN_REPO)], check=True)
        print("The original repo keeps its .npy files in Git LFS: run `git lfs pull` inside it if Run 0 fails.")
    if not PLV_ROOT.exists():
        sys.exit(f"Missing the PLV matrices: {PLV_ROOT}\nPut the 'PLV mats' folder (VCI/, MCI/) there.")
    try:
        import geoopt, sklearn, torch, yaml  # noqa: F401,E401
    except ImportError as e:
        sys.exit(f"{e}. Use the conda env vci-fhnn (environment.yml): run_all.bat or run_all.sh do this.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--list", action="store_true", help="show the steps and their status, run nothing")
    ap.add_argument("--dry-run", action="store_true", help="print the commands of the steps to do, run nothing")
    ap.add_argument("--only", action="append", default=[], help="run only steps whose name contains this text")
    ap.add_argument("--from", dest="start", default=None, help="start at the first step whose name contains this")
    ap.add_argument("--force", action="store_true", help="run the selected steps even when their output exists")
    ap.add_argument("--bands", nargs="+", default=[PRIMARY, "Theta"], help="bands (default: Alpha Theta)")
    ap.add_argument("--workers", type=int, default=4, help="parallel training runs (sweep, Stage A)")
    a = ap.parse_args()

    steps = build_steps([b.capitalize() for b in a.bands], a.workers)
    if a.start:
        idx = next((i for i, s in enumerate(steps) if a.start in s.name), None)
        if idx is None:
            sys.exit(f"no step matches --from {a.start}")
        steps = steps[idx:]
    if a.only:
        steps = [s for s in steps if any(o in s.name for o in a.only)]

    if a.list:
        for s in steps:
            print(f"  [{'done' if s.done() else 'to do'}] {s.name:42s} {s.note}")
        return 0

    preflight(fix=not a.dry_run)
    RUN_LOGS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_run = n_skip = 0
    for s in steps:
        if s.done() and not a.force:
            n_skip += 1
            print(f"skip  {s.name} (output exists)")
            continue
        try:
            cmd = resolve(s)
        except RuntimeError:
            if not a.dry_run:
                raise
            cmd = py("plot_sweep_cfg_curves.py", "<winner after the freeze>")
        shown = "python " + " ".join(str(Path(c).relative_to(ROOT)) if i == 3 else (f'"{c}"' if " " in c else c)
                                     for i, c in enumerate(cmd) if i >= 3)
        if a.dry_run:
            print(f"to do {s.name}: {shown}")
            continue
        log = RUN_LOGS / f"{s.name}.log"
        print(f"\n=== {s.name}: {shown}\n    log: {log.relative_to(ROOT)}", flush=True)
        ts = time.time()
        with log.open("w", encoding="utf-8") as fh:
            p = subprocess.Popen(cmd, cwd=ROOT, env=child_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace")
            for line in p.stdout:
                sys.stdout.write("    " + line)
                fh.write(line)
            rc = p.wait()
        if rc != 0:
            print(f"\nFAILED: {s.name} (exit {rc}). See {log}. Fix the problem, then run run_all again to resume.")
            return rc
        n_run += 1
        print(f"    done in {(time.time() - ts) / 60:.1f} min", flush=True)
    if not a.dry_run:
        print(f"\nFinished: {n_run} steps run, {n_skip} skipped, {(time.time() - t0) / 60:.1f} min.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
