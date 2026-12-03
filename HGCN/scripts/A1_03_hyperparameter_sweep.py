"""Standalone, resumable Aim 1 sweep. No test scoring is performed.

uv run python HGCN/scripts/A1_03_hyperparameter_sweep.py start          # detach; prevent idle sleep on macOS
uv run python HGCN/scripts/A1_03_hyperparameter_sweep.py status
uv run python HGCN/scripts/A1_03_hyperparameter_sweep.py run            # foreground, same resumable sweep
Add --smoke for a separate two-epoch integration run. Completed folds are kept;
an unfinished fold restarts from its beginning. One training process at a time.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import fcntl
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback

import yaml

from _paths import recorded_path, provenance_paths, path_only_manifest_match

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent
DEFAULT = HERE / "config/A1_03_hyperparameter_sweep.yaml"
SCRIPT = Path(__file__).resolve()
ALLOWED = {
    "model.hidden_dim", "model.activation", "training.learning_rate",
    "training.dropout", "training.weight_decay", "training.margin",
    "training.decoder_r", "training.decoder_t", "training.grad_clip",
    "training.lr_reduce_freq", "training.loss", "training.negative_ratio",
    "training.learn_decoder",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def write_json(path, obj):
    atomic_text(path, json.dumps(obj, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


@contextlib.contextmanager
def exclusive(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "sweep.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This sweep already has an active controller or training process.") from None
        try:
            yield handle
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def settings(args):
    config = yaml.safe_load(args.config.read_text())
    if args.smoke:
        config = copy.deepcopy(config)
        config["n_random"] = 1
        config["keep_top"] = 1
        config["folds"] = [1, 2]
        config["screen"] = {"fold": 1, "epochs": 2, "min_epochs": 0, "patience": 1}
        config["full"] = {"epochs": 2, "min_epochs": 0, "patience": 1}
        config["output_root"] += "_smoke"
    config["smoke"] = args.smoke
    if not set(config["space"]) <= ALLOWED or not config["space"]:
        raise ValueError("Unknown or empty sweep search space")
    if any(not isinstance(v, list) or not v for v in config["space"].values()):
        raise ValueError("Every search parameter needs a nonempty list")
    if not config["bands"] or not set(config["bands"]) <= {"Alpha", "Theta"}:
        raise ValueError("Select Alpha and/or Theta")
    if not config["folds"] or not set(config["folds"]) <= set(range(1, 6)):
        raise ValueError("Select subject folds 1-5")
    if len(set(config["folds"])) != len(config["folds"]) or len(set(config["bands"])) != len(config["bands"]):
        raise ValueError("Duplicate band/fold")
    if config["n_random"] < config["keep_top"] or config["keep_top"] < 1:
        raise ValueError("Need at least keep_top random candidates")
    if config["screen"]["fold"] not in config["folds"]:
        raise ValueError("Screening fold must be in the full-stage folds")
    if config["training_seed"] < 0 or config["random_seed"] < 0 or config["auc_bin_width"] <= 0:
        raise ValueError("Invalid seed or AUC bin width")
    for stage in ("screen", "full"):
        b = config[stage]
        if not 0 <= b["min_epochs"] < b["epochs"] or b["patience"] < 1:
            raise ValueError("Invalid epoch/early-stopping budget")
    folder = (ROOT / config["output_root"]).resolve()
    if not folder.is_relative_to(HERE / "results"):
        raise ValueError("Sweep outputs must stay inside ignored HGCN/results/")
    return config, folder


def candidates(config, base):
    def values(cfg):
        return {k: cfg[k.split(".")[0]][k.split(".")[1]] for k in config["space"]}
    rows = [{"id": "cfg000", "settings": values(base)}]
    seen = {json.dumps(rows[0]["settings"], sort_keys=True)}
    rng = random.Random(config["random_seed"])
    for _ in range(100000):
        if len(rows) == config["n_random"] + 1:
            return rows
        sample = {key: rng.choice(options) for key, options in config["space"].items()}
        # Margin does not affect BCE. Avoid counting these as distinct searches.
        if sample.get("training.loss") == "bce":
            sample["training.margin"] = base["training"]["margin"]
        key = json.dumps(sample, sort_keys=True)
        if key not in seen:
            seen.add(key)
            rows.append({"id": f"cfg{len(rows):03d}", "settings": sample})
    raise ValueError("Search space is too small for the requested unique candidates")


def make_manifest(config):
    base_path = (ROOT / config["base_config"]).resolve()
    base = yaml.safe_load(base_path.read_text())
    common_path = ROOT / base["study"]["shared_config"]
    # Shared YAML includes dated FHNN metadata; normalize dates in the JSON snapshot.
    common = json.loads(json.dumps(yaml.safe_load(common_path.read_text()), default=str))
    if not set(config["folds"]) <= set(range(1, common["splits"]["n_folds"] + 1)):
        raise ValueError("Fold not present in shared study")
    paths = [SCRIPT, base_path, Path(__file__).resolve().parent / "A1_01_link_prediction.py", ROOT / "uv.lock", common_path,
             ROOT / "VCI_FHNN/src/fhnn_data.py", ROOT / "VCI_FHNN/scripts/aim1_train_fold.py",
             ROOT / "VCI_FHNN/scripts/aim1_eval.py"]
    paths += provenance_paths()
    paths += sorted((HERE / "fhnn_vci_public").rglob("*.py"))
    interim = ROOT / "VCI_FHNN/data/interim"
    paths += [interim / "manifest.csv", interim / "splits.csv"]
    paths += [interim / f"adj_top5_{b.lower()}.npy" for b in config["bands"]]
    versions = {k: importlib.metadata.version(k) for k in ["torch", "numpy", "scipy", "pandas", "scikit-learn", "geoopt", "pyyaml"]}
    return {"schema": 1, "sweep": config, "base_config": base, "shared_config": common,
            "candidates": candidates(config, base), "versions": versions,
            "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in paths},
            "test_evaluated": False,
            "ranking": "Same FHNN fixed ROC-AUC bins, then AP, smaller hidden width, lower learning rate.",
            "interpretation": "Follow-up Aim 1 search on previously viewed partitions. Joint selection across folds is not nested CV; do not treat these as leakage-free Aim 2 encoders."}


def verify_sources(manifest):
    for name, expected in manifest["source_sha256"].items():
        if not recorded_path(name, expected).is_file() or digest(recorded_path(name, expected)) != expected:
            raise RuntimeError(f"Source/data changed: {name}. Restore frozen inputs or use a new output_root.")
    for name, expected in manifest["versions"].items():
        if importlib.metadata.version(name) != expected:
            raise RuntimeError(f"Dependency changed: {name}. Restore the environment or use a new output_root.")


def prepare(folder, config):
    current = make_manifest(config)
    path = folder / "manifest.json"
    if path.exists():
        if not path_only_manifest_match(read_json(path), current):
            raise RuntimeError("Sweep inputs changed. Restore original settings/source/data or choose a new output_root.")
        return read_json(path)
    unexpected = [p.name for p in folder.iterdir() if p.name != "sweep.lock"]
    if unexpected:
        raise RuntimeError("Output folder has files but no manifest; choose a new output_root.")
    write_json(path, current)
    atomic_text(folder / "sweep.yaml", yaml.safe_dump(config, sort_keys=False))
    atomic_text(folder / "base_config.yaml", yaml.safe_dump(current["base_config"], sort_keys=False))
    atomic_text(folder / "shared_study_config.yaml", yaml.safe_dump(current["shared_config"], sort_keys=False))
    return current


def job_dir(folder, band, stage, cfg_id, fold):
    return folder / band.lower() / stage / cfg_id / f"fold{fold}"


def completed(path):
    marker = path / "completed.json"
    if not path.exists():
        return None
    if not marker.is_file():
        raise RuntimeError(f"Incomplete committed folder: {path}; inspect it before retrying")
    saved = read_json(marker)
    for name, expected in saved["sha256"].items():
        if not (path / name).is_file() or digest(path / name) != expected:
            raise RuntimeError(f"Saved run is damaged: {path / name}")
    config_path = path.with_suffix(".yaml")
    if not config_path.is_file() or digest(config_path) != saved["configuration_sha256"]:
        raise RuntimeError(f"Saved run configuration changed: {config_path}")
    result = read_json(path / "metrics.json")
    if result["test_evaluated"] or not all(math.isfinite(result["validation"][k]) for k in ["roc_auc", "ap"]):
        raise RuntimeError("Invalid saved validation-only run")
    return result


def job_config(manifest, candidate, band, stage, fold):
    cfg = copy.deepcopy(manifest["base_config"])
    for key, value in candidate["settings"].items():
        group, name = key.split(".")
        cfg[group][name] = value
    cfg["study"].update(bands=[band], folds=[fold], seeds=[manifest["sweep"]["training_seed"]])
    cfg["training"].update({k: v for k, v in manifest["sweep"][stage].items() if k != "fold"})
    cfg["evaluation"]["evaluate_test"] = False
    cfg["runtime"]["threads"] = 1
    return cfg


def worker(args):
    """Only this subprocess imports/trains HGCN. It never calls run_experiment/test evaluation."""
    import A1_01_link_prediction as hgcn
    folder = args.folder.resolve()
    manifest = read_json(folder / "manifest.json")
    verify_sources(manifest)
    candidate = next(c for c in manifest["candidates"] if c["id"] == args.candidate)
    final = job_dir(folder, args.band, args.stage, args.candidate, args.fold)
    if completed(final):
        return
    partial = final.with_name(final.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    final.parent.mkdir(parents=True, exist_ok=True)
    cfg = job_config(manifest, candidate, args.band, args.stage, args.fold)
    cfg_path = final.with_suffix(".yaml")
    atomic_text(cfg_path, yaml.safe_dump(cfg, sort_keys=False))
    cfg, common = hgcn.read_config(cfg_path)
    hgcn.initialize(cfg, cfg["study"]["seeds"][0])
    _, man, spl, graphs = hgcn.load_graphs(cfg, common, args.band)
    assignment = None
    if manifest["sweep"]["smoke"]:
        fg = hgcn.shared.fold_graphs(man, spl, args.fold)
        assignment = hgcn.shared.FoldGraphs(fg.train[:4], fg.val, fg.test)
    hgcn.train_fold(cfg, common, graphs, man, spl, args.band, args.fold,
                    cfg["study"]["seeds"][0], partial, fold_assignment=assignment)
    files = ["checkpoint.pt", "history.csv", "metrics.json", "learning_curves.png"]
    write_json(partial / "completed.json", {
        "sha256": {name: digest(partial / name) for name in files},
        "configuration_sha256": digest(cfg_path), "test_evaluated": False})
    os.replace(partial, final)  # Completion is committed only when all artifacts exist.


def ranking(row, width):
    return (-math.floor(row["val_roc_auc"] / width), -row["val_ap"],
            row["hidden_dim"], row["learning_rate"], row["candidate"])


def metrics_row(candidate, results):
    n = len(results)
    return {"candidate": candidate["id"], "val_roc_auc": sum(x["validation"]["roc_auc"] for x in results) / n,
            "val_ap": sum(x["validation"]["ap"] for x in results) / n,
            "hidden_dim": candidate["settings"].get("model.hidden_dim", 24),
            "learning_rate": candidate["settings"].get("training.learning_rate", .05), "n_folds": n}


def progress(folder, manifest):
    rows = []
    for band in manifest["sweep"]["bands"]:
        for stage in ("screen", "full"):
            for candidate in manifest["candidates"]:
                folds = [manifest["sweep"]["screen"]["fold"]] if stage == "screen" else manifest["sweep"]["folds"]
                for fold in folds:
                    path = job_dir(folder, band, stage, candidate["id"], fold)
                    if not path.exists() and not path.with_suffix(".failed.json").exists():
                        continue
                    result = completed(path)
                    rows.append({"band": band, "stage": stage, "candidate": candidate["id"], "fold": fold,
                                 "status": "completed" if result else "failed",
                                 "val_roc_auc": result["validation"]["roc_auc"] if result else "",
                                 "val_ap": result["validation"]["ap"] if result else "",
                                 "epochs": result["epochs_run"] if result else "",
                                 "seconds": result["elapsed_seconds"] if result else ""})
    text = io.StringIO()
    fields = ["band", "stage", "candidate", "fold", "status", "val_roc_auc", "val_ap", "epochs", "seconds"]
    writer = csv.DictWriter(text, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(folder / "progress.csv", text.getvalue())
    return sum(row["status"] == "completed" for row in rows), sum(row["status"] == "failed" for row in rows)


def run(args, config, folder):
    with exclusive(folder) as lock:
        manifest = prepare(folder, config)
        state = {"pid": os.getpid(), "phase": "running", "started_at": time.time(), "test_evaluated": False}
        power = None
        if sys.platform == "darwin" and shutil.which("caffeinate"):
            power = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())], stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        new_jobs = failures = 0
        def update(**extra):
            done, bad = progress(folder, manifest)
            state.update(completed=done, failed=bad, updated_at=time.time(), **extra)
            write_json(folder / "status.json", state)

        def execute(candidate, band, stage, fold):
            nonlocal new_jobs, failures
            path = job_dir(folder, band, stage, candidate["id"], fold)
            if completed(path):
                print(f"SKIP {band} {stage} {candidate['id']} fold {fold}", flush=True)
                return True
            if args.max_jobs is not None and new_jobs >= args.max_jobs:
                raise InterruptedError("Reached --max-jobs; saved runs will be skipped on restart.")
            verify_sources(manifest)
            path.parent.mkdir(parents=True, exist_ok=True)
            label = f"{band} {stage} {candidate['id']} fold {fold}"
            update(current_job=label, current_log=str(path.with_suffix(".log")), job_started_at=time.time())
            print(f"START {label}", flush=True)
            command = [sys.executable, "-u", str(SCRIPT), "worker", "--folder", str(folder),
                       "--band", band, "--stage", stage, "--candidate", candidate["id"], "--fold", str(fold)]
            env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            with path.with_suffix(".log").open("a") as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
                try:
                    code = child.wait()
                except BaseException:
                    child.terminate()
                    child.wait()
                    raise
            new_jobs += 1
            ok = code == 0 and completed(path) is not None
            if ok:
                path.with_suffix(".failed.json").unlink(missing_ok=True)
                failures = 0
            else:
                write_json(path.with_suffix(".failed.json"), {"returncode": code, "log": str(path.with_suffix(".log"))})
                failures += 1
            update(current_job=None)
            print(f"{'DONE' if ok else 'FAILED'} {label}", flush=True)
            if failures >= 3:
                raise RuntimeError("Three consecutive jobs failed. Inspect logs, then restart; completed work is kept.")
            return ok

        try:
            update(current_job=None)
            for band in config["bands"]:
                successful = []
                for candidate in manifest["candidates"]:
                    if execute(candidate, band, "screen", config["screen"]["fold"]):
                        result = completed(job_dir(folder, band, "screen", candidate["id"], config["screen"]["fold"]))
                        successful.append(metrics_row(candidate, [result]))
                baseline = next((r for r in successful if r["candidate"] == "cfg000"), None)
                if baseline is None:
                    raise RuntimeError("Baseline screening failed; inspect its log before continuing.")
                ordered = sorted(successful, key=lambda r: ranking(r, config["auc_bin_width"]))
                shortlist = [r["candidate"] for r in ordered if r["candidate"] != "cfg000"][:config["keep_top"]]
                if len(shortlist) < config["keep_top"]:
                    raise RuntimeError("Not enough successful screening candidates; inspect failures and restart.")
                shortlist += ["cfg000"]
                write_json(folder / band.lower() / "screen_ranking.json", {"ranking": ordered, "shortlist": shortlist})
                finalists = []
                for cfg_id in shortlist:
                    candidate = next(c for c in manifest["candidates"] if c["id"] == cfg_id)
                    good = [execute(candidate, band, "full", fold) for fold in config["folds"]]
                    if all(good):
                        results = [completed(job_dir(folder, band, "full", cfg_id, k)) for k in config["folds"]]
                        finalists.append(metrics_row(candidate, results))
                if not finalists or not any(r["candidate"] == "cfg000" for r in finalists):
                    raise RuntimeError("No complete finalists or baseline full training failed; inspect logs.")
                ordered = sorted(finalists, key=lambda r: ranking(r, config["auc_bin_width"]))
                winner = ordered[0]
                write_json(folder / band.lower() / "selection.json", {
                    "band": band, "winner": winner, "ranking": ordered, "shortlist": shortlist,
                    "excluded_incomplete": [c for c in shortlist if c not in {r["candidate"] for r in finalists}],
                    "checkpoint_paths": [str(job_dir(folder, band, "full", winner["candidate"], k).relative_to(folder) / "checkpoint.pt") for k in config["folds"]],
                    "test_evaluated": False, "smoke": config["smoke"]})
                chosen = next(c for c in manifest["candidates"] if c["id"] == winner["candidate"])
                frozen = job_config(manifest, chosen, band, "full", config["folds"][0])
                frozen["study"]["folds"] = config["folds"]
                atomic_text(folder / band.lower() / "selected_config.yaml", yaml.safe_dump(frozen, sort_keys=False))
                print(f"SELECTED {band}: {winner['candidate']} validation ROC-AUC {winner['val_roc_auc']:.4f}", flush=True)
            update(phase="completed", current_job=None)
        except InterruptedError as exc:
            update(phase="paused", message=str(exc))
            print(str(exc), flush=True)
        except BaseException as exc:
            update(phase="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", message=str(exc))
            raise
        finally:
            if power is not None:
                power.terminate()
                power.wait()


def status(folder):
    if not (folder / "status.json").exists():
        print(f"Not started: {folder}")
        return
    state = read_json(folder / "status.json")
    # Probe the existing advisory lock without modifying the sweep directory.
    with (folder / "sweep.lock").open("rb") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            active = False
        except BlockingIOError:
            active = True
    if state["phase"] == "running" and not active:
        state["phase"] = "interrupted - run start again to resume"
    print(json.dumps({**state, "process_active": active, "output": str(folder)}, indent=2))
    print(f"Log: {folder / 'sweep.log'}")


def start(args, config, folder):
    with exclusive(folder):
        prepare(folder, config)
    command = [sys.executable, "-u", str(SCRIPT), "run", "--config", str(args.config)]
    if args.smoke:
        command += ["--smoke"]
    if args.max_jobs is not None:
        command += ["--max-jobs", str(args.max_jobs)]
    with (folder / "sweep.log").open("a") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(.8)
    if child.poll() is not None and child.returncode != 0:
        raise RuntimeError(f"Sweep failed to start. Read {folder / 'sweep.log'}")
    print(f"Detached sweep launched (PID {child.pid}). Output: {folder}\nLog: {folder / 'sweep.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["start", "run", "status", "worker"])
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--smoke", action="store_true", help="Separate two-epoch integration run on four training graphs")
    parser.add_argument("--max-jobs", type=int, help="Finish at most this many new jobs, then exit; rerun to resume")
    parser.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--band", choices=["Alpha", "Theta"], help=argparse.SUPPRESS)
    parser.add_argument("--stage", choices=["screen", "full"], help=argparse.SUPPRESS)
    parser.add_argument("--candidate", help=argparse.SUPPRESS)
    parser.add_argument("--fold", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.max_jobs is not None and args.max_jobs < 1:
        parser.error("--max-jobs must be positive")
    if args.command == "worker":
        worker(args)
        return
    args.config = args.config.resolve()
    config, folder = settings(args)
    if args.command == "status":
        status(folder)
    elif args.command == "start":
        start(args, config, folder)
    else:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        run(args, config, folder)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
