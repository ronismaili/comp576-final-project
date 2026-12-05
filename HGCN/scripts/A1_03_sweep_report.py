"""Observe an existing HGCN sweep without changing its training code or outputs.

uv run python HGCN/scripts/A1_03_sweep_report.py status   # short, pasteable update
uv run python HGCN/scripts/A1_03_sweep_report.py watch    # live updates; Ctrl-C stops only monitoring
uv run python HGCN/scripts/A1_03_sweep_report.py report   # refresh Markdown + aggregate CSV exports
uv run python HGCN/scripts/A1_03_sweep_report.py start    # detached monitor; refresh exports every 30s
"""
from __future__ import annotations

import argparse
import contextlib
import csv
from datetime import datetime
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent
DEFAULT = HERE / "results/sweep/main"
LOCAL = ZoneInfo("America/Chicago")
EPOCH = re.compile(r"epoch (\d+), val AUC ([\d.eE+-]+), AP ([\d.eE+-]+)")
PARAMS = ["model.hidden_dim", "model.activation", "training.learning_rate", "training.dropout",
          "training.weight_decay", "training.margin", "training.decoder_r", "training.decoder_t",
          "training.grad_clip", "training.lr_reduce_freq", "training.loss", "training.negative_ratio",
          "training.learn_decoder"]


def read_json(path):
    return json.loads(path.read_text())


def atomic(path, text):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def csv_text(rows, columns):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def stamp(value):
    return datetime.fromtimestamp(value, LOCAL).strftime("%Y-%m-%d %H:%M:%S %Z") if value else "unknown"


def duration(seconds):
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {seconds:02d}s"


def locked(path):
    if not path.exists():
        return False
    with path.open("rb") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def log_tail(path):
    if not path.is_file():
        return ""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        handle.seek(max(0, handle.tell() - 24000))
        return handle.read().decode("utf-8", errors="replace")


def collect(folder):
    now = time.time()
    manifest = read_json(folder / "manifest.json")
    config = manifest["sweep"]
    state = read_json(folder / "status.json") if (folder / "status.json").exists() else {"phase": "starting"}
    active = locked(folder / "sweep.lock")
    phase = state["phase"]
    if phase == "running" and not active:
        phase = "interrupted - restart with A1_03_hyperparameter_sweep.py start"
    candidates = {item["id"]: item["settings"] for item in manifest["candidates"]}
    jobs, histories = [], []
    for band in config["bands"]:
        for stage in ("screen", "full"):
            for parent in sorted((folder / band.lower() / stage).glob("cfg*")):
                cfg_id = parent.name
                paths = set(parent.glob("fold[0-9]"))
                paths.update(p.with_name(p.name.removesuffix(".failed.json")) for p in parent.glob("fold*.failed.json"))
                for path in sorted(paths):
                    if path.name.endswith(".partial"):
                        continue
                    marker = path / "completed.json"
                    result_file = path / "metrics.json"
                    failure = path.with_suffix(".failed.json")
                    if not marker.is_file() and not failure.is_file():
                        continue
                    ok = marker.is_file()
                    result = read_json(result_file) if ok else {}
                    if result.get("test_evaluated", False):
                        raise ValueError("Unexpected test-evaluated run in validation sweep")
                    metric = result.get("validation", {})
                    row = {"band": band, "stage": stage, "candidate": cfg_id, "fold": int(path.name[4:]),
                           "status": "completed" if ok else "failed", "training_seed": config["training_seed"],
                           "n_parameters": result.get("n_parameters", ""), "best_epoch": result.get("best_epoch", ""),
                           "epochs_run": result.get("epochs_run", ""), "val_roc_auc": metric.get("roc_auc", ""),
                           "val_ap": metric.get("ap", ""), "val_loss": metric.get("loss", ""),
                           "selection_score": (metric["roc_auc"] + metric["ap"]) / 2 if ok else "",
                           "training_seconds": result.get("elapsed_seconds", ""),
                           "constraint_max_error": result.get("constraint_max_error", ""),
                           "test_evaluated": False, "artifact_dir": str(path.relative_to(folder)),
                           "completed_at": stamp(marker.stat().st_mtime) if ok else "",
                           "event_timestamp": (marker if ok else failure).stat().st_mtime,
                           **candidates.get(cfg_id, {})}
                    row["event_id"] = hashlib.sha256((row["artifact_dir"] + row["status"] +
                        (marker if ok else failure).read_text()).encode()).hexdigest()
                    jobs.append(row)
                    if ok:
                        with (path / "history.csv").open() as handle:
                            for epoch in csv.DictReader(handle):
                                histories.append({"band": band, "stage": stage, "candidate": cfg_id,
                                                  "fold": row["fold"], "training_seed": config["training_seed"], **epoch})
    groups = []
    for band in config["bands"]:
        for stage in ("screen", "full"):
            subset = [j for j in jobs if j["band"] == band and j["stage"] == stage]
            planned = len(candidates) if stage == "screen" else (config["keep_top"] + 1) * len(config["folds"])
            groups.append({"band": band, "stage": stage, "planned": planned,
                           "completed": sum(r["status"] == "completed" for r in subset),
                           "failed": sum(r["status"] == "failed" for r in subset)})
    current = None
    if state.get("current_job") and active:
        band, stage, cfg_id, _, fold = state["current_job"].split()
        log = folder / band.lower() / stage / cfg_id / f"fold{fold}.log"
        matches = list(EPOCH.finditer(log_tail(log)))
        latest = matches[-1] if matches else None
        current = {"band": band, "stage": stage, "candidate": cfg_id, "fold": int(fold),
                   "epoch": int(latest[1]) if latest else None,
                   "max_epochs": config[stage]["epochs"],
                   "latest_logged_val_auc": float(latest[2]) if latest else None,
                   "latest_logged_val_ap": float(latest[3]) if latest else None,
                   "seconds_since_log_activity": max(0, now - log.stat().st_mtime) if log.exists() else None,
                   "elapsed_seconds": max(0, now - state.get("job_started_at", now)),
                   "settings": candidates[cfg_id], "log": str(log.relative_to(folder))}
    leaders = []
    for band in config["bands"]:
        for stage in ("screen", "full"):
            for cfg_id in candidates:
                rows = [j for j in jobs if j["band"] == band and j["stage"] == stage and
                        j["candidate"] == cfg_id and j["status"] == "completed"]
                expected = 1 if stage == "screen" else len(config["folds"])
                if len(rows) != expected:
                    continue  # No ranking of incomplete full-stage configurations.
                aucs, aps = [r["val_roc_auc"] for r in rows], [r["val_ap"] for r in rows]
                leaders.append({"band": band, "stage": stage, "candidate": cfg_id,
                                "n_folds": len(rows), "val_roc_auc": statistics.mean(aucs),
                                "val_roc_auc_fold_sd": statistics.stdev(aucs) if len(rows)>1 else 0,
                                "val_ap": statistics.mean(aps), "val_ap_fold_sd": statistics.stdev(aps) if len(rows)>1 else 0,
                                "hidden_dim": candidates[cfg_id].get("model.hidden_dim", manifest["base_config"]["model"]["hidden_dim"]),
                                "learning_rate": candidates[cfg_id].get("training.learning_rate", manifest["base_config"]["training"]["learning_rate"])})
    leaders.sort(key=lambda r: (config["bands"].index(r["band"]), r["stage"],
        -math.floor(r["val_roc_auc"] / config["auc_bin_width"]), -r["val_ap"], r["hidden_dim"], r["learning_rate"], r["candidate"]))
    starts = [p.stat().st_mtime for p in folder.glob("*/*/cfg*/fold*.yaml")]
    end = now if active else max([state.get("updated_at", now)] + [j["event_timestamp"] for j in jobs])
    snap = {"generated_at": stamp(now), "phase": phase, "process_active": active,
            "started_at": stamp(min(starts)) if starts else stamp(state.get("started_at")),
            "wall_elapsed_seconds": max(0, end-min(starts)) if starts else max(0, end-state.get("started_at", end)),
            "session_elapsed_seconds": max(0, now-state.get("started_at", now)),
            "completed": sum(g["completed"] for g in groups), "failed": sum(g["failed"] for g in groups),
            "planned": sum(g["planned"] for g in groups), "groups": groups, "current": current,
            "leaders": leaders, "smoke": config["smoke"], "test_evaluated": False}
    return snap, manifest, jobs, histories


def summary(snap, jobs):
    lines = ["HGCN AIM 1 SWEEP STATUS" + (" [SMOKE TEST]" if snap["smoke"] else ""),
             f"Updated: {snap['generated_at']}",
             f"State: {snap['phase']} | training active: {'yes' if snap['process_active'] else 'no'}",
             f"Saved jobs: {snap['completed']}/{snap['planned']} ({100*snap['completed']/snap['planned']:.1f}% of jobs, not runtime) | Failed: {snap['failed']}",
             f"Wall span since first job: {duration(snap['wall_elapsed_seconds'])} (includes pauses)"]
    for group in snap["groups"]:
        lines.append(f"{group['band']} {group['stage']}: {group['completed']}/{group['planned']} saved, {group['failed']} failed")
    current = snap["current"]
    if current:
        epoch = f"{current['epoch']}/{current['max_epochs']}" if current["epoch"] else f"initializing / max {current['max_epochs']}"
        lines.append(f"Now: {current['band']} {current['stage']} {current['candidate']} fold {current['fold']} | last logged epoch {epoch} | running {duration(current['elapsed_seconds'])}")
        if current["epoch"]:
            lines.append(f"Latest logged validation: ROC-AUC {current['latest_logged_val_auc']:.4f}, AP {current['latest_logged_val_ap']:.4f}")
        age = current["seconds_since_log_activity"]
        if age is not None:
            lines.append(f"Current job log last changed {int(age)}s ago (epochs logged at 1 and every 25)")
        same = [j['training_seconds'] for j in jobs if j['status']=='completed' and j['band']==current['band'] and j['stage']==current['stage']]
        if same:
            lines.append(f"Completed {current['band']} {current['stage']} jobs: median training time {duration(statistics.median(same))}; costs vary by configuration")
    for band in dict.fromkeys(g["band"] for g in snap["groups"]):
        full = [r for r in snap["leaders"] if r["band"]==band and r["stage"]=="full"]
        screen = [r for r in snap["leaders"] if r["band"]==band and r["stage"]=="screen"]
        if full or screen:
            row = (full or screen)[0]
            scope = f"full ({row['n_folds']} folds)" if full else "screen (fold 1, provisional)"
            lines.append(f"{band} leader - {scope}: {row['candidate']} | validation ROC-AUC {row['val_roc_auc']:.4f}, AP {row['val_ap']:.4f}")
    lines.append("Test scores: NOT evaluated. These are validation results.")
    if snap["phase"] != "completed":
        lines.append("Overall ETA: uncertain; full-stage/model costs differ. Job percentage is not elapsed-time percentage.")
    return "\n".join(lines) + "\n"


def markdown(snap, manifest, jobs):
    cfg, base, shared = manifest["sweep"], manifest["base_config"], manifest["shared_config"]
    lines = ["# HGCN Aim 1 sweep - validation report", "", f"Generated: {snap['generated_at']}", "",
             "> Interim validation results, not final held-out test results. "
             + ("This is a tiny integration test, not a research experiment." if snap["smoke"] else "The existing test partitions had been viewed before this follow-up sweep."),
             "", "## Progress", "", "```text", summary(snap,jobs).rstrip(), "```", "", "## Protocol", "",
             f"- Data: {shared['data']['expected_recordings']} recordings / {shared['data']['expected_subjects']} patients; {shared['data']['n_rois']} AAL regions.",
             f"- Bands: {', '.join(cfg['bands'])}. Binary graphs retain {shared['data']['top_k_edges']} unique edges per recording; diagonal is zero.",
             f"- Frozen subject folds: {', '.join(map(str,cfg['folds']))}; all visits stay with their patient. Training and validation include VCI and MCI.",
             f"- Edge holdouts: validation {shared['edges']['val_prop']:.0%}, test {shared['edges']['test_prop']:.0%}; held-out positives are excluded from encoder inputs. Fixed equal-count validation/test non-edges.",
             f"- HGCN: {base['model']['intrinsic_dim']} intrinsic dimensions ({base['model']['intrinsic_dim']+1} stored coordinates), curvature {base['model']['curvature']}; training seed {cfg['training_seed']}, search seed {cfg['random_seed']}.",
             f"- Screening: baseline plus {cfg['n_random']} random configurations, fold {cfg['screen']['fold']}, at most {cfg['screen']['epochs']} epochs; minimum {cfg['screen']['min_epochs']}, patience {cfg['screen']['patience']}.",
             f"- Full stage: best {cfg['keep_top']} random candidates plus baseline, {len(cfg['folds'])} folds; at most {cfg['full']['epochs']} epochs, minimum {cfg['full']['min_epochs']}, patience {cfg['full']['patience']}.",
             "- Checkpoint selection: mean of validation graph ROC-AUC and AP. Validation scores are recording-weighted means.",
             f"- Candidate ranking: fixed ROC-AUC bins of width {cfg['auc_bin_width']}, then higher AP, smaller hidden width, lower learning rate; matches Yash's actual ranking rule.",
             "- Full-stage rankings require every configured fold to finish successfully. Screening and full-stage scores are shown separately.",
             "- Test edges are not scored by the sweep. High validation scores during tuning are not unbiased estimates of generalization.",
             "", "## Search space", "", "| Parameter | Options |", "|---|---|"]
    for key, options in cfg["space"].items():
        lines.append(f"| `{key}` | {', '.join(str(v) for v in options)} |")
    lines += ["", "## Validation leaderboards", ""]
    for band in cfg["bands"]:
        for stage in ("screen", "full"):
            rows = [r for r in snap["leaders"] if r["band"]==band and r["stage"]==stage]
            lines += [f"### {band} - {stage}", ""]
            if not rows:
                lines += ["No complete configurations yet.", ""]
                continue
            lines += ["Top 10 by the frozen ranking rule. Fold SD is descriptive variation, not a confidence interval.", "",
                      "| Configuration | Folds | Validation ROC-AUC | Fold SD | Validation AP | Fold SD |", "|---|---:|---:|---:|---:|---:|"]
            for row in rows[:10]:
                lines.append(f"| {row['candidate']} | {row['n_folds']} | {row['val_roc_auc']:.6f} | {row['val_roc_auc_fold_sd']:.6f} | {row['val_ap']:.6f} | {row['val_ap_fold_sd']:.6f} |")
            baseline = next((r for r in rows if r["candidate"]=="cfg000"), None)
            if baseline:
                lines += ["", f"Baseline cfg000: validation ROC-AUC {baseline['val_roc_auc']:.6f}; AP {baseline['val_ap']:.6f}."]
            lines += [""]
    failed = [j for j in jobs if j["status"]=="failed"]
    lines += ["## Failures", ""]
    if not failed:
        lines.append("No failed jobs recorded.")
    else:
        lines += ["| Band | Stage | Configuration | Fold | Log |", "|---|---|---|---:|---|"]
        for job in failed:
            lines.append(f"| {job['band']} | {job['stage']} | {job['candidate']} | {job['fold']} | `../{job['artifact_dir']}.log` |")
    lines += ["", "## Reproducibility and files", "",
              "- `../manifest.json`: all sampled settings, frozen study choices, source/data SHA-256 fingerprints and dependency versions.",
              "- `candidates.csv`: the complete candidate list and hyperparameters, including candidates not yet trained.",
              "- `runs.csv`: completed/failed folds, hyperparameters, parameter counts, selected epochs, validation metrics, training durations and artifact paths.",
              "- `epoch_history.csv`: combined per-epoch training/validation histories of completed folds. The active fold's latest logged epoch is in `status.txt`.",
              "- `leaderboard.csv`: screening scores and complete-fold full-stage means, with fold SD.",
              "- `events.jsonl`: observed/reconstructed completion and failure events. Artifact timestamps are retained; earlier events may be backfilled when reporting starts.",
              "- `snapshot.json` / `status.txt`: current progress suitable for sharing in chat; no patient identifiers or individual predictions.",
              "- Original per-fold `checkpoint.pt`, `history.csv`, `metrics.json`, configuration YAML and logs remain in the run directories.",
              "- Per-band `../alpha/selection.json` and `../theta/selection.json` hold the official selected checkpoint paths once each band's full stage finishes.",
              "", "## Interpretation limits", "",
              "- One training seed; larger configurations and negative sampling ratios have different computational costs.",
              "- Joint model selection across the outer folds follows the existing Aim 1 comparison, not nested CV. Keep current Aim 2 baseline encoders; tuned Aim 2 encoders need selection excluding each evaluation patient's fold.",
              "- These exports contain aggregate experiment metrics only. Patient-level data are not exported.", ""]
    return "\n".join(lines)


@contextlib.contextmanager
def lock_file(path):
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another monitor/report process holds {path.name}") from None
        yield


def export(folder, snap, manifest, jobs, histories):
    out = folder / "report"
    out.mkdir(exist_ok=True)
    with lock_file(out / "export.lock"):
        atomic(out / "status.txt", summary(snap, jobs))
        atomic(out / "snapshot.json", json.dumps(snap, indent=2, allow_nan=False)+"\n")
        atomic(out / "report.md", markdown(snap,manifest,jobs))
        columns = ["band","stage","candidate","fold","status","training_seed","n_parameters","best_epoch","epochs_run",
                   "val_roc_auc","val_ap","val_loss","selection_score","training_seconds","constraint_max_error","test_evaluated","artifact_dir","completed_at"] + PARAMS
        atomic(out / "runs.csv", csv_text(jobs,columns))
        candidates = [{"candidate": c["id"], "baseline":c["id"]=="cfg000", **c["settings"]} for c in manifest["candidates"]]
        atomic(out / "candidates.csv", csv_text(candidates,["candidate","baseline"]+list(manifest["sweep"]["space"])))
        columns = ["band","stage","candidate","fold","training_seed","epoch","train_loss","val_loss","val_roc_auc","val_ap","selection_score"]
        atomic(out / "epoch_history.csv", csv_text(histories,columns))
        columns = ["band","stage","candidate","n_folds","val_roc_auc","val_roc_auc_fold_sd","val_ap","val_ap_fold_sd","hidden_dim","learning_rate"]
        atomic(out / "leaderboard.csv", csv_text(snap["leaders"], columns))
        events = out / "events.jsonl"
        previous = events.read_text() if events.exists() else ""
        seen = {json.loads(line)["event_id"] for line in previous.splitlines() if line.strip()}
        new = [j for j in jobs if j["event_id"] not in seen]
        additions = []
        for job in sorted(new,key=lambda r:r["event_timestamp"]):
            event = {k:job[k] for k in ["event_id","band","stage","candidate","fold","status","event_timestamp","artifact_dir"]}
            event["observed_at"] = snap["generated_at"]
            event["timestamp_source"] = "saved_artifact_mtime"
            additions.append(json.dumps(event)+"\n")
        atomic(events, previous+"".join(additions))
        provenance = {"generated_at":snap["generated_at"],
                      "reporter_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      "training_manifest_sha256":hashlib.sha256((folder/"manifest.json").read_bytes()).hexdigest(),
                      "patient_level_data_exported":False,"test_evaluated":False}
        atomic(out/"report_provenance.json",json.dumps(provenance,indent=2)+"\n")
    return out


def watch(args):
    out = args.run_dir / "report"
    out.mkdir(exist_ok=True)
    with lock_file(out / "monitor.lock"):
        atomic(out / "monitor_pid.txt", str(os.getpid())+"\n")
        while True:
            snap,manifest,jobs,histories = collect(args.run_dir)
            try:
                export(args.run_dir,snap,manifest,jobs,histories)
            except RuntimeError as exc:
                print(f"Report refresh deferred: {exc}",flush=True)
            print(summary(snap,jobs),flush=True)
            if not snap["process_active"] and snap["phase"] != "starting":
                break
            time.sleep(args.interval)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command",choices=["status","watch","report","start"])
    parser.add_argument("--run-dir",type=Path,default=DEFAULT)
    parser.add_argument("--interval",type=float,default=30,help="Seconds between live refreshes; default 30")
    args=parser.parse_args()
    args.run_dir=args.run_dir.resolve()
    if not args.run_dir.is_relative_to(HERE / "results"):
        parser.error("Run directory must be under ignored HGCN/results/")
    if args.interval<1 or not math.isfinite(args.interval):
        parser.error("Interval must be at least one second")
    if not (args.run_dir/"manifest.json").is_file():
        parser.error("No sweep manifest found; start training first or specify an existing --run-dir")
    if args.command=="start":
        out=args.run_dir/"report"
        out.mkdir(exist_ok=True)
        if locked(out/"monitor.lock"):
            print("Report monitor is already running.")
            return
        command=[sys.executable,"-u",str(Path(__file__).resolve()),"watch","--run-dir",str(args.run_dir),"--interval",str(args.interval)]
        with (out/"monitor.log").open("a") as log:
            child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        time.sleep(.5)
        if child.poll() not in (None,0):
            raise RuntimeError(f"Monitor failed to start; read {out/'monitor.log'}")
        print(f"Detached report monitor PID {child.pid}. Updates every {args.interval:g}s: {out/'status.txt'}")
    elif args.command=="watch":
        watch(args)
    else:
        snap,manifest,jobs,histories=collect(args.run_dir)
        print(summary(snap,jobs),end="")
        if args.command=="report":
            print(f"Report exports: {export(args.run_dir,snap,manifest,jobs,histories)}")


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Monitoring stopped. Training continues independently.")
