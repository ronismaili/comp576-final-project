"""File contracts for the three Aim 2 estimates used by the one-click runner."""

import csv
from pathlib import Path


MODELS = {"M1", "M2", "M3", "M4"}
SOURCES = {"protocol": "aim2_fhnn_predictions_{task}.csv",
           "nested": "tune/{task}_nested_predictions.csv",
           "grid_best": "tune/{task}_best_predictions.csv"}


def models_for(estimate: str, task: str) -> set[str]:
    if estimate == "protocol" and task == "moca6m":
        return MODELS | {"ref_linreg_1m_moca", "ref_carry_forward_1m_class"}
    return MODELS


def estimate_complete(summary: Path, predictions: Path, estimate: str, task: str) -> bool:
    """Tuning writes after each model. Both files must cover the finished model set."""
    expected = models_for(estimate, task)
    try:
        with summary.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if {r["model"] for r in rows} != expected or len(rows) != len(expected):
            return False
        with predictions.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or ())
            # The metrics script derives the carry-forward reference from labels.csv.
            predicted = expected - {"ref_carry_forward_1m_class"}
            required = {prefix + m for m in predicted for prefix in ("pred_", "pred_class_", "score_")}
            if not required.issubset(fields):
                return False
            keys = [r["subject_key"] for r in reader]
        return bool(keys) and len(set(keys)) == len(keys) and all(
            r["task"] == task and int(r["n"]) == len(keys) for r in rows)
    except (OSError, csv.Error, KeyError, ValueError, TypeError):
        return False


def metrics_complete(directory: Path, task: str) -> bool:
    output = directory / f"aim2_threshold_metrics_{task}.csv"
    try:
        stamp = output.stat().st_mtime_ns
        if any((directory / pattern.format(task=task)).stat().st_mtime_ns > stamp for pattern in SOURCES.values()):
            return False
        expected = {(est, model) for est in SOURCES for model in models_for(est, task)}
        with output.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return (len(rows) == len(expected) and {(r["estimate"], r["model"]) for r in rows} == expected
                and all(r["task"] == task and r["auc"] and r["accuracy"] and r["balanced_accuracy"]
                        and (task != "moca6m" or r["impairment_accuracy"]) for r in rows))
    except (OSError, csv.Error, KeyError, ValueError):
        return False
