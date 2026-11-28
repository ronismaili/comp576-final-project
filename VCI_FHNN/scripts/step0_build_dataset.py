"""Step 0: build the FHNN dataset from the raw PLV MAT files.

Replaces fhnn_vci_public/step1 (which read a 29-file subset with a global threshold).
Primary band = alpha (config data.band_index = 2). Alternatives: --band Theta, Delta, Beta, Gamma.

Input   data/PLV mats/{VCI,MCI}/<site>/[ses-0N/]*.mat   (path from config/study_config.yaml)
        data/labels/labels.csv  (optional; made by the data owner, never committed)
Output  data/interim/plv_<band>.npy      (R, 90, 90) float64, diagonal 0, symmetric (band in lower case)
        data/interim/adj_top5_<band>.npy  (R, 90, 90) uint8, exactly top_k_edges per recording
        data/interim/manifest.csv     one row per recording (row index = array index)
        data/interim/splits.csv       one row per subject: fold 1..K + val_for_fold_k flags
        data/interim/roi_labels.txt   the 90 AAL region names (same order as the arrays)
        data/interim/thresholds_<band>.csv  the per-recording k-th weight used as the threshold
        data/interim/step0_summary_<band>.json  aggregate counts only
        (manifest, splits and roi_labels do not depend on the band)

Usage (from anywhere; paths resolve from this file):
    python scripts/step0_build_dataset.py
    python scripts/step0_build_dataset.py --plv-root "<path to>/PLV mats"
    python scripts/step0_build_dataset.py --band Theta     # an alternative band (overrides band_index)
    python scripts/step0_build_dataset.py --write-target   # also fills aim2.target in study_config.yaml

The clinical CSV in PLV mats/VCI is never opened. Labels come only from data/labels/labels.csv
with columns: subject_key, and either moca_1m (score) or moca_class (normal/mild/severe).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.io import loadmat
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]          # .../VCI_FHNN
CONFIG = ROOT / "config" / "study_config.yaml"
OUT = ROOT / "data" / "interim"
LABELS = ROOT / "data" / "labels" / "labels.csv"

VISIT_MONTH = {1: 1, 2: 6, 3: 12, 4: 24}            # ses-01..04
BAND_INDEX = {"Delta": 0, "Theta": 1, "Alpha": 2, "Beta": 3, "Gamma": 4}   # order in the MAT files
ID_RE = re.compile(r"^(vci|vc|mci)(\d+)_", re.IGNORECASE)
SES_RE = re.compile(r"ses-(\d+)")
RUN_RE = re.compile(r"run-(\d+)", re.IGNORECASE)


# ----------------------------------------------------------------------------- files
def find_recordings(plv_root: Path) -> pd.DataFrame:
    """List every .mat under PLV mats and parse cohort, site, subject, session, run."""
    rows = []
    for f in sorted(plv_root.rglob("*.mat")):
        rel = f.relative_to(plv_root)
        parts = rel.parts
        cohort, site = parts[0], parts[1]
        if cohort not in ("VCI", "MCI"):
            raise ValueError(f"Unexpected top-level folder: {rel}")
        m = ID_RE.match(f.name)
        if m is None:
            raise ValueError(f"Cannot parse subject ID from {rel}")
        number = m.group(2)
        if cohort == "VCI":
            ses = SES_RE.search(parts[2]) if len(parts) == 4 else None
            if ses is None:
                raise ValueError(f"VCI file outside a ses-0N folder: {rel}")
            session = int(ses.group(1))
        else:
            session = 1                                  # MCI: one recording per subject
        run = RUN_RE.search(f.name)
        rows.append({
            "file": rel.as_posix(),
            "subject_key": f"{cohort}_{site}_{number}",
            "cohort": cohort,
            "site": site,
            "session": session,
            "visit_month": VISIT_MONTH.get(session) if cohort == "VCI" else np.nan,
            "run": int(run.group(1)) if run else np.nan,
        })
    df = pd.DataFrame(rows)
    dup = df.duplicated(["subject_key", "session"], keep=False)
    if dup.any():
        raise ValueError(f"{dup.sum()} recordings share a subject and session:\n{df[dup]}")
    # VCI first, then MCI; within that by site, subject, session (stable, readable order)
    df = df.sort_values(["cohort", "site", "subject_key", "session"],
                        key=lambda s: s.map({"VCI": 0, "MCI": 1}) if s.name == "cohort" else s)
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------- MAT
def load_band(path: Path, band_name: str, band_index: int):
    """Return (plv_rms, roi_labels, band_edges) for one band of one MAT file."""
    m = loadmat(path)
    band = m["band"]                                     # struct array, shape (5, 1)
    names = [str(np.squeeze(band[i, 0]["name"])) for i in range(band.shape[0])]
    if band_name not in names:
        raise ValueError(f"{path.name}: band '{band_name}' not in {names}")
    i = names.index(band_name)
    if i != band_index:
        raise ValueError(f"{path.name}: '{band_name}' is at index {i}, config says {band_index}")
    entry = band[i, 0]
    plv = np.asarray(entry["plv_rms"], dtype=np.float64)
    labels = [str(np.squeeze(x)) for x in np.ravel(entry["label"])]
    edges = np.ravel(entry["edges"]).astype(float).tolist()
    return plv, labels, edges


def clean_matrix(plv: np.ndarray, n_rois: int) -> tuple[np.ndarray, float]:
    """Zero the diagonal, check no off-diagonal NaN/inf, symmetrise. Returns (matrix, max asymmetry)."""
    if plv.shape != (n_rois, n_rois):
        raise ValueError(f"Expected {n_rois}x{n_rois}, got {plv.shape}")
    x = plv.copy()
    np.fill_diagonal(x, 0.0)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite value off the diagonal")
    asym = float(np.abs(x - x.T).max())
    x = 0.5 * (x + x.T)
    return x, asym


def top_k_adjacency(x: np.ndarray, k: int) -> np.ndarray:
    """Binary symmetric adjacency keeping the k strongest upper-triangle edges."""
    n = x.shape[0]
    iu = np.triu_indices(n, 1)
    w = x[iu]
    keep = np.argsort(-w, kind="stable")[:k]
    a = np.zeros((n, n), dtype=np.uint8)
    a[iu[0][keep], iu[1][keep]] = 1
    a = a | a.T
    assert int(np.triu(a, 1).sum()) == k
    return a


# ----------------------------------------------------------------------------- labels
def moca_to_class(score: float) -> str | float:
    if pd.isna(score):
        return np.nan
    if score >= 26:
        return "normal"
    if score >= 19:
        return "mild"
    return "severe"


def load_labels() -> pd.DataFrame | None:
    """Read data/labels/labels.csv if the data owner has made it. Never reads the clinical CSV."""
    if not LABELS.exists():
        return None
    lab = pd.read_csv(LABELS)
    if "subject_key" not in lab:
        raise ValueError("labels.csv needs a subject_key column (e.g. VCI_JHU_XXX)")
    if "moca_class" not in lab:
        if "moca_1m" not in lab:
            raise ValueError("labels.csv needs moca_class or moca_1m")
        lab["moca_class"] = lab["moca_1m"].map(moca_to_class)
    return lab[["subject_key", "moca_class"]]


def decide_target(counts: dict, min_per_class: int = 10) -> str:
    three = all(counts.get(c, 0) >= min_per_class for c in ("normal", "mild", "severe"))
    return "3class" if three else "binary_normal_vs_impaired"


# ----------------------------------------------------------------------------- splits
def make_splits(subjects: pd.DataFrame, n_folds: int, val_frac: float, seed: int) -> pd.DataFrame:
    """Subject-level stratified K folds, plus early-stopping validation subjects inside each training fold."""
    s = subjects.copy()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    s["fold"] = 0
    for k, (_, test_idx) in enumerate(skf.split(s, s["stratum"]), start=1):
        s.loc[s.index[test_idx], "fold"] = k
    for k in range(1, n_folds + 1):
        train = s[s["fold"] != k]
        try:
            _, val = train_test_split(train, test_size=val_frac, random_state=seed + k,
                                      stratify=train["stratum"])
        except ValueError:                             # a stratum too small: fall back to cohort x site
            _, val = train_test_split(train, test_size=val_frac, random_state=seed + k,
                                      stratify=train["cohort"] + "_" + train["site"])
        s[f"val_for_fold_{k}"] = s.index.isin(val.index).astype(int)
    return s


def counts(series: pd.Series) -> dict:
    """pd.Series of counts (plain or MultiIndex) -> JSON-safe {"A_B": n}."""
    return {"_".join(map(str, k)) if isinstance(k, tuple) else str(k): int(v) for k, v in series.items()}


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--plv-root", type=Path, default=None, help="override data.plv_root")
    ap.add_argument("--band", choices=list(BAND_INDEX), default=None,
                    help="override data.band_index with a band name (alternatives)")
    ap.add_argument("--write-target", action="store_true",
                    help="write the Aim 2 target decision into study_config.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dc, sc = cfg["data"], cfg["splits"]
    plv_root = args.plv_root or (ROOT / dc["plv_root"])
    plv_root = plv_root.resolve()
    if not plv_root.is_dir():
        sys.exit(f"PLV folder not found: {plv_root}")
    if args.band:
        dc["band_index"] = BAND_INDEX[args.band]
    band_name = {v: b for b, v in BAND_INDEX.items()}[dc["band_index"]]
    tag = band_name.lower()
    n_rois, k = int(dc["n_rois"]), int(dc["top_k_edges"])
    print(f"PLV root : {plv_root}")
    print(f"Band     : {band_name} (index {dc['band_index']}), top {k} edges per recording")

    # 1. recordings
    man = find_recordings(plv_root)
    print(f"Found {len(man)} recordings, {man.subject_key.nunique()} subjects")

    # 2. load, clean, threshold
    R = len(man)
    plv = np.zeros((R, n_rois, n_rois))
    adj = np.zeros((R, n_rois, n_rois), dtype=np.uint8)
    roi_labels, band_edges, asym, kth = None, None, [], []
    for r, row in man.iterrows():
        x, labels, edges = load_band(plv_root / row.file, band_name, dc["band_index"])
        if roi_labels is None:
            roi_labels, band_edges = labels, edges
        elif labels != roi_labels:
            raise ValueError(f"ROI labels differ in {row.file}")
        x, a = clean_matrix(x, n_rois)
        asym.append(a)
        plv[r] = x
        adj[r] = top_k_adjacency(x, k)
        kth.append(float(np.sort(x[np.triu_indices(n_rois, 1)])[::-1][k - 1]))
        if (r + 1) % 50 == 0 or r + 1 == R:
            print(f"  loaded {r + 1}/{R}")
    man.insert(0, "row", np.arange(R))
    man["n_edges"] = k
    thresholds = pd.DataFrame({"row": np.arange(R), "kth_weight": kth})   # per-recording threshold (band-specific)

    # 3. subjects, labels, strata
    subj = (man.groupby("subject_key")
               .agg(cohort=("cohort", "first"), site=("site", "first"),
                    n_recordings=("row", "size"),
                    has_visit1=("session", lambda s: int((s == 1).any())))
               .reset_index())
    labels = load_labels()
    if labels is not None:
        subj = subj.merge(labels, on="subject_key", how="left")
        unknown = set(labels.subject_key) - set(subj.subject_key)
        if unknown:
            print(f"WARNING: {len(unknown)} labels.csv keys match no recording")
    else:
        subj["moca_class"] = np.nan
    lab_ok = (subj.cohort == "VCI") & (subj.has_visit1 == 1) & subj.moca_class.notna()
    subj["in_aim2"] = lab_ok.astype(int)
    subj["stratum"] = subj.cohort + "_" + subj.site + "_" + subj.moca_class.where(lab_ok, "unlabelled")

    # 4. folds
    subj = make_splits(subj, int(sc["n_folds"]), float(sc["val_fraction_of_train_subjects"]), int(sc["seed"]))
    man = man.merge(subj[["subject_key", "fold"]], on="subject_key", how="left")

    # 5. checks against the config
    n_subj = man.subject_key.nunique()
    if R != dc["expected_recordings"] or n_subj != dc["expected_subjects"]:
        # stop before writing: manifest.csv and splits.csv are shared by all bands
        sys.exit(f"ERROR: expected {dc['expected_recordings']} recordings / {dc['expected_subjects']} subjects, "
                 f"got {R} / {n_subj}. Nothing written. Check the data, or change data.expected_* in the config.")

    # 6. target decision (aggregate counts only)
    class_counts = subj.loc[lab_ok, "moca_class"].value_counts().to_dict()
    target = decide_target(class_counts) if lab_ok.any() else "TBD (no labels.csv yet)"

    # 7. write
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"plv_{tag}.npy", plv)
    np.save(OUT / f"adj_top5_{tag}.npy", adj)
    thresholds.to_csv(OUT / f"thresholds_{tag}.csv", index=False)
    man.to_csv(OUT / "manifest.csv", index=False)                # band-independent
    cols = ["subject_key", "cohort", "site", "n_recordings", "has_visit1", "in_aim2", "stratum", "fold"] + \
           [f"val_for_fold_{f}" for f in range(1, int(sc["n_folds"]) + 1)]
    subj[cols].to_csv(OUT / "splits.csv", index=False)
    (OUT / "roi_labels.txt").write_text("\n".join(roi_labels) + "\n", encoding="utf-8")

    summary = {
        "plv_root": str(plv_root),
        "band": band_name, "band_edges_hz": band_edges, "top_k_edges": k,
        "n_recordings": R, "n_subjects": int(n_subj),
        "recordings_by_cohort_site": counts(man.groupby(["cohort", "site"]).size()),
        "subjects_by_cohort_site": counts(subj.groupby(["cohort", "site"]).size()),
        "vci_recordings_by_visit_month": {f"{int(m)}m": int(n) for m, n in
                                          man[man.cohort == "VCI"].visit_month.value_counts().sort_index().items()},
        "vci_subjects_without_visit1": int(((subj.cohort == "VCI") & (subj.has_visit1 == 0)).sum()),
        "max_asymmetry_before_symmetrising": float(max(asym)),
        "subjects_per_fold": counts(subj.fold.value_counts().sort_index()),
        "recordings_per_fold": counts(man.fold.value_counts().sort_index()),
        "labels_file_present": labels is not None,
        "aim2_labelled_subjects": int(lab_ok.sum()),
        "aim2_class_counts": {str(c): int(n) for c, n in class_counts.items()},
        "aim2_target": target,
        "split_seed": int(sc["seed"]),
    }
    (OUT / f"step0_summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.write_target and lab_ok.any():
        text = args.config.read_text(encoding="utf-8")
        new = re.sub(r"(\n  target: )TBD", rf"\g<1>{target}", text, count=1)
        args.config.write_text(new, encoding="utf-8")
        print(f"Wrote aim2.target = {target} to {args.config.name}")

    print(json.dumps({k: summary[k] for k in summary if k != "plv_root"}, indent=2))
    print(f"Outputs in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
