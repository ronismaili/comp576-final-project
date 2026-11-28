"""Make data/labels/labels.csv (MoCA at 1, 6, 12, 24 months) from the VCI REDCap export. LOCAL ONLY.

The REDCap file is clinical data. This script copies ONLY the MoCA total score of each visit and the
study key; every other column (dates, demographics, acquisition numbers, ...) is dropped. It prints
aggregate counts only. data/labels/ is git-ignored; never copy labels.csv to the wiki, GitHub or a report.

Facts checked on 2026-11-25 (aggregate checks only):
  - long format: one row per subject and visit; `redcap_event_name` = {1m,6m,12m,24m}_visit_arm_1
  - `moca` on a visit's row is that visit's total score (agrees 100% with moca_mild_* = moca < 26 and
    moca_severe_* = moca < 19 at every visit)
  - `VC number` is one study-wide number: it matches the MEG subject numbers of BOTH sites, and the JHU and
    UTH number sets do not overlap; REDCap subjects without MEG are dropped

Usage:
    conda run -n vci-fhnn python scripts/make_labels.py ["<path to JHU VCI REDCap deID.csv>"]
    (default: data/PLV mats/VCI/JHU VCI REDCap deID.csv)
Output:
    data/labels/labels.csv   subject_key (as in manifest.csv), site, moca_1m, moca_6m, moca_12m, moca_24m
Then run step0_build_dataset.py again (folds become stratified by 1-month MoCA class).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "interim" / "manifest.csv"
OUT = ROOT / "data" / "labels" / "labels.csv"
REDCAP = ROOT / "data" / "PLV mats" / "VCI" / "JHU VCI REDCap deID.csv"
VISITS = {"1m_visit_arm_1": "moca_1m", "6m_visit_arm_1": "moca_6m",
          "12m_visit_arm_1": "moca_12m", "24m_visit_arm_1": "moca_24m"}


def moca_class(s: float) -> str | None:
    if pd.isna(s):
        return None
    return "normal" if s >= 26 else "mild" if s >= 19 else "severe"


def main() -> int:
    if len(sys.argv) > 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1]) if len(sys.argv) == 2 else REDCAP
    if not src.exists():
        sys.exit(f"REDCap export not found: {src}")
    red = pd.read_csv(src, usecols=["VC number", "redcap_event_name", "moca"], low_memory=False)
    red = red[red.redcap_event_name.isin(VISITS)].dropna(subset=["VC number"])
    if red.duplicated(["VC number", "redcap_event_name"]).any():
        sys.exit("A subject has two rows for one visit; check the export")
    wide = (red.pivot(index="VC number", columns="redcap_event_name", values="moca")
               .rename(columns=VISITS).reindex(columns=list(VISITS.values())))
    wide.index = wide.index.astype(int)

    man = pd.read_csv(MANIFEST)
    vci = man[man.cohort == "VCI"].drop_duplicates("subject_key")[["subject_key", "site"]]
    vci["number"] = vci.subject_key.str.split("_").str[2].astype(int)
    if vci.number.duplicated().any():
        sys.exit("The same subject number occurs at two sites; VC number alone cannot map them")

    lab = vci.merge(wide, left_on="number", right_index=True, how="left").drop(columns="number")
    lab = lab.sort_values(["site", "subject_key"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lab.to_csv(OUT, index=False)

    # aggregate report only
    print(f"REDCap subjects: {wide.shape[0]}; MEG VCI subjects: {len(vci)}; "
          f"REDCap subjects without MEG (dropped): {len(set(wide.index) - set(vci.subject_key.str.split('_').str[2].astype(int)))}")
    print("MEG VCI subjects with a MoCA score, per visit and site:")
    print(lab.groupby("site")[list(VISITS.values())].count().to_string())
    has_v1 = set(man[(man.cohort == "VCI") & (man.session == 1)].subject_key)
    l1 = lab[lab.subject_key.isin(has_v1)].assign(cls=lambda d: d.moca_1m.map(moca_class)).dropna(subset=["cls"])
    print(f"\nAim 2 set (visit-1 MEG + 1-month MoCA): {len(l1)} subjects. 1-month class counts:")
    print(pd.crosstab(l1.site, l1.cls, margins=True).reindex(columns=["normal", "mild", "severe", "All"], fill_value=0)
          .to_string())
    print(f"\nWrote {OUT} (local only; git-ignored)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
