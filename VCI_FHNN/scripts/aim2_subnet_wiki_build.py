"""Rebuild the wiki page results-aim2-subnetworks.md from its template and the summary files (aggregates only).

Reads results/aim2[/theta]/{,subnet_means/,subnet_regions/}aim2_fhnn_summary_<task>.csv and fills the
{{<band> <task>}} slots of scripts/wiki_templates/results-aim2-subnetworks.md. Edit the notes in the template,
never in the wiki page: a rebuild overwrites the page.

Usage:  python -X utf8 scripts/aim2_subnet_wiki_build.py [--page P] [--dry-run]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results" / "aim2"
PAGE = ROOT / "deep_learning_wiki" / "wiki" / "results" / "results-aim2-subnetworks.md"
FS = {"all": "90 ROIs (reference)", "subnet_means": "subnetwork means", "subnet_regions": "subnetwork regions (52 ROIs)"}


def table(band: str, task: str) -> str:
    base = RES / ("theta" if band == "theta" else "")
    rows = []
    for f, name in FS.items():
        d = pd.read_csv((base if f == "all" else base / f) / f"aim2_fhnn_summary_{task}.csv")
        for _, r in d[d.model.str.startswith("M")].iterrows():
            row = [name, r.model + (" (primary)" if r.model == "M3" else ""),
                   f"{r.balanced_accuracy:.3f} [{r.ba_ci_lo:.2f}, {r.ba_ci_hi:.2f}]",
                   f"{r.auc:.3f} [{r.auc_ci_lo:.2f}, {r.auc_ci_hi:.2f}]",
                   f"{r.sensitivity:.2f}", f"{r.specificity:.2f}", f"{r.perm_p:.3f}", f"{r.holm_p:.3f}"]
            if task == "moca6m":
                row += [f"{r.mae:.2f}", f"{r.r2:.2f}", f"{r.spearman:.2f}", f"{r.perm_p_mae:.3f}"]
            rows.append(row)
    head = ["Features", "Model", "BA [95% CI]", "AUC [95% CI]", "Sens", "Spec", "Perm. p", "Holm p"]
    if task == "moca6m":
        head += ["MAE", "R²", "Spearman", "Perm. p (MAE)"]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--page", type=Path, default=PAGE)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    text = (HERE / "wiki_templates" / "results-aim2-subnetworks.md").read_text(encoding="utf-8")
    text = re.sub(r"\{\{(alpha|theta) (current|moca6m)\}\}", lambda m: table(m.group(1), m.group(2)), text)
    if "{{" in text:
        sys.exit("unfilled slot in the template")
    if a.dry_run:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text, end="")
    else:
        a.page.write_text(text, encoding="utf-8", newline="\n")
        print(f"Wrote {a.page}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
