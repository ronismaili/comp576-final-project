"""Rebuild the wiki page results-aim2-explore.md from its template and the explore summary files (aggregates only).

Reads results/aim2/explore/explore_summary_<task>[_new|_extra].csv and fills these slots of
scripts/wiki_templates/results-aim2-explore.md:
  {{<task>}}, {{<task>_new}}, {{<task>_extra}}   one table for each family, rows sorted by balanced accuracy
  {{types_<task>}}                               one row for each model type (estimator): its best feature set,
                                                 by MAE for the regression tasks and by BA for `current`
<task> is current, current_reg or moca6m. Family "extra" has regression models only (no `current` file).

maxT p (all) = family-wise p over the models of ALL families of a task. The families use the same permutation seeds
(20000 + i, within-site shuffles of the same labels), so shuffle i is the same label order in every null file;
the best BA over all columns of shuffle i is the null of the best of all models.
When a summary has no permutation columns yet, the p cells say "pending".
Edit the notes in the template, never in the wiki page: a rebuild overwrites the page.

Usage:  python -X utf8 scripts/aim2_explore_wiki_build.py [--page P] [--dry-run]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results" / "aim2" / "explore"
PAGE = ROOT / "deep_learning_wiki" / "wiki" / "results" / "results-aim2-explore.md"
FAMILIES = ("base", "new", "extra")


def _sfx(family: str) -> str:
    return "" if family == "base" else f"_{family}"


def joint_max(task: str) -> pd.Series | None:
    """Best null BA over the models of all families that have a summary, for each shuffle (None if a null is missing)."""
    fams = [f for f in FAMILIES if (RES / f"explore_summary_{task}{_sfx(f)}.csv").exists()]
    files = [RES / f"explore_perm_null_{task}{_sfx(f)}.csv" for f in fams]
    if not files or not all(p.exists() for p in files):
        return None
    nulls = [pd.read_csv(p) for p in files]
    if len({len(n) for n in nulls}) != 1:
        sys.exit(f"{task}: the null files have different numbers of shuffles: {[len(n) for n in nulls]}")
    return pd.concat(nulls, axis=1).max(1)


def load(task: str, family: str | None = None) -> pd.DataFrame | None:
    """Summary rows of one family (or of all families) with family and maxT_all_p columns."""
    fams = FAMILIES if family is None else (family,)
    parts = []
    for f in fams:
        p = RES / f"explore_summary_{task}{_sfx(f)}.csv"
        if p.exists():
            d = pd.read_csv(p)
            d["family"] = f
            parts.append(d)
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True)
    jm = joint_max(task)
    d["maxT_all_p"] = float("nan")
    if jm is not None:
        d["maxT_all_p"] = [(1 + (jm >= ba).sum()) / (1 + len(jm)) if not m.startswith("ref_") else float("nan")
                           for m, ba in zip(d.model, d.balanced_accuracy)]
    return d


def _p(r, c):
    return f"{r[c]:.3f}" if c in r and pd.notna(r[c]) else ("—" if r["model"].startswith("ref_") else "pending")


def table(task: str, family: str) -> str:
    d = load(task, family)
    if d is None:
        return "*Not run yet.*"
    d = d.sort_values("balanced_accuracy", ascending=False)
    reg = task != "current"
    head = ["Features", "Model", "BA [95% CI]", "AUC [95% CI]", "Sens", "Spec", "Perm. p", "maxT p (family)",
            "maxT p (all)"]
    if reg:
        head += ["MAE", "R²"]
    rows = []
    for _, r in d.iterrows():
        ref = r.model.startswith("ref_")
        feat = "*Ref: linear regression on the 1-month MoCA*" if ref else f"`{r.features}`"
        row = [feat, "linreg" if ref else f"`{r.estimator}`",
               f"{r.balanced_accuracy:.3f} [{r.ba_ci_lo:.2f}, {r.ba_ci_hi:.2f}]",
               f"{r.auc:.3f} [{r.auc_ci_lo:.2f}, {r.auc_ci_hi:.2f}]",
               f"{r.sensitivity:.2f}", f"{r.specificity:.2f}", _p(r, "perm_p"), _p(r, "maxT_p"), _p(r, "maxT_all_p")]
        if reg:
            row += [f"{r.mae:.2f}", f"{r.r2:.2f}"]
        rows.append(row)
    return _md(head, rows)


def types_table(task: str) -> str:
    """One row for each model type: the best feature set by MAE (regression) or by BA (classification)."""
    d = load(task)
    if d is None:
        return "*Not run yet.*"
    d = d[~d.model.str.startswith("ref_")]
    reg = task != "current"
    key, asc = ("mae", True) if reg else ("balanced_accuracy", False)
    best = d.sort_values(key, ascending=asc).groupby("estimator", sort=False).head(1)
    head = ["Model type", "Family", f"Best features (by {'MAE' if reg else 'BA'})"]
    head += (["MAE", "R²"] if reg else []) + ["BA", "AUC", "Perm. p", "maxT p (all)"]
    rows = []
    for _, r in best.iterrows():
        row = [f"`{r.estimator}`", r.family, f"`{r.features}`"]
        if reg:
            row += [f"{r.mae:.2f}", f"{r.r2:.2f}"]
        row += [f"{r.balanced_accuracy:.3f}", f"{r.auc:.3f}", _p(r, "perm_p"), _p(r, "maxT_all_p")]
        rows.append(row)
    return _md(head, rows)


def _md(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(x) + " |" for x in rows])


def fill(m: re.Match) -> str:
    if m.group(1):
        return types_table(m.group(2))
    return table(m.group(2), (m.group(3) or "_base")[1:])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--page", type=Path, default=PAGE)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    text = (HERE / "wiki_templates" / "results-aim2-explore.md").read_text(encoding="utf-8")
    text = re.sub(r"\{\{(types_)?(current_reg|current|moca6m)(_new|_extra)?\}\}", fill, text)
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
