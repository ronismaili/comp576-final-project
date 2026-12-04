"""Build the wiki pages of the tabular-foundation-model runs (aim2_tfm.py) from their aggregate result files.

Writes deep_learning_wiki/wiki/results/:
  results-aim2-tfm-<model>.md   one page for each model that has at least one summary file
  results-aim2-tfm.md           hub: all TFMs next to the best aim2_explore.py models

Reads results/aim2/explore/explore_summary_<task>[_new|_extra|_tfm_<model>].csv, the matching perm-null files and
explore_run_<task>_tfm_<model>.json (settings). Never reads a predictions file. Aggregate numbers only.

Three family-wise (max-T) p values for each TFM row (the null of shuffle i is the best null BA of a set of models;
all files use the same shuffle seeds 20000 + i, so shuffle i has the same labels everywhere):
  maxT (model)         over the 5 feature sets of this TFM (column maxT_p of the summary)
  maxT (all)           over ALL models of the task: aim2_explore.py families base/new/extra and every TFM that ran
  maxT (brain-only)    the same, without the `resid` models (they use the 1-month MoCA as an input, moca6m only)
Only null files with the same number of shuffles join (200). The p values test BA, not MAE.

Edit the notes in MODEL_NOTES / HUB_NOTES, never in the pages: a rebuild overwrites them.
Usage:  python -X utf8 scripts/aim2_tfm_wiki_build.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results" / "aim2" / "explore"
WIKI = ROOT / "deep_learning_wiki" / "wiki" / "results"
TASKS = ("current_reg", "moca6m")
EXPLORE_FAMILIES = {"base": "", "new": "_new", "extra": "_extra"}
TODAY = "2026-11-29"

MODEL_NOTES = {
    "tabpfn": {
        "name": "TabPFN v2 (Prior Labs)",
        "what": "A transformer pretrained on synthetic tabular tasks (prior-data fitted network). It predicts by "
                "in-context learning: the training rows are its context, and one forward pass gives the predictions.",
        "notes": [
            "The package default checkpoints (TabPFN 2.5, 2.6, 3, 3.5) are gated and need a license acceptance on "
            "Hugging Face. This machine has no token, so the run uses the ungated v2 regression checkpoint.",
            "Local inference only. The cloud client `tabpfn-client` was not installed or used.",
        ],
    },
    "tabicl": {
        "name": "TabICL v2 (INRIA, soda-inria)",
        "what": "A tabular in-context-learning transformer. Its authors report the best TabArena rank among open "
                "tabular foundation models (self-reported).",
        "notes": ["The checkpoint is the package default from the official Hugging Face repo `jingang/TabICL`. It is "
                  "not gated."],
    },
    "mitra": {
        "name": "Mitra regressor v1 (Amazon, AutoGluon)",
        "what": "A 72 M-parameter tabular foundation model pretrained on a mix of synthetic priors.",
        "notes": [
            "autogluon.tabular 1.5.0, not the newest 1.6.3: 1.6.3 needs torch 2.10 or later, and no CUDA build of "
            "that torch exists for this setup.",
            "Pure in-context mode: no fine-tuning, no AutoGluon bagging, no holdout split. The adapter calls the "
            "Mitra classes directly. It fits the target preprocessor on all training rows (the library wrapper "
            "uses a random 80% subset with no seed).",
        ],
    },
    "tabdpt": {
        "name": "TabDPT 1.3 (Layer 6)",
        "what": "A tabular foundation model pretrained on real tables with in-context retrieval. Our training folds "
                "(at most 57 rows) are smaller than its context, so retrieval has no effect here.",
        "notes": ["Three settings differ from the defaults because of the hardware and the OS: `use_flash=False` "
                  "(no FlashAttention kernel on the Turing GPU), `compile=False` (torch.compile needs Triton, which "
                  "Windows does not have) and `verbose=False`. They do not change the method."],
    },
    "limix": {
        "name": "LimiX-1_16M (Stable AI / Tsinghua)",
        "what": "A 16 M-parameter tabular foundation model for classification, regression and imputation.",
        "notes": [
            "The code is the official GitHub clone (not pip-installed: its package needs Python 3.12 and torch "
            "2.9). It runs on Python 3.11 and torch 2.6 with small Windows work-arounds: a stub for the Triton "
            "import, plain-PyTorch attention, and no disk-cache folder. The math is unchanged.",
            "The checkpoint is the 2026 re-release `LimiX-1_16M`. The current loader rejects the 2025 file "
            "`LimiX-16M` (old config).",
            "Regression config without retrieval, 8 ensemble members. To save time, the adapter caches the "
            "Yeo-Johnson power-transform parameters of each feature column. The check gave identical predictions.",
        ],
    },
    "tabfm": {
        "name": "TabFM 1.0 (Google Research)",
        "what": "A 1.65 B-parameter zero-shot tabular foundation model. Its preprint reports the first rank among "
                "default tabular foundation models on TabArena (self-reported).",
        "notes": [
            "**The ensemble size is 2, not the default 32.** The GPU was shared with 5 other runs and was full, and "
            "200 permutations with 32 members would take days. These results therefore probably understate TabFM.",
            "Weights: TabFM Non-Commercial License v1.0, local inference only (no BigQuery, no cloud API).",
            "Workers: `current_reg` ran with 1 permutation worker (6.7 h, GPU memory). `moca6m` ran later, in "
            "parallel, with 2 workers when the GPU had free memory. The worker count does not change the results "
            "(the same seeds and settings).",
        ],
    },
}

# The pre-specified FHNN models and the reference, from loop_summary.md / results-aim2-alpha (aggregate values).
FHNN_ROWS = {
    "moca6m": [("Reference: linear regression on the 1-month MoCA", 2.12, 0.39, 0.806, 0.843),
               ("FHNN pre-specified M4 (Holm p 0.048)", 2.82, -0.06, 0.681, 0.691),
               ("FHNN pre-specified M3", 2.68, 0.01, 0.458, 0.566),
               ("FHNN nested M1", 2.63, 0.07, 0.618, 0.684)],
    "current_reg": [],
}
TASK_TITLE = {"current_reg": "Task `current_reg` (1-month MoCA score, 71 subjects, 29 impaired)",
              "moca6m": "Task `moca6m` (6-month MoCA score, 52 subjects, 16 impaired)"}


# ----------------------------------------------------------------------------- data
def tfm_models() -> list[str]:
    found = {p.stem.split("_tfm_")[1] for p in RES.glob("explore_summary_*_tfm_*.csv")}
    return [m for m in MODEL_NOTES if m in found] + sorted(found - set(MODEL_NOTES))


def read_summary(task: str, sfx: str) -> pd.DataFrame | None:
    p = RES / f"explore_summary_{task}{sfx}.csv"
    return pd.read_csv(p) if p.exists() else None


def read_null(task: str, sfx: str) -> pd.DataFrame | None:
    p = RES / f"explore_perm_null_{task}{sfx}.csv"
    return pd.read_csv(p) if p.exists() else None


def joint_nulls(task: str, models: list[str]) -> tuple[np.ndarray | None, np.ndarray | None, list[str]]:
    """(max null BA over all models, the same without `resid`, list of joined families) for each shuffle."""
    parts, fams = [], []
    for fam, sfx in list(EXPLORE_FAMILIES.items()) + [(f"tfm_{m}", f"_tfm_{m}") for m in models]:
        if read_summary(task, sfx) is None:
            continue
        n = read_null(task, sfx)
        if n is None or len(n) != 200:
            continue
        parts.append(n)
        fams.append(fam)
    if not parts:
        return None, None, fams
    allc = pd.concat(parts, axis=1)
    brain = allc[[c for c in allc.columns if not c.endswith("|resid")]]
    return allc.max(axis=1).values, brain.max(axis=1).values, fams


def p_of(null_max: np.ndarray | None, ba: float) -> float:
    return float("nan") if null_max is None else float((1 + (null_max >= ba).sum()) / (1 + len(null_max)))


def explore_rows(task: str) -> pd.DataFrame:
    parts = []
    for fam, sfx in EXPLORE_FAMILIES.items():
        d = read_summary(task, sfx)
        if d is not None:
            d = d.copy()
            d["family"] = fam
            parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    return d[~d.model.str.startswith("ref_")]


def tfm_rows(task: str, models: list[str], jall, jbrain) -> pd.DataFrame | None:
    parts = []
    for m in models:
        d = read_summary(task, f"_tfm_{m}")
        if d is None:
            continue
        d = d.copy()
        d["family"] = f"tfm_{m}"
        parts.append(d)
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True)
    d["maxT_joint_p"] = [p_of(jall, b) for b in d.balanced_accuracy]
    d["maxT_brain_p"] = [p_of(jbrain, b) for b in d.balanced_accuracy]
    return d


# ----------------------------------------------------------------------------- formatting
def nm(model: str) -> str:
    """A model name that does not break a Markdown table: features + estimator."""
    return model.replace("|", " + ")


def f2(x) -> str:
    return "—" if pd.isna(x) else f"{x:.2f}"


def f3(x) -> str:
    return "pending" if pd.isna(x) else f"{x:.3f}"


def md(head, rows) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def model_table(d: pd.DataFrame) -> str:
    head = ["Features", "MAE", "R²", "BA [95% CI]", "AUC [95% CI]", "Sens", "Spec", "Perm. p", "maxT p (model)",
            "maxT p (all)", "maxT p (brain-only)"]
    rows = []
    for _, r in d.sort_values("mae").iterrows():
        rows.append([f"`{r.features}`", f2(r.mae), f2(r.r2),
                     f"{r.balanced_accuracy:.3f} [{r.ba_ci_lo:.2f}, {r.ba_ci_hi:.2f}]",
                     f"{r.auc:.3f} [{r.auc_ci_lo:.2f}, {r.auc_ci_hi:.2f}]", f2(r.sensitivity), f2(r.specificity),
                     f3(r.get("perm_p")), f3(r.get("maxT_p")), f3(r.maxT_joint_p), f3(r.maxT_brain_p)])
    return md(head, rows)


def compare_table(task: str, d: pd.DataFrame, ex: pd.DataFrame, jall, jbrain) -> str:
    """Each TFM feature set next to the best explore model (by MAE) on the same input, plus the best overall."""
    exb = ex[ex.estimator != "resid"]
    head = ["Input", "This TFM: MAE / R² / BA / AUC", "Best explore model on this input", "Its MAE / R² / BA / AUC"]
    rows = []
    for _, r in d.sort_values("mae").iterrows():
        src = "edges_alpha" if r.features.startswith("pca") else r.features
        e = exb[exb.features == src].sort_values("mae").head(1)
        if e.empty:
            rows.append([f"`{r.features}`", f"{f2(r.mae)} / {f2(r.r2)} / {r.balanced_accuracy:.3f} / {r.auc:.3f}",
                         "—", "—"])
            continue
        e = e.iloc[0]
        rows.append([f"`{r.features}`", f"{f2(r.mae)} / {f2(r.r2)} / {r.balanced_accuracy:.3f} / {r.auc:.3f}",
                     f"`{nm(e.model)}` ({e.family})", f"{f2(e.mae)} / {f2(e.r2)} / {e.balanced_accuracy:.3f} / {e.auc:.3f}"])
    best = exb.sort_values("mae").iloc[0]
    rows.append(["**Best brain-only explore model**", "", f"`{nm(best.model)}` ({best.family})",
                 f"{f2(best.mae)} / {f2(best.r2)} / {best.balanced_accuracy:.3f} / {best.auc:.3f}"])
    for name, mae, r2, ba, auc in FHNN_ROWS[task]:
        rows.append([f"*{name}*", "", "", f"{mae:.2f} / {r2:.2f} / {ba:.3f} / {auc:.3f}"])
    return md(head, rows)


def verdict(task: str, d: pd.DataFrame, ex: pd.DataFrame) -> list[str]:
    exb = ex[ex.estimator != "resid"]
    best_t, best_e = d.sort_values("mae").iloc[0], exb.sort_values("mae").iloc[0]
    diff = best_t.mae - best_e.mae
    out = [f"Best MAE of this TFM: `{best_t.features}`, MAE {best_t.mae:.2f}, R² {best_t.r2:.2f}. Best brain-only "
           f"explore model: `{nm(best_e.model)}`, MAE {best_e.mae:.2f}, R² {best_e.r2:.2f}. Difference "
           f"{diff:+.2f} MoCA points."]
    if abs(diff) < 0.15:
        out.append("The difference is smaller than about 0.15 MoCA points, so it is within noise for 52–71 subjects.")
    elif diff < 0:
        out.append("This TFM has a lower MAE than every explore model. Treat this with care: it is the best of many "
                   "post hoc models.")
    else:
        out.append("This TFM does not beat the best explore model.")
    jp = d.maxT_brain_p.min()
    out.append(f"Lowest brain-only max-T p of this TFM: {f3(jp)}." +
               (" No feature set passes 0.05." if pd.notna(jp) and jp >= 0.05 else ""))
    if task == "moca6m":
        out.append("The 1-month MoCA alone gives MAE 2.12 and R² 0.39. No brain-only model reaches it.")
    return out


# ----------------------------------------------------------------------------- pages
def model_page(m: str, models: list[str], ctx: dict) -> str:
    note = MODEL_NOTES.get(m, {"name": m, "what": "", "notes": []})
    lines = ["---", f'title: "Results: Aim 2 Tabular Foundation Model — {note["name"]}"', "type: results",
             "sources: [fhnn-vci-code]",
             f"tags: [final-project, results, aim2, moca, exploratory, tabular-foundation-model, {m}, maxT]",
             f"updated: {TODAY}", "---", "", f"# Results: Aim 2 TFM — {note['name']}", ""]
    lines.append(f"{note['what']} This page tests it on the two MoCA score tasks of Aim 2, with the protocol of "
                 "[[results-aim2-explore]]: the same subjects, outer folds, metrics and permutation seeds. "
                 "**This analysis is exploratory and post hoc.** It was planned after the Aim 2 and explore "
                 "results were known (user request, 2026-11-29). Code: `scripts/aim2_tfm.py` with the adapter "
                 f"`scripts/tfm_models/{m}.py` ([[impl-aim2-explore]]). Hub of all TFMs: [[results-aim2-tfm]]. "
                 "All numbers are aggregate. Part of [[results-overview]].")
    lines += ["", "## Model and settings"]
    run = None
    for t in TASKS:
        p = RES / f"explore_run_{t}_tfm_{m}.json"
        if p.exists():
            run = json.loads(p.read_text(encoding="utf-8"))
            break
    if run:
        info = run.get("info", {})
        for k, v in info.items():
            lines.append(f"- **{k}**: {v if not isinstance(v, (dict, list)) else json.dumps(v)}")
        lines.append(f"- **run**: Python {run.get('python')}, torch {run.get('torch')}, GPU {run.get('gpu')}, "
                     f"device {run.get('device')}, {run.get('jobs')} permutation worker(s), seed {run.get('seed')}.")
        mins = []
        for t in TASKS:
            p = RES / f"explore_run_{t}_tfm_{m}.json"
            if p.exists():
                mins.append(f"`{t}` {json.loads(p.read_text(encoding='utf-8'))['minutes'] / 60:.1f} h")
        lines.append("- **runtime** (6 models shared one GPU): " + ", ".join(mins) + ".")
    for n in note["notes"]:
        lines.append(f"- {n}")
    lines += ["- No fine-tuning and no hyperparameter search: the library defaults with a fixed seed. Every PCA and "
              "target standardisation is fitted inside the training part of each fold."]
    for t in TASKS:
        d = ctx[t]["tfm"]
        if d is None or not (d.family == f"tfm_{m}").any():
            lines += ["", f"## {TASK_TITLE[t]}", "*Not complete yet (the run is still in progress).*"]
            continue
        dm = d[d.family == f"tfm_{m}"]
        lines += ["", f"## {TASK_TITLE[t]}", "200 within-site shuffles, whole pipeline refitted. Sorted by MAE.", "",
                  model_table(dm), "", "### Comparison with the current results",
                  "Each input next to the best explore model (by MAE) on the same input. `pca20_edges_alpha` is "
                  "compared with the models on the raw `edges_alpha`.", "",
                  compare_table(t, dm, ctx[t]["explore"], ctx[t]["jall"], ctx[t]["jbrain"]), ""]
        lines += [f"- {v}" for v in verdict(t, dm, ctx[t]["explore"])]
    lines += ["", "## How to read this page",
              "- **MAE** in MoCA points. **R²** = 0 means no better than the training mean. **BA**: a predicted "
              "score < 25.5 is called impaired (chance 0.50). **AUC** of minus the predicted score.",
              "- **maxT p (model)** corrects over the 5 feature sets of this model. **maxT p (all)** corrects over "
              "every model of the task: the explore families `base`, `new`, `extra` and every TFM. "
              "**maxT p (brain-only)** is the same without the `resid` models, which use the 1-month MoCA. "
              "Use the brain-only value for a brain-only claim. The p values test BA, not MAE.",
              f"- Joined null files: {', '.join(ctx['current_reg']['fams'])} (`current_reg`); "
              f"{', '.join(ctx['moca6m']['fams'])} (`moca6m`).", "",
              "## Related", "- [[results-aim2-tfm]] · [[results-aim2-explore]] · [[impl-aim2-explore]] · "
              "[[results-aim2-alpha]] · [[results-overview]]", ""]
    return "\n".join(lines)


def findings(models: list[str], ctx: dict) -> list[str]:
    """Short computed summary for the hub (stays correct when more models finish)."""
    out, any_better, min_p = [], 0, 1.0
    for t in TASKS:
        d, ex = ctx[t]["tfm"], ctx[t]["explore"]
        if d is None:
            continue
        min_p = min(min_p, float(d.maxT_brain_p.min()))
        exb = ex[ex.estimator != "resid"]
        be = exb.sort_values("mae").iloc[0]
        best = d.sort_values("mae").groupby("family", sort=False).head(1)
        bt = best.sort_values("mae").iloc[0]
        n_better = int((best.mae <= be.mae - 0.15).sum())
        any_better += n_better
        wins = best.features.value_counts()
        lo = d.sort_values("maxT_brain_p").iloc[0]
        s = (f"**`{t}`** ({len(best)} of {len(models)} TFMs done): the best TFM is `{nm(bt.model)}`, MAE "
             f"{bt.mae:.2f}; the best brain-only explore model is `{nm(be.model)}`, MAE {be.mae:.2f} (difference "
             f"{bt.mae - be.mae:+.2f}). {n_better} TFM(s) beat the best explore model by 0.15 MoCA points or more. "
             f"Most common best input: {' and '.join(f'`{w}`' for w in wins[wins == wins.iloc[0]].index)} "
             f"({wins.iloc[0]} of {len(best)} TFMs{' each' if (wins == wins.iloc[0]).sum() > 1 else ''}). Lowest brain-only "
             f"max-T p over all TFM rows: {f3(lo.maxT_brain_p)} (`{nm(lo.model)}`, BA {lo.balanced_accuracy:.3f}).")
        if t == "moca6m":
            s += " The 1-month MoCA alone gives MAE 2.12; no brain-only model reaches it."
        out.append(s)
    out.append("In short: " + ("the TFMs give about the same error as the tuned classical models of "
                               "[[results-aim2-explore]]. " if any_better == 0 else
                               "some TFMs have a lower error than the classical models of [[results-aim2-explore]] "
                               "(post hoc, see the tables). ") +
               ("None gives a significant BA after correction for all brain-only models of the task."
                if min_p >= 0.05 else
                f"At least one TFM row has a brain-only max-T p < 0.05 (lowest {min_p:.3f}); it is post hoc."))
    pending = [m for m in models if all(ctx[t]["tfm"] is None or not (ctx[t]["tfm"].family == f"tfm_{m}").any()
                                        for t in TASKS)]
    partial = [m for m in models if m not in pending and any(
        ctx[t]["tfm"] is None or not (ctx[t]["tfm"].family == f"tfm_{m}").any() for t in TASKS)]
    todo = [f"{m} (`{t}`)" for m in pending + partial for t in TASKS
            if ctx[t]["tfm"] is None or not (ctx[t]["tfm"].family == f"tfm_{m}").any()]
    if todo:
        out.append(f"Still running: {', '.join(todo)}. The joint max-T p values of that task do not include it "
                   "yet; they change a little when it is added.")
    return out


def hub_page(models: list[str], ctx: dict) -> str:
    lines = ["---", 'title: "Results: Aim 2 Tabular Foundation Models (TFM Hub)"', "type: results",
             "sources: [fhnn-vci-code]",
             "tags: [final-project, results, aim2, moca, exploratory, tabular-foundation-model, maxT]",
             f"updated: {TODAY}", "---", "", "# Results: Aim 2 Tabular Foundation Models", "",
             "Six pretrained tabular foundation models (TFMs) predict the 1-month and 6-month MoCA scores from the "
             "visit-1 PLV features and the FHNN tangent features. They use in-context learning, so they do no "
             "training on our 52–71 subjects. The protocol is the one of [[results-aim2-explore]]. **This "
             "analysis is exploratory and post hoc** (user request, 2026-11-29, after a literature search of "
             "tabular foundation models). One page for each model is linked below. Code: `scripts/aim2_tfm.py` "
             "and `scripts/tfm_models/` ([[impl-aim2-explore]]). All numbers are aggregate. Part of "
             "[[results-overview]].", "", "## Main findings"]
    lines += [f"- {s}" for s in findings(models, ctx)] + [""]
    for t in TASKS:
        d, ex = ctx[t]["tfm"], ctx[t]["explore"]
        lines += [f"## {TASK_TITLE[t]}"]
        if d is None:
            lines += ["*Not run yet.*", ""]
            continue
        rows = []
        for m in models:
            dm = d[d.family == f"tfm_{m}"]
            if dm.empty:
                rows.append([f"[[results-aim2-tfm-{m}]]", "running", "", "", "", "", "", ""])
                continue
            b = dm.sort_values("mae").iloc[0]
            rows.append([f"[[results-aim2-tfm-{m}]]", f"`{b.features}`", f2(b.mae), f2(b.r2),
                         f"{b.balanced_accuracy:.3f}", f"{b.auc:.3f}", f3(b.get("perm_p")), f3(b.maxT_brain_p)])
        exb = ex[ex.estimator != "resid"]
        for _, e in exb.sort_values("mae").head(2).iterrows():
            jb = p_of(ctx[t]["jbrain"], e.balanced_accuracy)
            rows.append([f"*Explore: `{e.estimator}`* ({e.family})", f"`{e.features}`", f2(e.mae), f2(e.r2),
                         f"{e.balanced_accuracy:.3f}", f"{e.auc:.3f}", f3(e.get("perm_p")), f3(jb)])
        for name, mae, r2, ba, auc in FHNN_ROWS[t]:
            rows.append([f"*{name}*", "", f"{mae:.2f}", f"{r2:.2f}", f"{ba:.3f}", f"{auc:.3f}", "", ""])
        lines += ["One row for each TFM: its best feature set by MAE. The p values are of that row. "
                  "maxT p (brain-only) corrects over all brain-only models of the task, explore and TFM.", "",
                  md(["Model", "Best features (by MAE)", "MAE", "R²", "BA", "AUC", "Perm. p", "maxT p (brain-only)"],
                     rows), ""]
        allb = pd.concat([d.assign(kind="tfm"), exb.assign(kind="explore")], ignore_index=True)
        top = allb.sort_values("balanced_accuracy", ascending=False).iloc[0]
        lines += [f"- Best BA of all brain-only models (explore and TFM): `{nm(top.model)}`, BA "
                  f"{top.balanced_accuracy:.3f}, brain-only max-T p "
                  f"{f3(p_of(ctx[t]['jbrain'], top.balanced_accuracy))}.", ""]
    lines += ["## Notes", "- TabFM ran with 2 ensemble members instead of 32 (memory and time limits on a shared GPU), so its "
              "results probably understate it ([[results-aim2-tfm-tabfm]]).",
              "- TabPFN ran as v2: the newer checkpoints are gated ([[results-aim2-tfm-tabpfn]]).",
              "- The p values test BA, not MAE. With 200 shuffles the smallest possible p is 0.005.", "",
              "## Related", "- " + " · ".join(f"[[results-aim2-tfm-{m}]]" for m in models),
              "- [[results-aim2-explore]] · [[impl-aim2-explore]] · [[results-aim2-alpha]] · [[results-overview]]",
              ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--res", type=Path, default=None, help="other results folder (tests only)")
    a = ap.parse_args()
    if a.res:
        global RES
        RES = a.res
    models = tfm_models()
    if not models:
        sys.exit("no TFM summary file yet")
    ctx = {}
    for t in TASKS:
        jall, jbrain, fams = joint_nulls(t, models)
        ctx[t] = {"jall": jall, "jbrain": jbrain, "fams": fams, "explore": explore_rows(t),
                  "tfm": tfm_rows(t, models, jall, jbrain)}
    pages = {f"results-aim2-tfm-{m}.md": model_page(m, models, ctx) for m in models}
    pages["results-aim2-tfm.md"] = hub_page(list(MODEL_NOTES), ctx)
    sys.stdout.reconfigure(encoding="utf-8")
    for name, text in pages.items():
        if a.dry_run:
            print(f"===== {name}\n{text}")
        else:
            (WIKI / name).write_text(text, encoding="utf-8", newline="\n")
            print(f"Wrote {WIKI / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
