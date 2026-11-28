"""Build the Aim 2 wiki tables for one band from the result files (aggregate numbers only).

Reads results/aim2[/theta]/ (summaries, metric tables, tune/ files) and data/interim/aim2_embeddings_<band>.npz.
It also reads the local-only prediction files, but it prints only aggregates (SD, min and max of the predicted
scores); no subject-level value is printed.

Usage: conda run -n vci-fhnn python -X utf8 scripts/aim2_wiki_tables.py <alpha|theta>
Output: a JSON dict {block name: Markdown} on stdout. scripts/aim2_wiki_build.py puts the blocks into a page template.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]                     # .../VCI_FHNN
band = sys.argv[1]
R = ROOT / "results" / "aim2" / ("theta" if band == "theta" else "")
T = R / "tune"
INTERIM = ROOT / "data" / "interim"
MODELS = ["M3", "M1", "M4", "M2"]
NAMES = {"M3": "M3 (primary)", "M1": "M1", "M4": "M4", "M2": "M2",
         "ref_carry_forward_1m_class": "*Ref: carry forward the 1-month class*",
         "ref_linreg_1m_moca": "*Ref: linear regression on the 1-month MoCA*"}
EST = {"protocol": "pre-specified", "nested": "nested", "grid_best": "grid best"}


def f(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def ci(r, k, lo=None, hi=None, d=3):
    lo, hi = lo or f"{k}_ci_lo", hi or f"{k}_ci_hi"
    if k not in r or pd.isna(r.get(k)):
        return "—"
    if lo in r and not pd.isna(r.get(lo)):
        return f"{r[k]:.{d}f} [{r[lo]:.{d}f}, {r[hi]:.{d}f}]"
    return f"{r[k]:.{d}f}"


def p(x):
    return "—" if x is None or pd.isna(x) else (f"{x:.3f}" if x >= 0.001 else "<0.001")


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def spread(pred_file, cols):
    """SD, min and max of the predicted 6-month scores (aggregate only)."""
    if not pred_file.exists():
        return {}
    pr = pd.read_csv(pred_file)
    out = {"true_sd": float(pr.true_moca_6m.std()) if "true_moca_6m" in pr else np.nan}
    for m in cols:
        c = f"pred_{m}"
        if c in pr:
            v = pr[c].astype(float)
            out[m] = (float(v.std()), float(v.min()), float(v.max()))
    return out


B = {}
# ---------------------------------------------------------------- embeddings
emb = json.loads((R / "aim2_embed_summary.json").read_text(encoding="utf-8"))
E = np.load(INTERIM / f"aim2_embeddings_{band}.npz", allow_pickle=True)
prof = np.asarray(E["radii"]).mean(axis=1)                      # encoder x region (mean over subjects)
cc = np.corrcoef(prof)[np.triu_indices(prof.shape[0], 1)]
fo = emb["folds"]
B["embeddings"] = table(["Item", "Value"], [
    ["Subjects / regions", f"{emb['n_subjects']} / {emb['n_regions']}"],
    ["Encoders (one per outer fold)", f"{len(fo)}, all status `{','.join(sorted({x['encoder_status'] for x in fo}))}`"],
    ["Max Lorentz constraint error", f"{max(x['constraint_max_error'] for x in fo):.1e}"],
    ["Mean radius per encoder", f"{min(x['radius_mean'] for x in fo):.2f}–{max(x['radius_mean'] for x in fo):.2f}"],
    ["Radius range over regions", f"{min(x['radius_min'] for x in fo):.3f}–{max(x['radius_max'] for x in fo):.2f}"],
    ["Mean radius, encoder-training vs held-out subjects (folds 1–5)",
     " / ".join(f"{x['radius_mean_encoder_train_subjects']:.2f} vs {x['radius_mean_test_subjects']:.2f}" for x in fo)],
    ["Median product distance D per encoder", f"{min(x['D_median'] for x in fo):.1f}–{max(x['D_median'] for x in fo):.1f}"],
    ["Correlation of region radius profiles between encoders", f"{cc.min():.3f}–{cc.max():.3f} (mean {cc.mean():.3f})"],
])

# ---------------------------------------------------------------- pre-specified models
for task in ("current", "moca6m"):
    s = pd.read_csv(R / f"aim2_fhnn_summary_{task}.csv").set_index("model")
    n = s.iloc[0]
    B[f"n_{task}"] = f"{int(n.n)} subjects, {int(n.n_impaired)} impaired"
    rows = []
    for m in [x for x in MODELS + ["ref_carry_forward_1m_class", "ref_linreg_1m_moca"] if x in s.index]:
        r = s.loc[m]
        rows.append([NAMES[m], ci(r, "balanced_accuracy", "ba_ci_lo", "ba_ci_hi"), ci(r, "auc"), f(r.sensitivity),
                     f(r.specificity), f(r.get("ppv")), f(r.get("npv")), f(r.accuracy), f(r.f1_impaired), f(r.macro_f1),
                     f"{f(r.get('ba_JHU'), 2)} / {f(r.get('ba_UTH'), 2)}", p(r.get("perm_p")), p(r.get("holm_p"))])
    B[f"protocol_{task}"] = table(["Model", "BA [95% CI]", "AUC [95% CI]", "Sens", "Spec", "PPV", "NPV", "Acc",
                                   "F1 (imp.)", "Macro-F1", "BA JHU / UTH", "Perm. p", "Holm p"], rows)
    if task == "moca6m":
        sp = spread(R / "aim2_fhnn_predictions_moca6m.csv", MODELS + ["ref_linreg_1m_moca"])
        rows = []
        for m in [x for x in MODELS + ["ref_linreg_1m_moca"] if x in s.index]:
            r = s.loc[m]
            sd = sp.get(m)
            rows.append([NAMES[m], f(r.mae, 2), f(r.r2, 2), f(r.spearman, 2), p(r.get("perm_p_mae")),
                         f"{sd[0]:.2f}" if sd else "—", f"{sd[1]:.1f} to {sd[2]:.1f}" if sd else "—"])
        B["regression_moca6m"] = (f"The true 6-month scores have SD {sp.get('true_sd', np.nan):.2f}.\n\n"
                                  + table(["Model", "MAE", "R²", "Spearman", "Perm. p (MAE)", "SD of predictions",
                                           "Prediction range"], rows))

# ---------------------------------------------------------------- CIs + impairment accuracy
for task in ("current", "moca6m"):
    fp = R / f"aim2_threshold_metrics_{task}.csv"
    if not fp.exists():
        B[f"ci_{task}"] = "*Not computed yet.*"
        continue
    t = pd.read_csv(fp)
    if "estimate" not in t:
        t["estimate"] = "protocol"
    rows = [[EST[est], NAMES.get(r.model, r.model), ci(r, "balanced_accuracy"), ci(r, "auc"), ci(r, "sensitivity"),
             ci(r, "specificity"), ci(r, "precision"), ci(r, "npv"), ci(r, "f1_impaired")]
            for est in EST for _, r in t[t.estimate == est].iterrows()]
    B[f"ci_{task}"] = table(["Estimate", "Model", "BA", "AUC", "Sensitivity", "Specificity", "PPV", "NPV", "F1 (imp.)"], rows)
    if task == "moca6m" and "impairment_accuracy" in t:
        rows = [[EST[est], NAMES.get(r.model, r.model), ci(r, "impairment_accuracy"), f(r.accuracy),
                 int(r.n_pred_between_25p5_and_26)]
                for est in EST for _, r in t[t.estimate == est].iterrows() if not pd.isna(r.get("impairment_accuracy"))]
        B["impacc_moca6m"] = table(["Estimate", "Model", "impairment_accuracy (cut 26) [95% CI]", "accuracy (cut 25.5)",
                                    "Predictions in [25.5, 26)"], rows)

# ---------------------------------------------------------------- grid best and nested
for kind, fn in (("grid", "{task}_best.csv"), ("nested", "{task}_nested.csv")):
    for task in ("current", "moca6m"):
        fp = T / fn.format(task=task)
        if not fp.exists():
            continue
        d = pd.read_csv(fp).set_index("model")
        sp = spread(T / fn.format(task=task).replace(".csv", "_predictions.csv"), MODELS) if task == "moca6m" else {}
        rows = []
        for m in [x for x in MODELS if x in d.index]:
            r = d.loc[m]
            row = [NAMES[m], int(r.n_settings), ci(r, "balanced_accuracy", "ba_ci_lo", "ba_ci_hi"), ci(r, "auc"),
                   f(r.sensitivity, 2), f(r.specificity, 2), f(r.get("ppv"), 2), f(r.get("npv"), 2)]
            if kind == "grid":
                row += [f(r.grid_ba_median), int(r.n_settings_at_best)]
            else:
                ib = list(json.loads(r.inner_ba_per_fold).values())
                row += [f(r.grid_best_ba_optimistic), f"{min(ib):.2f}–{max(ib):.2f}"]
            if task == "moca6m":
                sd = sp.get(m)
                row += [f(r.mae, 2), f(r.r2, 2), f"{sd[1]:.0f} to {sd[2]:.0f}" if sd else "—"]
            rows.append(row)
        head = ["Model", "Settings", "BA [95% CI]", "AUC [95% CI]", "Sens", "Spec", "PPV", "NPV"]
        head += ["Grid median BA", "Settings at the best"] if kind == "grid" else ["Optimistic best BA", "Inner BA of the choices"]
        if task == "moca6m":
            head += ["MAE", "R²", "Prediction range"]
        B[f"{kind}_{task}"] = table(head, rows)
        if kind == "grid":
            cfgs = json.loads((T / f"{task}_best_configs.json").read_text(encoding="utf-8"))
            B[f"grid_settings_{task}"] = "Best settings: " + "; ".join(
                f"**{m}** " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in c.items()
                                        if k != "id" and not (isinstance(v, float) and np.isnan(v)) and v is not None)
                for m, c in cfgs.items()) + "."
print(json.dumps(B, ensure_ascii=False))
