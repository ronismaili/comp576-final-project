"""Keep Yash's reported FHNN metrics and add Ron's completed HGCN metrics.

This script reads aggregate files only. It does not train or evaluate a model.
"""
from __future__ import annotations

import hashlib
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd

H = Path(__file__).resolve().parents[1]
ROOT = H.parent
BASE = H / "results/matched_cfg36"
WIKI = H / "wiki"
REPORT = WIKI / "A2_E19_team_comparison.md"
POSTER = WIKI / "A2_E19_poster_sections.md"
FIGURES = {
    "link": H / "figures/A1_E19_connection_prediction",
    "clinical": H / "figures/A2_E19_cognitive_prediction",
}
SOURCES = {
    "yash_clinical": ROOT / "VCI_FHNN/results/aim2/final_model/final_model_metrics.csv",
    "yash_link": ROOT / "VCI_FHNN/results/aim1/aim1_fhnn_summary.csv",
    "yash_link_threshold": ROOT / "VCI_FHNN/results/aim1/aim1_threshold_metrics.csv",
    "ron_clinical": BASE / "clinical_metrics.csv",
    "ron_link": BASE / "aim1_metrics.csv",
    "ron_inference": BASE / "permutation_summary.csv",
    "yash_sites": ROOT / "VCI_FHNN/results/aim2/final_model/final_model_by_site.csv",
    "ron_sites": BASE / "clinical_by_site.csv",
}
CLINICAL = [
    ("balanced_accuracy", "BA"), ("auc", "ROC-AUC"),
    ("f1_impaired", "F1\nimpaired"), ("macro_f1", "Macro-F1"),
    ("sensitivity", "Sensitivity"), ("specificity", "Specificity"),
    ("ppv", "PPV"), ("npv", "NPV"), ("accuracy", "Accuracy"),
]
SCORE_METRICS = [("mae", "MAE"), ("r2", "R²"), ("spearman", "Spearman")]
LINK = [
    ("roc_auc", "ROC-AUC"), ("ap", "AP"), ("sensitivity", "Sensitivity"),
    ("specificity", "Specificity"), ("precision", "Precision"),
    ("f1", "F1"), ("accuracy", "Accuracy"),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one(df, **filters):
    for key, value in filters.items():
        df = df[df[key].eq(value)]
    assert len(df) == 1, filters
    return df.iloc[0]


def main():
    assert json.loads((BASE / "audit.json").read_text())["status"] == "passed"
    before = {str(p.relative_to(ROOT)): sha(p) for p in SOURCES.values()}
    data = {key: pd.read_csv(path) for key, path in SOURCES.items()}
    ys = one(data["yash_link"], method="fhnn_tuned", subset="all")
    yt = one(data["yash_link_threshold"], method="fhnn_tuned", subset="all")
    assert ys.n_graphs == yt.n_graphs == 257
    aggregate = {"clinical": {}, "link": {}}
    for metric, _ in CLINICAL + SCORE_METRICS:
        y = one(data["yash_clinical"], metric=metric)
        r = one(data["ron_clinical"], encoder="HGCN", metric=metric)
        aggregate["clinical"][metric] = {
            "Yash": [float(y.estimate), float(y.ci_lo), float(y.ci_hi)],
            "Ron": [float(r.estimate), float(r.ci_lo), float(r.ci_hi)],
        }
    for metric, _ in LINK:
        y = ys if metric in {"roc_auc", "ap"} else yt
        r = one(data["ron_link"], encoder="HGCN", subset="all", metric=metric)
        assert r.n_graphs == 257
        aggregate["link"][metric] = {
            "Yash": [float(y[metric]), float(y[metric + "_ci_lo"]), float(y[metric + "_ci_hi"])],
            "Ron": [float(r.estimate), float(r.ci_lo), float(r.ci_hi)],
        }
    assert aggregate["clinical"]["balanced_accuracy"]["Yash"][0] == 0.7291666666666667
    assert aggregate["clinical"]["balanced_accuracy"]["Ron"][0] == 0.5625
    p_y = one(data["yash_clinical"], metric="holm_p_ba").estimate
    p_r = one(data["ron_inference"], encoder="HGCN", model="M4").holm_4

    lines = [
        "# Team comparison: Yash’s reported FHNN result and Ron’s HGCN result", "",
        "[Poster text](A2_E19_poster_sections.md) | [Consolidated record](00_experiment_consolidation.md) | [Rerun diagnostics](A2_E19_comparison_handoff.md)", "",
        "This is the main E19 team comparison. It keeps Yash’s reported results and adds Ron’s completed HGCN results.",
        "Yash’s code, report, original figure, and saved results remain unchanged.", "",
        "**The clinical protocol matches. Numerical precision and software versions differ.**",
        "This is a descriptive comparison of two completed runs. It does not isolate the effect of the encoder architecture.", "",
        "## Aim 2: six-month cognitive prediction", "",
        "Both rows predict six-month MoCA from first-month brain graphs for the same 52 patients, including 16 impaired patients.",
        "Both use five patient folds, 52 functional regions, 104 tangent coordinates, standardisation, and ridge regression.",
        "The target, inner tuning grid, impairment cutoffs, and bootstrap procedure match.", "",
        "| Metric | Yash: reported FHNN [95% interval] | Ron: new HGCN [95% interval] |",
        "|---|---|---|",
    ]
    names = {"balanced_accuracy": "Balanced accuracy", "auc": "ROC-AUC", "f1_impaired": "F1, impaired", "macro_f1": "Macro-F1", "mae": "MAE, MoCA points", "r2": "R²", "spearman": "Spearman correlation"}
    for metric, label in CLINICAL + SCORE_METRICS:
        cells = []
        for person in ["Yash", "Ron"]:
            value, lo, hi = aggregate["clinical"][metric][person]
            cells.append(f"{value:.2%} [{lo:.2%}, {hi:.2%}]" if metric == "balanced_accuracy" else f"{value:.3f} [{lo:.3f}, {hi:.3f}]")
        lines.append(f"| {names.get(metric, label)} | {cells[0]} | {cells[1]} |")
    lines += [
        "", f"Yash’s reported four-model Holm p-value is {p_y:.3f}. Ron’s HGCN four-model Holm p-value is {p_r:.3f}.",
        "Each p-value belongs to its own run. These tests do not compare the encoders directly.",
        "Yash’s report identifies post hoc model selection and site limits. Those limits remain relevant when we retain his reported result.", "",
        "## Aim 1: the encoders that supply the features", "",
        "Both columns average link-prediction metrics over 257 held-out graphs from 185 subjects, including VCI and MCI.",
        "These are the encoders used for this clinical comparison. They are separate from our earlier HGCN sweep winners.", "",
        "| Metric | Yash: reported FHNN | Ron: new HGCN |", "|---|---:|---:|",
    ]
    for metric, label in LINK:
        a = aggregate["link"][metric]
        lines.append(f"| {label} | {a['Yash'][0]:.3f} | {a['Ron'][0]:.3f} |")
    lines += [
        "", "## Poster graphs", "",
        "### Aim 1: predicting brain connections", "",
        "![Aim 1: connection prediction](../figures/A1_E19_connection_prediction.png)", "",
        "[Scalable SVG](../figures/A1_E19_connection_prediction.svg) | [High-resolution PNG](../figures/A1_E19_connection_prediction.png)", "",
        "ROC-AUC measures how well each model ranks true connections above non-connections. Higher scores indicate better ranking.",
        "The figure shows all seven connection-prediction metrics on a 0–100% scale. ROC-AUC and average precision measure ranking quality.",
        "The interval resamples graphs. Multiple recordings from one person can be correlated.", "",
        "### Aim 2: predicting cognitive impairment", "",
        "![Aim 2: cognitive prediction](../figures/A2_E19_cognitive_prediction.png)", "",
        "[Scalable SVG](../figures/A2_E19_cognitive_prediction.svg) | [High-resolution PNG](../figures/A2_E19_cognitive_prediction.png)", "",
        "The figure shows all nine classification metrics. Its table adds MAE, R², and Spearman correlation for the predicted MoCA scores.",
        "Balanced accuracy gives equal weight to patients with and without impairment. Clinical intervals resample patients.",
        "Whiskers and brackets show 95% confidence intervals. Chance levels differ between metrics, so these figures omit a common chance line.", "",
        "The green bars and their intervals come directly from Yash’s saved aggregate tables. We did not replace them with rerun values.",
        "The blue bars and their intervals come from Ron’s completed E19 HGCN run.", "",
        "## What matches and what differs", "",
        "| Item | Comparison scope |", "|---|---|",
        "| Graph preparation | Same Alpha PLV graphs, 90 regions, top 200 binary connections, identity features, and row normalisation |",
        "| Patient and edge partitions | Same shared five folds and fixed edge-sampling rules |",
        "| Encoder settings | Transfer FHNN cfg36: width 128, two intrinsic dimensions, seed zero, and the same optimiser and selection settings |",
        "| Link decoder | Same FHNN squared-Lorentz-chord decoder quantity and learned Fermi parameters |",
        "| Clinical prediction | Same region mapping, feature helper, ridge procedure, target, and evaluation rules |",
        "| Architecture | FHNN versus HGCN. Their native transformations and aggregation differ |",
        "| Precision | Yash’s reported FHNN uses float32. Ron’s HGCN uses float64 after a float32 validity failure |",
        "| Software | Yash reports PyTorch 2.5.1 and scikit-learn 1.7.0. The HGCN run uses 2.15.0 and 1.9.1 |",
        "| Tuning | cfg36 came from FHNN selection. We did not give HGCN an independent tuning budget in E19 |", "",
        "The shared data and clinical procedure support a side-by-side report. The precision and software differences limit causal claims about architecture.",
        "A fully controlled architecture comparison needs a common working numerical and software setup.", "",
        "## Why the separate FHNN reruns differ", "",
        "The shared-float64 FHNN rerun reached 59.4% balanced accuracy. A separate fresh float32 FHNN rerun reached 68.4%.",
        "Yash’s original reported balanced accuracy remains 72.9%. Neither rerun replaces it.",
        "Precision and software changes can alter training trajectories, selected checkpoints, and downstream predictions.",
        "We did not isolate the cause of the remaining reproduction difference. The original FHNN checkpoints and cached embeddings were unavailable locally.",
        "See the [rerun diagnostics](A2_E19_comparison_handoff.md) for those experiments and their limits.", "",
        "## Sources and reproduction", "",
        "- [Yash’s original concise report](../../VCI_FHNN/deep_learning_wiki/wiki/final-model/final-model-report-concise.md)",
        "- [Yash’s original clinical aggregate table](../../VCI_FHNN/results/aim2/final_model/final_model_metrics.csv)",
        "- [Yash’s original link-prediction table](../../VCI_FHNN/results/aim1/aim1_fhnn_summary.csv)",
        "- [Yash’s original threshold metrics](../../VCI_FHNN/results/aim1/aim1_threshold_metrics.csv)",
        "- [Ron’s HGCN experiment and protocol](A2_E19_matched_cfg36_protocol.md)",
        "- [Aggregate reporting script](../scripts/A2_E19_team_comparison_report.py)", "",
        "The reporting command reads saved aggregate tables. It does not retrain a model or modify Yash’s files.", "",
        "```bash", "uv run python HGCN/scripts/A2_E19_team_comparison_report.py", "```",
    ]
    REPORT.write_text("\n".join(lines) + "\n")
    render(aggregate)
    write_poster_sections(aggregate, p_y, p_r, data)
    update_entry_points()
    after = {str(p.relative_to(ROOT)): sha(p) for p in SOURCES.values()}
    assert before == after, "An input table changed during reporting."
    outputs = [REPORT, POSTER, Path(__file__)] + [stem.with_suffix(ext) for stem in FIGURES.values() for ext in [".png", ".svg"]]
    (BASE / "team_comparison_provenance.json").write_text(json.dumps({
        "status": "passed", "inputs_unchanged": before,
        "outputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in outputs},
        "models_retrained": False,
        "poster_metrics": {"aim1_bars": 7, "aim2_bars": 9, "aim2_score_metrics": 3},
        "numeric_values": aggregate,
    }, indent=2) + "\n")
    print("Saved team comparison with Yash’s original results unchanged.")


def percent(value):
    return str(Decimal(str(100 * value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def write_poster_sections(aggregate, p_y, p_r, data):
    """Prepare three copy-ready sections from the saved aggregate values."""
    c, link = aggregate["clinical"], aggregate["link"]
    ys = one(data["yash_sites"], site="UTH")
    rs = one(data["ron_sites"], encoder="HGCN", site="UTH")
    assert ys.n_impaired == rs.n_impaired == 4 and ys.tp == rs.tp == 0
    text = f"""# Poster Results Conclusions and Future Work

[Figures and source tables](A2_E19_team_comparison.md)

## Results

**Aim 1: connection prediction.** Across 257 recordings from 185 people, FHNN achieved ROC-AUC {link['roc_auc']['Yash'][0]:.3f} and average precision {link['ap']['Yash'][0]:.3f}.
HGCN achieved {link['roc_auc']['Ron'][0]:.3f} and {link['ap']['Ron'][0]:.3f}, respectively.

**Aim 2: six-month cognitive prediction.** We predicted six-month Montreal Cognitive Assessment (MoCA) scores from one-month brain recordings for 52 patients.
FHNN achieved {percent(c['balanced_accuracy']['Yash'][0])}% balanced accuracy (95% confidence interval {percent(c['balanced_accuracy']['Yash'][1])}–{percent(c['balanced_accuracy']['Yash'][2])}%).
HGCN achieved {percent(c['balanced_accuracy']['Ron'][0])}% ({percent(c['balanced_accuracy']['Ron'][1])}–{percent(c['balanced_accuracy']['Ron'][2])}%).
ROC-AUC was {c['auc']['Yash'][0]:.3f} and {c['auc']['Ron'][0]:.3f}, respectively.
Mean absolute errors were {c['mae']['Yash'][0]:.2f} and {c['mae']['Ron'][0]:.2f} MoCA points, respectively.

The four-model corrected permutation p-values were {p_y:.3f} for FHNN and {p_r:.3f} for HGCN.
This correction does not cover FHNN’s broader model search.
At UTH, neither model identified any of the four impaired patients.

## Conclusions

Both models recovered brain connections well, but this did not ensure accurate cognitive prediction.
FHNN had the higher reported clinical score.
Software and numerical precision differences prevent us from attributing the performance gap solely to architecture.
Small samples and model selection within the same cohort limit confidence in clinical generalisation.

## Future Work

- Evaluate both models with the same software versions and numerical precision.
- Repeat training across random seeds with comparable tuning budgets.
- Validate on independent patients and assess transfer between hospitals.
- Compare against Euclidean encoders and one-month MoCA baselines.
"""
    POSTER.write_text(text)


def render(aggregate):
    """Draw all original bar metrics and all three MoCA score metrics."""
    colors = {"Yash": "#199980", "Ron": "#356DA8"}
    labels = {
        "roc_auc": "ROC-AUC", "ap": "Average\nprecision", "balanced_accuracy": "Balanced\naccuracy",
        "auc": "ROC-AUC", "f1_impaired": "F1\n(impaired)", "macro_f1": "Macro-F1",
        "sensitivity": "Sensitivity", "specificity": "Specificity", "precision": "Precision",
        "ppv": "Positive\npredictive value\n(PPV)", "npv": "Negative\npredictive value\n(NPV)",
        "f1": "F1 score", "accuracy": "Accuracy",
    }
    panels = [
        ("link", LINK, "Aim 1: Predicting brain connections", "257 recordings from 185 people", (13.5, 6.4)),
        ("clinical", CLINICAL, "Aim 2: Predicting cognitive impairment", "6-month outcome from 1-month recordings · 52 patients", (15, 8.8)),
    ]
    style = {"font.family": "DejaVu Sans", "font.size": 12, "svg.fonttype": "none"}
    with plt.rc_context(style):
        for section, metrics, title, subtitle, size in panels:
            clinical = section == "clinical"
            fig, ax = plt.subplots(figsize=size)
            fig.subplots_adjust(left=.065, right=.99, bottom=.44 if clinical else .22, top=.78)
            fig.suptitle(title, fontsize=21, fontweight="bold", y=.97)
            fig.text(.53, .90, subtitle, ha="center", fontsize=13, color="#454B54")
            handles = [Patch(color=colors[p], label=label) for p, label in [("Yash", "FHNN (reported)"), ("Ron", "HGCN (this study)")]]
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .87), ncol=2, frameon=False, fontsize=12)
            for person, offset in [("Yash", -.19), ("Ron", .19)]:
                for x, (metric, _) in enumerate(metrics):
                    value, lo, hi = [100 * v for v in aggregate[section][metric][person]]
                    ax.bar(x + offset, value, width=.36, color=colors[person], zorder=3)
                    ax.errorbar(x + offset, value, yerr=[[value-lo], [hi-value]], fmt="none",
                                ecolor="#20252B", elinewidth=1.2, capsize=3, capthick=1.2, zorder=4)
                    ax.text(x + offset, hi + 2.3, percent(aggregate[section][metric][person][0]),
                            ha="center", va="bottom", fontsize=10.5)
            ax.set_xlim(-.65, len(metrics) - .35)
            ax.set_ylim(0, 108)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.set_ylabel("Score (%)", fontsize=13)
            ax.set_xticks(range(len(metrics)), [labels[m] for m, _ in metrics], fontsize=11)
            ax.tick_params(axis="x", length=0, pad=9)
            ax.tick_params(axis="y", length=0, pad=6)
            ax.yaxis.grid(True, color="#E6E9ED", linewidth=.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#AEB4BD")
            if clinical:
                fig.text(.065, .335, "MoCA score prediction", fontsize=12, fontweight="bold")
                table_ax = fig.add_axes([.065, .13, .925, .18])
                table_ax.axis("off")
                rows = []
                for person, label in [("Yash", "FHNN (reported)"), ("Ron", "HGCN (this study)")]:
                    cells = [label]
                    for metric, _ in SCORE_METRICS:
                        value, lo, hi = aggregate["clinical"][metric][person]
                        digits = 2 if metric == "mae" else 3
                        cells.append(f"{value:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]")
                    rows.append(cells)
                table = table_ax.table(cellText=rows,
                    colLabels=["Model", "Mean absolute error\n(MoCA points, lower is better)", "R²\n(higher is better)", "Spearman correlation\n(higher is better)"],
                    colWidths=[.20, .27, .25, .28], cellLoc="center", bbox=[0, 0, 1, 1])
                table.auto_set_font_size(False)
                table.set_fontsize(11)
                for (row, col), cell in table.get_celld().items():
                    cell.set_edgecolor("#DCE1E7")
                    cell.set_linewidth(.6)
                    if row == 0:
                        cell.set_facecolor("#F0F3F6")
                        cell.get_text().set_fontweight("bold")
                    else:
                        cell.set_facecolor("white")
                        if col == 0:
                            cell.get_text().set_color(colors["Yash" if row == 1 else "Ron"])
                            cell.get_text().set_fontweight("bold")
            uncertainty = "Whiskers and brackets show 95% confidence intervals." if clinical else "Whiskers show 95% confidence intervals. Higher scores are better."
            fig.text(.065, .073, uncertainty, fontsize=11, color="#454B54")
            fig.text(.065, .035, "FHNN values are from Yash’s report. Software and numerical precision differ between runs.", fontsize=11, color="#454B54")
            stem = FIGURES[section]
            stem.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
            fig.savefig(stem.with_suffix(".svg"), facecolor="white", metadata={"Date": None})
            plt.close(fig)


def update_entry_points():
    replacements = {
        H / "README.md": ("Latest controlled comparison: [E19 shared-cfg36 HGCN and FHNN results](wiki/A2_E19_comparison_handoff.md).", "Main team comparison: [Yash’s reported FHNN result beside Ron’s HGCN result](wiki/A2_E19_team_comparison.md)."),
        WIKI / "index.md": ("Latest controlled comparison: [E19 HGCN versus FHNN under cfg36](A2_E19_comparison_handoff.md).", "Main team comparison: [Yash’s reported FHNN result beside Ron’s HGCN result](A2_E19_team_comparison.md)."),
        WIKI / "00_experiment_consolidation.md": ("Latest comparison: [E19 shared-cfg36 results and archival-reproduction notes](A2_E19_comparison_handoff.md).", "Main team comparison: [Yash’s reported FHNN result beside Ron’s HGCN result](A2_E19_team_comparison.md)."),
    }
    for path, (old, new) in replacements.items():
        text = path.read_text()
        assert old in text or new in text, path
        text = text.replace(old, new)
        while new + "\n\n" + new in text:
            text = text.replace(new + "\n\n" + new, new)
        path.write_text(text)
    path = WIKI / "00_experiment_consolidation.md"
    text = path.read_text()
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("| E19 |"):
            lines[i] = "| E19 | Match Yash’s final clinical protocol and retain his original reported result | Six-month BA: Yash’s reported FHNN 72.9%, Ron’s new HGCN 56.25%. Precision and software differ. Separate reruns remain diagnostic | [Team comparison](A2_E19_team_comparison.md), [rerun diagnostics](A2_E19_comparison_handoff.md) |"
    text = "\n".join(lines) + "\n"
    if "| E19: connection prediction |" not in text:
        marker = "| Aim 1 main result |"
        at = text.index(marker)
        rows = "| E19: connection prediction | [Poster PNG](../figures/A1_E19_connection_prediction.png), [SVG](../figures/A1_E19_connection_prediction.svg) | Yash’s reported FHNN versus new HGCN. All seven link metrics |\n"
        rows += "| E19: cognitive prediction | [Poster PNG](../figures/A2_E19_cognitive_prediction.png), [SVG](../figures/A2_E19_cognitive_prediction.svg) | Nine clinical classification metrics and three MoCA score metrics, 52 patients |\n"
        text = text[:at] + rows + text[at:]
    text = text.replace("Yash’s reported FHNN versus new HGCN. ROC-AUC |", "Yash’s reported FHNN versus new HGCN. All seven link metrics |")
    text = text.replace("Six-month impairment, balanced accuracy, 52 patients |", "Nine clinical classification metrics and three MoCA score metrics, 52 patients |")
    link = "[Poster Results, Conclusions, and Future Work](A2_E19_poster_sections.md)."
    if link not in text:
        text = text.replace("### Figure library", link + "\n\n### Figure library")
    path.write_text(text)


if __name__ == "__main__":
    main()
