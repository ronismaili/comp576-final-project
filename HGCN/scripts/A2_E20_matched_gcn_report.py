"""Report the matched GCN experiment and add it to the team poster figures."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from decimal import Decimal,ROUND_HALF_UP
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

H=Path(__file__).resolve().parents[1];ROOT=H.parent;W=H/'wiki';B=H/'results/matched_gcn_cfg36';P=H/'results/matched_cfg36'
REPORT=W/'A2_E20_three_model_comparison.md';POSTER=W/'A2_E20_poster_sections.md'
FIGURES={'link':H/'figures/A1_E20_three_model_comparison','clinical':H/'figures/A2_E20_three_model_comparison'}
TABLE_FIGURE=H/'figures/A2_E20_moca_score_table'
MODELS=['FHNN','HGCN','GCN'];COLORS={'FHNN':'#199980','HGCN':'#356DA8','GCN':'#C27824'}
CLINICAL=[('balanced_accuracy','Balanced\naccuracy'),('auc','ROC-AUC'),('f1_impaired','F1\n(impaired)'),('macro_f1','Macro-F1'),('sensitivity','Sensitivity'),('specificity','Specificity'),('ppv','Positive\npredictive value\n(PPV)'),('npv','Negative\npredictive value\n(NPV)'),('accuracy','Accuracy')]
LINK=[('roc_auc','ROC-AUC'),('ap','Average\nprecision'),('sensitivity','Sensitivity'),('specificity','Specificity'),('precision','Precision'),('f1','F1 score'),('accuracy','Accuracy')]
SCORES=[('mae','MAE, MoCA points'),('r2','R²'),('spearman','Spearman correlation')]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pct(x):return str(Decimal(str(100*x)).quantize(Decimal('.1'),rounding=ROUND_HALF_UP))
def one(df,**kv):
    for k,v in kv.items():df=df[df[k].eq(v)]
    assert len(df)==1,kv
    return df.iloc[0]
def triple(row):return [float(row.estimate),float(row.ci_lo),float(row.ci_hi)]


def data():
    sources={'fhnn_clinical':ROOT/'VCI_FHNN/results/aim2/final_model/final_model_metrics.csv','fhnn_link':ROOT/'VCI_FHNN/results/aim1/aim1_fhnn_summary.csv','fhnn_threshold':ROOT/'VCI_FHNN/results/aim1/aim1_threshold_metrics.csv','fhnn_sites':ROOT/'VCI_FHNN/results/aim2/final_model/final_model_by_site.csv','hgc_clinical':P/'clinical_metrics.csv','hgc_link':P/'aim1_metrics.csv','hgc_sites':P/'clinical_by_site.csv','hgc_inference':P/'permutation_summary.csv','gcn_clinical':B/'clinical_metrics.csv','gcn_link':B/'aim1_metrics.csv','gcn_sites':B/'clinical_by_site.csv','gcn_inference':B/'permutation_summary.csv'}
    frames={k:pd.read_csv(v) for k,v in sources.items()};a={'clinical':{},'link':{}}
    for metric,_ in CLINICAL+SCORES:
        a['clinical'][metric]={'FHNN':triple(one(frames['fhnn_clinical'],metric=metric)),'HGCN':triple(one(frames['hgc_clinical'],encoder='HGCN',metric=metric)),'GCN':triple(one(frames['gcn_clinical'],encoder='GCN',metric=metric))}
    for metric,_ in LINK:
        table=frames['fhnn_link'] if metric in ['roc_auc','ap'] else frames['fhnn_threshold']
        r=one(table,method='fhnn_tuned',subset='all')
        a['link'][metric]={'FHNN':[float(r[k]) for k in [metric,metric+'_ci_lo',metric+'_ci_hi']],'HGCN':triple(one(frames['hgc_link'],encoder='HGCN',subset='all',metric=metric)),'GCN':triple(one(frames['gcn_link'],encoder='GCN',subset='all',metric=metric))}
    tests={'FHNN':float(one(frames['fhnn_clinical'],metric='holm_p_ba').estimate),'HGCN':float(one(frames['hgc_inference'],encoder='HGCN',model='M4').holm_4),'GCN':float(one(frames['gcn_inference'],encoder='GCN',model='M4').holm_4)}
    sites=pd.concat([frames['fhnn_sites'].assign(encoder='FHNN'),frames['hgc_sites'][frames['hgc_sites'].encoder.eq('HGCN')],frames['gcn_sites']],ignore_index=True)
    return a,tests,sites,sources,frames


def render(a):
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':12,'svg.fonttype':'none'}):
        for section,metrics,title,subtitle,size in [('link',LINK,'Aim 1: Predicting brain connections','257 recordings from 185 people',(14,6.0)),('clinical',CLINICAL,'Aim 2: Predicting cognitive impairment','6-month outcome from 1-month recordings · 52 patients',(16,6.4))]:
            clinical=section=='clinical';fig,ax=plt.subplots(figsize=size)
            fig.subplots_adjust(left=.065,right=.99,bottom=.22 if clinical else .17,top=.78)
            fig.suptitle(title,fontsize=21,fontweight='bold',y=.97);fig.text(.53,.90,subtitle,ha='center',fontsize=13,color='#454B54')
            fig.legend(handles=[Patch(color=COLORS[m],label='FHNN (reported)' if m=='FHNN' else ('Euclidean GCN' if m=='GCN' else m)) for m in MODELS],loc='upper center',bbox_to_anchor=(.53,.87),ncol=3,frameon=False,fontsize=12)
            for model,offset in zip(MODELS,[-.26,0,.26]):
                for x,(metric,_) in enumerate(metrics):
                    value,lo,hi=[100*v for v in a[section][metric][model]]
                    ax.bar(x+offset,value,width=.24,color=COLORS[model],zorder=3)
                    ax.errorbar(x+offset,value,yerr=[[value-lo],[hi-value]],fmt='none',ecolor='#20252B',elinewidth=1.1,capsize=2.5,capthick=1.1,zorder=4)
                    ax.text(x+offset,hi+2.3,pct(a[section][metric][model][0]),ha='center',va='bottom',fontsize=9.5)
            ax.set_xlim(-.65,len(metrics)-.35);ax.set_ylim(0,108);ax.set_yticks([0,20,40,60,80,100]);ax.set_ylabel('Score (%)',fontsize=13)
            ax.set_xticks(range(len(metrics)),[label for _,label in metrics],fontsize=11);ax.tick_params(axis='x',length=0,pad=9);ax.tick_params(axis='y',length=0,pad=6)
            ax.yaxis.grid(True,color='#E6E9ED',linewidth=.7);ax.set_axisbelow(True);ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#AEB4BD')
            stem=FIGURES[section];fig.savefig(stem.with_suffix('.png'),dpi=300,facecolor='white');fig.savefig(stem.with_suffix('.svg'),facecolor='white',metadata={'Date':None});plt.close(fig)


def render_score_table(a):
    """Export the MoCA regression results independently of both bar charts."""
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':12,'svg.fonttype':'none'}):
        fig=plt.figure(figsize=(15,3.6))
        fig.suptitle('Six-month MoCA score prediction',fontsize=19,fontweight='bold',y=.96)
        fig.text(.5,.83,'Estimates [95% confidence intervals]',ha='center',fontsize=12,color='#454B54')
        ax=fig.add_axes([.04,.06,.92,.68]);ax.axis('off')
        rows=[]
        for model in MODELS:
            cells=['FHNN (reported)' if model=='FHNN' else ('Euclidean GCN' if model=='GCN' else model)]
            for metric,_ in SCORES:
                value,lo,hi=a['clinical'][metric][model]
                digits=2 if metric=='mae' else 3
                cells.append(f'{value:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]')
            rows.append(cells)
        table=ax.table(cellText=rows,
            colLabels=['Model','Mean absolute error\n(MoCA points, lower is better)','R²\n(higher is better)','Spearman correlation\n(higher is better)'],
            colWidths=[.20,.27,.25,.28],cellLoc='center',bbox=[0,0,1,1])
        table.auto_set_font_size(False);table.set_fontsize(11.5)
        for (row,col),cell in table.get_celld().items():
            cell.set_edgecolor('#DCE1E7');cell.set_linewidth(.6)
            cell.set_facecolor('#F0F3F6' if row==0 else 'white')
            if row==0:cell.get_text().set_fontweight('bold')
            elif col==0:
                cell.get_text().set_fontweight('bold')
                cell.get_text().set_color(COLORS[MODELS[row-1]])
        fig.savefig(TABLE_FIGURE.with_suffix('.png'),dpi=300,facecolor='white')
        fig.savefig(TABLE_FIGURE.with_suffix('.svg'),facecolor='white',metadata={'Date':None})
        plt.close(fig)


def poster(a,tests,sites):
    c,l=a['clinical'],a['link'];uth={m:int(one(sites,encoder=m,site='UTH').tp) for m in MODELS}
    text=f"""# Poster Results Conclusions and Future Work

[Figures and source tables](A2_E20_three_model_comparison.md)

## Results

**Aim 1: connection prediction.** Across 257 recordings from 185 people, ROC-AUC was {l['roc_auc']['FHNN'][0]:.3f} for reported FHNN, {l['roc_auc']['HGCN'][0]:.3f} for HGCN, and {l['roc_auc']['GCN'][0]:.3f} for GCN.
Average precision was {l['ap']['FHNN'][0]:.3f}, {l['ap']['HGCN'][0]:.3f}, and {l['ap']['GCN'][0]:.3f}, respectively.

**Aim 2: six-month cognitive prediction.** We predicted six-month Montreal Cognitive Assessment (MoCA) scores from one-month brain recordings for 52 patients.
Balanced accuracy was {pct(c['balanced_accuracy']['FHNN'][0])}% for reported FHNN, {pct(c['balanced_accuracy']['HGCN'][0])}% for HGCN, and {pct(c['balanced_accuracy']['GCN'][0])}% for GCN.
ROC-AUC was {c['auc']['FHNN'][0]:.3f}, {c['auc']['HGCN'][0]:.3f}, and {c['auc']['GCN'][0]:.3f}, respectively.
Mean absolute prediction errors were {c['mae']['FHNN'][0]:.2f}, {c['mae']['HGCN'][0]:.2f}, and {c['mae']['GCN'][0]:.2f} MoCA points.

Four-model corrected permutation p-values were {tests['FHNN']:.3f}, {tests['HGCN']:.3f}, and {tests['GCN']:.3f}, respectively.
This correction does not cover FHNN’s broader model search.
At UTH, the models identified {uth['FHNN']}, {uth['HGCN']}, and {uth['GCN']} of four impaired patients, respectively.

## Conclusions

Strong connection prediction did not guarantee reliable cognitive prediction.
The shared GCN and HGCN evaluation holds data, patient folds, feature count, and training settings fixed.
Reported FHNN uses different software and numerical precision, which limits conclusions about architecture alone.
Small samples, site differences, and model selection within the same cohort limit clinical generalisation.

## Future Work

- Repeat all models across random seeds with comparable tuning budgets.
- Validate on independent patients and assess transfer between hospitals.
- Test whether embeddings add information beyond one-month MoCA.
- Compare embedding dimensions and graph density under the same evaluation protocol.
"""
    POSTER.write_text(text)


def write_report(a,tests,sites,frames):
    fresh=pd.read_csv(P/'clinical_metrics.csv');paired=json.loads((B/'paired_comparison.json').read_text());manifest=json.loads((B/'manifest.json').read_text())
    lines=['# Matched GCN comparison with HGCN and reported FHNN','','[Poster text](A2_E20_poster_sections.md) | [Fixed protocol](A2_E20_matched_gcn_protocol.md) | [Consolidated record](00_experiment_consolidation.md)','',f'Status: completed training, 1,000 within-site permutations, independent replay, and a real restart. Date: {datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d")}.','','## Main team comparison','','Yash’s original FHNN results remain the reported reference. The new GCN run matches the current HGCN evaluation.','All methods use the same clinical population, patient folds, 52 functional regions, 104 clinical features, and ridge procedure.','Reported FHNN uses float32 and older software. GCN and HGCN use the same current float64 environment.','','| Method | Aim 1 ROC-AUC | Aim 1 AP | Six-month balanced accuracy | Six-month ROC-AUC | MAE, MoCA points |','|---|---:|---:|---:|---:|---:|']
    for m in MODELS:
        label='FHNN, original reported' if m=='FHNN' else m;lines.append(f'| {label} | {a["link"]["roc_auc"][m][0]:.3f} | {a["link"]["ap"][m][0]:.3f} | {pct(a["clinical"]["balanced_accuracy"][m][0])}% | {a["clinical"]["auc"][m][0]:.3f} | {a["clinical"]["mae"][m][0]:.3f} |')
    lines+=['','## What the new GCN run matches','','| Item | Shared rule |','|---|---|','| Inputs | Alpha band, 90 regions, top 200 binary connections, identity node features |','| Encoder and edge roles | Same patient train/validation/test assignments and identical fixed edge pairs |','| Capacity | Two layers, hidden width 128, two free embedding coordinates per region |','| Training | Same cfg36 values, seed zero, float64, Riemannian Adam, margin loss, and batch order |','| Decoder function | Learned Fermi–Dirac function, initial r 1 and t 0.5 |','| Geometry-specific distance | GCN uses squared Euclidean distance. Hyperbolic models use squared Lorentz chord distance |','| Clinical graph | Full first-visit graph, including all 200 edges |','| Functional regions | Same fixed union of 52 Baker-derived regions |','| Clinical features | 104 GCN coordinates or 104 hyperbolic tangent coordinates |','| Readout | Same scaler, ridge grid, inner three-fold MAE selection, target scaling, and impairment cutoffs |','| Clinical population | Same 52 patients, including 16 impaired patients |','| Inference | Same 2,000 patient bootstraps, 1,000 within-site score shuffles, and four-model Holm correction |','','GCN uses 11,908 parameters, versus 12,165 for HGCN and 12,169 for FHNN under this counting rule.','Equal hidden width and free dimension therefore give similar capacity, not identical parameter counts.','The Euclidean decoder does not clip or change the node coordinates.','Euclidean raw coordinates replace hyperbolic tangent coordinates. Euclidean norms and regional distances supply M1/M2 and M3.','','These settings transfer FHNN’s selected cfg36. They do not compare independently tuned optima for the three architectures.','','## All clinical metrics','','| Metric | Reported FHNN [95% interval] | HGCN [95% interval] | GCN [95% interval] |','|---|---|---|---|']
    names={'balanced_accuracy':'Balanced accuracy','auc':'ROC-AUC','f1_impaired':'F1, impaired','macro_f1':'Macro-F1','ppv':'PPV','npv':'NPV'}
    for metric,label in CLINICAL+SCORES:
        cells=[]
        for m in MODELS:
            v,lo,hi=a['clinical'][metric][m];cells.append(f'{v:.3f} [{lo:.3f}, {hi:.3f}]')
        lines.append('| '+names.get(metric,label.replace('\n',' '))+' | '+' | '.join(cells)+' |')
    lines+=['','## Four-model inference','','| Method | M4 adjusted permutation p |','|---|---:|']
    for m in MODELS:lines.append(f'| {m} | {tests[m]:.4f} |')
    lines+=['','These p-values test association within each method. They do not directly test whether one architecture outperforms another.','The original FHNN correction covers four models. It does not cover its broader post hoc model search.','','GCN retains all four procedures in the correction family. M4 remains the fixed headline procedure.','','| GCN procedure | BA | MAE | Raw p | Holm p |','|---|---:|---:|---:|---:|']
    for r in frames['gcn_inference'].itertuples():lines.append(f'| {r.model} | {pct(r.ba)}% | {r.mae:.3f} | {r.permutation_p:.4f} | {r.holm_4:.4f} |')
    lines+=['','## Shared environment check','','This supplementary table uses fresh float64 models in one environment. It does not replace Yash’s original reported result.','','| Fresh model | Balanced accuracy | ROC-AUC | MAE |','|---|---:|---:|---:|']
    for m in ['FHNN','HGCN','GCN']:
        df=frames['gcn_clinical'] if m=='GCN' else fresh
        row={key:one(df,encoder=m,metric=key).estimate for key in ['balanced_accuracy','auc','mae']}
        lines.append(f'| {m} | {pct(row["balanced_accuracy"])}% | {row["auc"]:.3f} | {row["mae"]:.3f} |')
    lines+=['','Paired differences below compare GCN with the fresh models, using the same patients and bootstrap resamples.','The intervals condition on saved models. They do not cover training-seed variation or earlier model selection.']
    for r in paired:lines+=['',f'{r["direction"]}: BA {r["ba_change"]*100:+.2f} percentage points, interval [{r["ba_ci"][0]*100:+.2f}, {r["ba_ci"][1]*100:+.2f}].',f'MAE change {r["mae_change"]:+.3f}, interval [{r["mae_ci"][0]:+.3f}, {r["mae_ci"][1]:+.3f}].']
    lines+=['','## Site results','','| Method | Site | Patients | Impaired | TN | FP | FN | TP | BA | ROC-AUC |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in MODELS:
        for r in sites[sites.encoder.eq(m)].itertuples():lines.append(f'| {m} | {r.site} | {r.n} | {r.n_impaired} | {r.tn} | {r.fp} | {r.fn} | {r.tp} | {pct(r.balanced_accuracy)}% | {r.auc:.3f} |')
    lines+=['','Mixed-site folds do not measure transfer to a new hospital. UTH has only four impaired patients in this task.','','## Aim 1 metrics','','Values average per-graph scores over the same 257 test recordings. Graph intervals do not include random-seed variation.','','| Metric | Reported FHNN | HGCN | GCN |','|---|---:|---:|---:|']
    for metric,label in LINK:lines.append('| '+label.replace('\n',' ')+' | '+' | '.join(f'{a["link"][metric][m][0]:.3f}' for m in MODELS)+' |')
    lines+=['','## Poster figures','','![Aim 1 comparison](../figures/A1_E20_three_model_comparison.png)','','[Aim 1 SVG](../figures/A1_E20_three_model_comparison.svg)','','![Aim 2 comparison](../figures/A2_E20_three_model_comparison.png)','','[Aim 2 SVG](../figures/A2_E20_three_model_comparison.svg)','','![MoCA score prediction table](../figures/A2_E20_moca_score_table.png)','','[Separate MoCA table SVG](../figures/A2_E20_moca_score_table.svg)','','All seven Aim 1 metrics and all nine clinical classification metrics remain visible.','The separate table contains MAE, R², and Spearman correlation. Whiskers and brackets show 95% intervals.','Bar scores use a 0–100% scale. ROC-AUC and average precision are ranking scores.','','## Evidence and limits','','The new run saved five GCN encoders, 20 outer clinical fits, and 1,000 complete four-model permutation rounds.','The independent audit re-encoded all five checkpoints, replayed 10,280 test-pair scores, and recomputed clinical intervals and corrected p-values.','A real restart preserved the completed scientific files. The test suite passed 70 tests before this run completed.','Original FHNN, HGCN, and Euclidean results remain unchanged. Private patient records remain in ignored result folders.','','The experiment uses one encoder seed and patients studied in earlier experiments. It is exploratory clinical evidence.','The original reported FHNN result uses older software and float32. It is not an exact shared-environment architecture comparison.','A comparison under one current environment appears separately above. No new tuning followed inspection of the GCN test results.','','- [Fixed GCN config](../config/A2_E20_matched_gcn.yaml)','- [GCN runner](../scripts/A2_E20_matched_gcn.py)','- [Independent validator](../scripts/A2_E20_validate_matched_gcn.py)','- [Yash’s original report](../../VCI_FHNN/deep_learning_wiki/wiki/final-model/final-model-report-concise.md)','- [Earlier Euclidean results](../../euclidean_gcn/RESULTS.md)','- [GCN clinical aggregate](../results/matched_gcn_cfg36/clinical_metrics.csv)','- [GCN inference](../results/matched_gcn_cfg36/permutation_summary.csv)','- [GCN Aim 1 aggregate](../results/matched_gcn_cfg36/aim1_metrics.csv)']
    REPORT.write_text('\n'.join(lines)+'\n')


def update_entries(a):
    targets=[H/'README.md',W/'index.md',W/'00_experiment_consolidation.md']
    for p in targets:
        text=p.read_text();lines=text.splitlines()
        for i,line in enumerate(lines):
            if line.startswith('Main team comparison:'):
                prefix='wiki/' if p==H/'README.md' else ''
                lines[i]=f'Main team comparison: [Reported FHNN, matched HGCN, and matched GCN]({prefix}A2_E20_three_model_comparison.md).'
        text='\n'.join(lines)+'\n'
        text=text.replace('E1–E19','E1–E20')
        text=text.replace('Latest follow-up snapshot: **2026-12-05**.', 'Latest follow-up snapshot: **'+datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d')+'**.')
        if p==W/'00_experiment_consolidation.md':
            text=text.replace('The latest recorded HGCN suite passed 66 tests.','The latest recorded HGCN suite passed 70 tests.')
            if '| E20 |' not in text:
                marker='| E19 |';at=text.index('\n',text.index(marker))
                row=f'| E20 | Match the Euclidean GCN to the E19 data, free dimensions, 52-region readout, and inference | GCN six-month BA {pct(a["clinical"]["balanced_accuracy"]["GCN"][0])}%. Same current float64 environment as HGCN. Reported FHNN stays visible | [Three-model report](A2_E20_three_model_comparison.md), [protocol](A2_E20_matched_gcn_protocol.md) |'
                text=text[:at]+'\n'+row+text[at:]
            text=text.replace('[Poster Results, Conclusions, and Future Work](A2_E19_poster_sections.md).','[Poster Results, Conclusions, and Future Work](A2_E20_poster_sections.md).')
            if '| E20: connection prediction |' not in text:
                at=text.index('| E19: connection prediction |')
                rows='| E20: connection prediction | [Poster PNG](../figures/A1_E20_three_model_comparison.png), [SVG](../figures/A1_E20_three_model_comparison.svg) | Three models, all seven connection metrics |\n| E20: cognitive prediction | [Poster PNG](../figures/A2_E20_three_model_comparison.png), [SVG](../figures/A2_E20_three_model_comparison.svg) | Three models, nine classification metrics, three MoCA score metrics |\n'
                text=text[:at]+rows+text[at:]
        if p==W/'00_experiment_consolidation.md':
            text=text.replace('Three models, nine classification metrics, three MoCA score metrics |','Three models, all nine classification metrics |')
            if '| E20: MoCA score table |' not in text:
                marker='| E20: cognitive prediction |';at=text.index('\n',text.index(marker))
                row='| E20: MoCA score table | [PNG](../figures/A2_E20_moca_score_table.png), [SVG](../figures/A2_E20_moca_score_table.svg) | Separate MAE, R², and Spearman table for all three models |'
                text=text[:at]+'\n'+row+text[at:]
        p.write_text(text)


def main():
    for name in ['audit.json','independent_validation.json','resume_validation.json']:assert json.loads((B/name).read_text())['status']=='passed'
    protocol=W/'A2_E20_matched_gcn_protocol.md';text=protocol.read_text()
    if 'Status: completed.' not in text:
        text=text.replace('# E20 matched Euclidean GCN protocol\n', '# E20 matched Euclidean GCN protocol\n\nStatus: completed. [Read the results](A2_E20_three_model_comparison.md).\n');protocol.write_text(text)
    a,tests,sites,sources,frames=data();before={str(p.relative_to(ROOT)):sha(p) for p in sources.values()}
    render(a);render_score_table(a);poster(a,tests,sites);write_report(a,tests,sites,frames);update_entries(a)
    assert before=={str(p.relative_to(ROOT)):sha(p) for p in sources.values()}
    outputs=[REPORT,POSTER,Path(__file__)]+[stem.with_suffix(ext) for stem in [*FIGURES.values(),TABLE_FIGURE] for ext in ['.png','.svg']]
    (B/'report_provenance.json').write_text(json.dumps(dict(status='passed',inputs_unchanged=before,outputs_sha256={str(p.relative_to(ROOT)):sha(p) for p in outputs},numeric_values=a,models_retrained_by_reporting=False),indent=2)+'\n')
    print('Saved E20 three-model report, poster sections, and full-metric figures.')

if __name__=='__main__':main()
