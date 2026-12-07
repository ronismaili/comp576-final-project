"""Publish the E19 comparison and precision-reproduction notes after audits."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,hashlib
import pandas as pd
H=Path(__file__).resolve().parents[1];B=H/'results/matched_cfg36';W=H/'wiki'

def one(df,**kv):
 for k,v in kv.items():df=df[df[k].eq(v)]
 assert len(df)==1,kv
 return df.iloc[0]

def render_comparison(cm):
 """Render the fixed metrics with a shared legend and explicit precision."""
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.patches import Patch
 a1=pd.read_csv(B/'aim1_metrics.csv')
 colors={'FHNN':'#199980','HGCN':'#356DA8'}
 fig,axes=plt.subplots(2,1,figsize=(13,9))
 fig.subplots_adjust(hspace=.55,bottom=.14,top=.80,left=.10,right=.97)
 panels=[(cm,['balanced_accuracy','auc','f1_impaired','macro_f1','sensitivity','specificity','ppv','npv','accuracy'],['BA','ROC-AUC','F1\nimpaired','Macro-F1','Sensitivity','Specificity','PPV','NPV','Accuracy']),
         (a1[a1.subset.eq('all')],['roc_auc','ap','sensitivity','specificity','precision','f1','accuracy'],['ROC-AUC','AP','Sensitivity','Specificity','Precision','F1','Accuracy'])]
 for ax,(df,metrics,labels) in zip(axes,panels):
  for family,offset in [('FHNN',-.19),('HGCN',.19)]:
   for j,metric in enumerate(metrics):
    r=one(df,encoder=family,metric=metric)
    ax.bar(j+offset,r.estimate,.36,color=colors[family])
    ax.errorbar(j+offset,r.estimate,yerr=[[max(0,r.estimate-r.ci_lo)],[max(0,r.ci_hi-r.estimate)]],fmt='none',color='#333333',capsize=3,lw=1)
    ax.text(j+offset,r.ci_hi+.025,f'{r.estimate:.2f}',ha='center',fontsize=8)
  ax.set_xticks(range(len(labels)),labels)
  ax.set_ylim(0,1.10)
  ax.set_yticks([0,.2,.4,.6,.8,1])
  ax.spines[['top','right']].set_visible(False)
  ax.set_ylabel('Metric value')
 axes[0].set_title('A. Six-month MoCA class | 52 patients, 16 impaired | ridge, 52 ROIs, 104 tangent features',loc='left',fontsize=10)
 axes[1].set_title('B. Link prediction | mean across 257 test graphs | matched cfg36 encoders',loc='left',fontsize=10)
 fig.suptitle('Fresh FHNN and HGCN: shared cfg36, float64',fontsize=18,fontweight='bold',y=.97)
 fig.text(.10,.91,'Same data, folds, training settings, link decoder, regional readout, and clinical evaluation.',fontsize=10)
 fig.legend(handles=[Patch(color=colors[f],label=f) for f in ['FHNN','HGCN']],loc='upper center',bbox_to_anchor=(.52,.89),ncol=2,frameon=False)
 fig.text(.10,.065,'Whiskers: 95% intervals. Panel A resamples patients. Panel B resamples graphs.',fontsize=10)
 fig.text(.10,.035,'FHNN-selected settings, reused cohort, one seed. This is an exploratory comparison.',fontsize=10)
 fig.savefig(W/'A2_E19_matched_cfg36_results.png',dpi=180)
 plt.close(fig)

def main():
 for file in ['audit.json','independent_validation.json','resume_validation.json']:assert json.loads((B/file).read_text())['status']=='passed'
 cm=pd.read_csv(B/'clinical_metrics.csv');fp32=pd.read_csv(B/'reference_fhnn_float32/m4_metrics.csv');archive=pd.read_csv(H.parent/'VCI_FHNN/results/aim2/final_model/final_model_metrics.csv');tests=pd.read_csv(B/'permutation_summary.csv');pair=json.loads((B/'paired_comparison.json').read_text());manifest=json.loads((B/'manifest.json').read_text());now=datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d')
 values=[]
 for family in ['HGCN','FHNN']:
  row={m:one(cm,encoder=family,metric=m).estimate for m in ['balanced_accuracy','auc','mae']};values.append(dict(label=family+' fresh, matched float64',**row))
 for df,label in [(fp32,'FHNN fresh, original float32'),(archive,'FHNN archived, original environment')]:values.append(dict(label=label,**{m:one(df,metric=m).estimate for m in ['balanced_accuracy','auc','mae']}))
 lines=['# E19: separate FHNN and HGCN rerun diagnostics','','[Full matched report](A2_E19_matched_cfg36_results.md) | [Fixed protocol](A2_E19_matched_cfg36_protocol.md) | [Consolidated record](00_experiment_consolidation.md)','',f'Status: completed training, inference, independent replay, and restart checks. Date: {now}.','','## Main team comparison','','Use the [team comparison](A2_E19_team_comparison.md) for Yash’s original reported result beside Ron’s HGCN result.','The tables below document separate rerun diagnostics. They do not replace Yash’s original result.','','## Rerun diagnostics and the original reference','','| Run | Six-month BA | ROC-AUC | MAE |','|---|---:|---:|---:|']
 for v in values:lines.append(f'| {v["label"]} | {v["balanced_accuracy"]:.1%} | {v["auc"]:.3f} | {v["mae"]:.3f} |')
 lines += ['', '**The first two rows form a separate shared-environment diagnostic.**','They share data, folds, the cfg36 settings, numerical precision, link decoder, feature helper, ridge fitting, and evaluation.','The final two rows examine archival reproduction. They provide reproduction context for the fresh float64 diagnostic.','','The new float32 FHNN run did not reproduce the archived 72.9% BA exactly.','The original checkpoints and cached embeddings were unavailable. The current software versions differ from those in Yash’s report.','We did not change settings or select another seed to recover the archived score.','','## Why precision changed','','The initial HGCN float32 run failed the hyperboloid-validity check before any clinical evaluation.','We preserved the failed run, source snapshot, and error log. It supplies no accepted comparison checkpoint.','The primary comparison therefore trains both encoders in float64. A separate FHNN float32 run checks the original precision.','','This makes the primary pair comparable within one environment. It does not exactly reproduce the original software environment.','','## Fresh float64 clinical inference','','| Encoder | Raw M4 BA p | Holm p, four models |','|---|---:|---:|']
 for family in ['HGCN','FHNN']:
  r=one(tests,encoder=family,model='M4');lines.append(f'| {family}, float64 | {r.permutation_p:.4f} | {r.holm_4:.4f} |')
 lines += ['',f'HGCN minus fresh FHNN BA: {pair["ba_change"]*100:+.2f} percentage points, interval [{pair["ba_ci"][0]*100:+.2f}, {pair["ba_ci"][1]*100:+.2f}].','The interval describes paired patient resampling. It is not a formal test of encoder superiority.','The archived permutation p-value and Holm result do not transfer to either new run.','The float32 reproduction check reports observed metrics only. It does not inherit the archived significance.','','## Software scope','','| Package | Current shared environment | Archived report |','|---|---|']
 old={'torch':'2.5.1 CPU','scikit-learn':'1.7.0','numpy':'1.26.4','scipy':'1.10.1','pandas':'2.3.0'}
 for name,previous in old.items():lines.append(f'| {name} | {manifest["versions"][name]} | {previous} |')
 lines+=['','The current primary pair uses float64. The archived run and separate reproduction reference use float32.','Only the observed model implementations match exactly in the parity test. This does not prove identical training trajectories across environments.','','## Poster handoff','','- Use Yash’s original reported result and Ron’s HGCN result in the team comparison.','- Label precision and software differences beside that comparison.','- State that cfg36 came from FHNN tuning. This run does not compare equal-budget tuned optima.','- Keep the reused-cohort, post hoc selection, single-seed, and site limits visible.','','All six-month rows use 52 patients, including 16 impaired patients. No clinical covariate enters these brain-only predictors.','The [rerun comparison figure](A2_E19_matched_cfg36_results.png) uses the fresh float64 pair only.','','## Validation','','The recorded test suite passed 66 tests. Native FHNN initialization, forward output, and decoder output passed parity tests.','The primary audit replayed 40 observed outer predictor fits and a complete permutation for each encoder.','The independent audit re-encoded all ten primary checkpoints and replayed their Aim 1 pair scores.','A real restart preserved the completed scientific job files. The original tracked and protected result files remained unchanged.','','The run saved 1,000 four-model permutations per primary encoder. It also saved five separate float32 FHNN checkpoints.','Private subject-level files remain in ignored result folders.','','Rebuild this handoff after the primary runner and audits complete:','','```bash','uv run python HGCN/scripts/A2_E19_comparison_handoff.py','```']
 (W/'A2_E19_comparison_handoff.md').write_text('\n'.join(lines)+'\n')
 protocol=W/'A2_E19_matched_cfg36_protocol.md';text=protocol.read_text().replace('Status: implementation checks passed. Encoder training and evaluation are in progress.','Status: completed matched comparison, separate precision reproduction, inference, and audits.\n\n[Read the completed results](A2_E19_matched_cfg36_results.md) and [reproduction notes](A2_E19_comparison_handoff.md).');protocol.write_text(text)
 master=W/'00_experiment_consolidation.md';text=master.read_text();text=text.replace('The latest recorded HGCN suite passed 59 tests.','The latest recorded HGCN suite passed 66 tests.');text=text.replace('**Snapshot: 2026-12-05.','**Snapshot: '+now+'.').replace('E1–E18','E1–E19')
 if '| E19 |' not in text:
  insert=f'| E19 | Transfer Yash’s Alpha cfg36 settings to both encoders, with identical clinical pipeline and inference | Matched float64 M4 BA: HGCN {values[0]["balanced_accuracy"]:.1%}, fresh FHNN {values[1]["balanced_accuracy"]:.1%}. Original-precision FHNN rerun {values[2]["balanced_accuracy"]:.1%}, archived FHNN {values[3]["balanced_accuracy"]:.1%}. Reproduction and precision limits apply | [Matched report](A2_E19_matched_cfg36_results.md), [handoff](A2_E19_comparison_handoff.md) |'
  target='| E18 |';a=text.index(target);end=text.index('\n',a);text=text[:end]+ '\n'+insert+text[end:]
 banner='Main team comparison: [Yash’s reported FHNN result beside Ron’s HGCN result](A2_E19_team_comparison.md).'
 if banner not in text:text=text.replace('## 1. Findings',banner+'\n\n## 1. Findings')
 master.write_text(text)
 index=W/'index.md';text=index.read_text();link='Main team comparison: [Yash’s reported FHNN result beside Ron’s HGCN result](A2_E19_team_comparison.md).'
 if link not in text:text=text.replace('## Start here',link+'\n\n## Start here')
 text=text.replace('Aim 2 E1–E18','Aim 2 E1–E19');index.write_text(text)
 readme=H/'README.md';text=readme.read_text();link='Main team comparison: [Yash’s reported FHNN result beside Ron’s HGCN result](wiki/A2_E19_team_comparison.md).'
 if link not in text:text=text.replace('## Experiment order',link+'\n\n## Experiment order')
 readme.write_text(text)
 render_comparison(cm)
 import importlib.util
 spec=importlib.util.spec_from_file_location('team_comparison_report',H/'scripts/A2_E19_team_comparison_report.py')
 team=importlib.util.module_from_spec(spec);spec.loader.exec_module(team);team.main()
 records={str(p.relative_to(H.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [W/'A2_E19_comparison_handoff.md',W/'A2_E19_matched_cfg36_results.md',W/'A2_E19_matched_cfg36_results.png',Path(__file__)]}
 (B/'handoff_provenance.json').write_text(json.dumps(records,indent=2)+'\n')
 print('E19 reproduction notes and documentation entry points saved')

if __name__=='__main__':main()
