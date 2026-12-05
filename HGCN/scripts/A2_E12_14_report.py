"""Build the audited E12-E14 reports and update the HGCN wiki entry points."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,re
import numpy as np
import pandas as pd
import A2_E12_14_prediction_studies as e

W=e.HERE/'wiki'

def interval(r,prefix='ba',percent=True):
    lo,hi=r[prefix+'_ci_lo'],r[prefix+'_ci_hi']
    return f'{lo:.1%}–{hi:.1%}' if percent else f'{lo:.2f}–{hi:.2f}'

def row(df,**match):
    out=df
    for k,v in match.items():out=out[out[k].eq(v)]
    if len(out)!=1:raise ValueError(f'Ambiguous result: {match}')
    return out.iloc[0]

def paragraphs(text):
    out=[]
    for b in text.split('\n\n'):
        if b.startswith(('#','|','-','```','![')):out.append(b);continue
        part=[];count=0
        for line in b.splitlines():
            n=len(re.findall(r'[.!?](?:\s|$)',line))
            if part and count+n>6:out.append('\n'.join(part));part=[];count=0
            part.append(line);count+=n
        if part:out.append('\n'.join(part))
    return '\n\n'.join(out)

def figures(data):
    import matplotlib.pyplot as plt
    titles={'M3':'M3: geodesic SVM','M1':'M1: radii + RF','M4':'M4: tangent + linear model','M2':'M2: radii + RBF-SVM'}
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),sharex=True)
    for ax,band in zip(axes,['Alpha','Theta']):
        for j,m in enumerate(e.MODELS):
            for proc,offset,color in [('shared',-.12,'#8794a6'),('sweep',.12,'#2863a8')]:
                r=row(data['E12'],band=band,source='hgcn',model=m,procedure=proc)
                ax.errorbar(100*r.balanced_accuracy,j+offset,xerr=[[100*(r.balanced_accuracy-r.ba_ci_lo)],[100*(r.ba_ci_hi-r.balanced_accuracy)]],fmt='o',color=color,capsize=3,label=('Original shared procedure' if proc=='shared' else 'Tuned inside training folds') if j==0 else None)
        r=row(data['E12'],band=band,source='hgcn',model='selector')
        ax.errorbar(100*r.balanced_accuracy,4,xerr=[[100*(r.balanced_accuracy-r.ba_ci_lo)],[100*(r.ba_ci_hi-r.balanced_accuracy)]],fmt='D',color='#2863a8',capsize=3)
        ax.set_yticks(range(5),[titles[m] for m in e.MODELS]+['Training-only family selector']);ax.invert_yaxis();ax.axvline(50,ls='--',color='gray');ax.set_xlim(0,100);ax.set_xlabel('Balanced accuracy (%)');ax.set_title(band)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.04),ncol=2,fontsize=9);fig.suptitle('E12: one-month classification — dots and 95% patient intervals');fig.tight_layout()
    savefig(fig,'E12')
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),sharex=True)
    for ax,band in zip(axes,['Alpha','Theta']):
        cases=[('Carry forward one-month score',row(data['E13'],model='carry'),'#8794a6'),('Linear model: one-month MoCA',row(data['E13'],model='linear'),'#8794a6'),('Training mean',row(data['E13'],model='mean'),'#8794a6'),('Tuned MoCA-only selector',row(data['E13'],band='clinical',source='moca',model='selector'),'#8794a6'),('Graph-only selector',row(data['E13'],band=band,source='hgcn',model='selector'),'#2863a8'),('Graph + MoCA selector',row(data['E13'],band=band,source='plus_moca',model='selector'),'#c36f29')]
        for j,(label,r,color) in enumerate(cases):ax.errorbar(r.mae,j,xerr=[[r.mae-r.mae_ci_lo],[r.mae_ci_hi-r.mae]],fmt='o',color=color,capsize=3)
        ax.set_yticks(range(len(cases)),[c[0] for c in cases]);ax.invert_yaxis();ax.set_xlim(0,4.5);ax.set_xlabel('MAE in MoCA points (lower is better)');ax.set_title(band)
    fig.suptitle('E13: six-month score prediction from one-month inputs — 95% patient intervals');fig.tight_layout();savefig(fig,'E13')
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for j,task in enumerate(['current','moca6m']):
        for ax,band in zip(axes[j],['Alpha','Theta']):
            allrow=row(data['E12'] if task=='current' else data['E13'],task=task,band=band,source='hgcn',model='M4',procedure='shared')
            cases=[('Shared M4: all 90 regions',allrow)]
            for mode,label in [('subnet_means','Shared M4: 8 network means'),('subnet_regions','Shared M4: 52 network regions')]:cases.append((label,row(data['E14'],task=task,band=band,model='M4',procedure='shared',mode=mode)))
            cases.append(('Training-only model/mode selector',row(data['E14'],task=task,band=band,model='selector')))
            for i,(label,r) in enumerate(cases):
                value=100*r.balanced_accuracy if task=='current' else r.mae;lo=100*r.ba_ci_lo if task=='current' else r.mae_ci_lo;hi=100*r.ba_ci_hi if task=='current' else r.mae_ci_hi
                ax.errorbar(value,i,xerr=[[value-lo],[hi-value]],fmt='D' if i==3 else 'o',color='#c36f29' if i==3 else '#2863a8',capsize=3)
            ax.set_yticks(range(4),[c[0] for c in cases]);ax.invert_yaxis();ax.set_title(f'{band}: '+('one-month classification' if task=='current' else 'six-month score prediction'))
            if task=='current':ax.set_xlim(0,100);ax.axvline(50,ls='--',color='gray');ax.set_xlabel('Balanced accuracy (%)')
            else:ax.set_xlim(0,4.5);ax.set_xlabel('MAE in MoCA points (lower is better)')
    fig.suptitle('E14: functional-network readouts — dots and 95% patient intervals');fig.tight_layout();savefig(fig,'E14')

def savefig(fig,exp):
    import matplotlib.pyplot as plt
    fig.savefig(e.BASE/exp/'results.png',dpi=160,bbox_inches='tight');fig.savefig(W/f'{e.NAMES[exp]}_results.png',dpi=160,bbox_inches='tight');plt.close(fig)

def main():
    for p in ['audit.json','independent_validation.json','resume_validation.json']:
        o=json.loads((e.BASE/p).read_text())
        assert (all(x['status']=='passed' for x in o) if isinstance(o,list) else o['status']=='passed')
    data={x:pd.read_csv(e.BASE/x/'summary.csv') for x in e.NAMES}
    now=datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M %Z')
    # Full-region rows remain separate reference artifacts for the E14 comparison.
    full=pd.concat([data['E12'],data['E13']]);full=full[full.source.eq('hgcn')&full.model.isin(e.MODELS)]
    full.to_csv(e.BASE/'E14/full_region_references.csv',index=False)
    comparison=[]
    for task,band,model,proc in __import__('itertools').product(['current','moca6m'],['Alpha','Theta'],e.MODELS,['shared','sweep']):
        f=row(full,task=task,band=band,model=model,procedure=proc)
        means=row(data['E14'],task=task,band=band,model=model,procedure=proc,mode='subnet_means')
        regions=row(data['E14'],task=task,band=band,model=model,procedure=proc,mode='subnet_regions')
        comparison.append(dict(task=task,band=band,model=model,procedure=proc,full_ba=f.balanced_accuracy,means_ba=means.balanced_accuracy,regions_ba=regions.balanced_accuracy,full_mae=f.get('mae',np.nan),means_mae=means.get('mae',np.nan),regions_mae=regions.get('mae',np.nan)))
    comp=pd.DataFrame(comparison);comp.to_csv(e.BASE/'E14/feature_comparison.csv',index=False)
    selections=[];budget=[]
    for exp in e.NAMES:
        for s in e.specifications(exp):
            for fold in range(1,6):
                p=e.BASE/exp/'jobs'/s['id']/f'fold{fold}'/'final';c=json.loads((p/'selection.json').read_text())
                budget.append(dict(experiment=exp,task=s['task'],band=s['band'],source=s['source'],mode=s['mode'],model=s['model'],procedure=s['procedure'],fold=fold,n_candidates=c.get('n_candidates')))
        for directory in (e.BASE/exp/'selectors').iterdir():
            for c in json.loads((directory/'choices.json').read_text()):
                s=next(s for s in e.specifications(c['experiment']) if s['id']==c['spec'])
                selections.append(dict(experiment=exp,selector=directory.name,fold=c['fold'],selected_mode=s['mode'],selected_model=s['model'],selected_parameters=json.dumps(c['selection']['params'],sort_keys=True)))
    pd.DataFrame(budget).to_csv(e.BASE/'search_budget.csv',index=False);pd.DataFrame(selections).to_csv(e.BASE/'training_selector_choices.csv',index=False)
    lines=['# E12-E14: Aim 2 follow-up findings','', '[Wiki home](index.md) | [Fixed execution protocol](A2_E12_14_execution_protocol.md)','',f'Status: completed experiments, independent audits, and restart checks. Snapshot: **{now}**.','',
           '## What changed','',
           'E12 tuned patient classifiers while keeping the original HGCN encoders frozen.',
           'E13 predicted six-month MoCA from visit-1 information. It compared graph features, one-month MoCA, and their combination.',
           'E14 compared all regions with functional-network means and selected regional features.','',
           'The studies completed 635 outer-fold jobs. Each sweep selected parameters using inner training predictions only.',
           'The training selectors also chose model families, and E14 feature modes, inside the outer training folds.',
           'We did not select a headline model by maximizing outer evaluation scores.','',
           'These studies remain exploratory. We ran no new permutation tests for the expanded searches.',
           'Existing fixed-method p-values do not validate the new tuned procedures.','',
           '## E12: one-month classification','',
           'The task uses 71 VCI patients: 42 normal and 29 impaired. BA means balanced accuracy.',
           'The selector chooses a model family and its parameters from each outer training partition.','',
           '| Band | Original primary M3 BA | Tuned HGCN training-selector BA | 95% patient interval | Selector AUC |','|---|---:|---:|---|---:|']
    e12_find=[]
    for band in ['Alpha','Theta']:
        old=row(data['E12'],band=band,source='hgcn',model='M3',procedure='shared');sel=row(data['E12'],band=band,source='hgcn',model='selector')
        lines.append(f'| {band} | {old.balanced_accuracy:.1%} | {sel.balanced_accuracy:.1%} | {interval(sel)} | {sel.auc:.3f} |')
        e12_find.append(f'The {band} training-only HGCN selector reached {sel.balanced_accuracy:.1%} BA, with a patient interval of {interval(sel)}.')
    lines += ['',
              'The original primary method is a fixed reference. The selector represents a different, training-only model-selection procedure.',
              'The detailed report also includes every individual model, matched raw-PLV and degree controls, and paired changes.',
              '[E12 report](A2_E12_classifier_sweep_results.md) contains the complete results.','',
              '## E13: six-month score prediction','',
              'The task uses 52 paired patients, including 16 impaired patients at six months.',
              'Each graph input comes from visit 1. Six-month scans never enter the predictive features.',
              'Primary selection minimizes inner MAE. Lower MAE means smaller errors in MoCA points.',
              'The impairment category is secondary. Its shared rule thresholds predicted scores at 25.5.','',
              '| Band | Procedure | MAE | 95% patient interval | R² | Spearman | Secondary BA |','|---|---|---:|---|---:|---:|---:|']
    clinical=row(data['E13'],band='clinical',source='moca',model='selector')
    carry=row(data['E13'],model='carry');linear=row(data['E13'],model='linear');mean=row(data['E13'],model='mean')
    clinical_rows=[('clinical','Carry forward one-month score',carry),('clinical','Linear regression on one-month MoCA',linear),('clinical','Tuned MoCA-only selector',clinical),('clinical','Training mean',mean)]
    regrows=list(clinical_rows)
    for band in ['Alpha','Theta']:
        for source,label in [('hgcn','Tuned graph-only selector'),('plus_moca','Tuned graph + MoCA selector')]:regrows.append((band,label,row(data['E13'],band=band,source=source,model='selector')))
    for band,label,r in regrows:
        rho='—' if pd.isna(r.spearman) else f'{r.spearman:.3f}'
        lines.append(f'| {band} | {label} | {r.mae:.2f} | {interval(r,"mae",False)} | {r.r2:.3f} | {rho} | {r.balanced_accuracy:.1%} |')
    lines += ['',
              'The MoCA-only and graph-plus-MoCA selectors use the same four model families where applicable.',
              'Combined M3 adds a fixed scaled MoCA-distance term to the graph distance. Other combined models append the one-month score.','',
              '### Does the embedding add to one-month MoCA?','',
              'The following paired changes compare combined inputs with the MoCA-only selector and the two simple clinical references.',
              'Negative MAE changes favor adding the embeddings. BA changes use percentage points. Intervals condition on saved fitted procedures.','',
              '| Band | Reference | MAE change | 95% paired interval | BA change, pp | 95% interval, pp |','|---|---|---:|---|---:|---|']
    paired13=pd.read_csv(e.BASE/'E13/paired_differences.csv');e13_find=[]
    for band in ['Alpha','Theta']:
        sel=row(data['E13'],band=band,source='plus_moca',model='selector')
        for label,ref in [('MoCA-only selector',clinical),('Linear MoCA reference',linear),('Carry forward',carry)]:
            d=row(paired13,id=sel.id,reference=ref.id)
            lines.append(f'| {band} | {label} | {d.mae_change:+.3f} | [{d.mae_ci_lo:+.3f}, {d.mae_ci_hi:+.3f}] | {100*d.ba_change:+.1f} | [{100*d.ba_ci_lo:+.1f}, {100*d.ba_ci_hi:+.1f}] |')
        d=row(paired13,id=sel.id,reference=linear.id)
        e13_find.append(f'{band} combined-input MAE was {sel.mae:.2f}. Its paired change against linear MoCA prediction was {d.mae_change:+.2f} points [{d.mae_ci_lo:+.2f}, {d.mae_ci_hi:+.2f}].')

    lines += ['',
              'The bootstrap does not correct earlier adaptive exploration or model-training randomness. These comparisons need independent replication.',
              '[E13 report](A2_E13_six_month_prediction_results.md) contains all regressors, class metrics, references, and paired comparisons.','',
              '## E14: functional subnetworks','',
              'Yash\'s unchanged mapping defines eight overlapping networks across 52 distinct AAL regions.',
              'Subnetwork means contain eight radii and 16 tangent coordinates. Restricted-region features retain 52 radii and 104 tangent coordinates.',
              'The graph encoder stays unchanged. These are readout comparisons after embedding.','',
              '### Training-only choice of model family and feature mode','',
              '| Task | Band | Full-region selector BA | Feature-mode selector BA | Full-region MAE | Feature-mode MAE |','|---|---|---:|---:|---:|---:|']
    e14_find=[]
    for task in ['current','moca6m']:
        old=data['E12' if task=='current' else 'E13']
        for band in ['Alpha','Theta']:
            f=row(old,task=task,band=band,source='hgcn',model='selector');r=row(data['E14'],task=task,band=band,source='hgcn',model='selector')
            fm='—' if task=='current' else f'{f.mae:.2f}';rm='—' if task=='current' else f'{r.mae:.2f}'
            lines.append(f'| {task} | {band} | {f.balanced_accuracy:.1%} | {r.balanced_accuracy:.1%} | {fm} | {rm} |')
            e14_find.append(f'{task}, {band}: the feature-mode selector reached {r.balanced_accuracy:.1%} BA'+('.' if task=='current' else f' and {r.mae:.2f} MAE.'))
    fixed=row(data['E14'],task='moca6m',band='Alpha',source='hgcn',mode='subnet_regions',model='M4',procedure='shared')
    old=row(data['E13'],task='moca6m',band='Alpha',source='hgcn',mode='all',model='M4',procedure='shared')
    paired14=pd.read_csv(e.BASE/'E14/paired_differences.csv');delta=row(paired14,id=fixed.id,reference=old.id)
    lines += ['',f'The shared Alpha M4 regional readout reached {fixed.balanced_accuracy:.1%} six-month BA, compared with {old.balanced_accuracy:.1%} for all regions.',
              f'The paired increase was {100*delta.ba_change:.2f} percentage points, with an interval of [{100*delta.ba_ci_lo:.2f}, {100*delta.ba_ci_hi:.2f}].',
              f'Its MAE was {fixed.mae:.2f} points, compared with {linear.mae:.2f} for linear prediction from one-month MoCA.',
              'The paired improvement remains uncertain. This fixed-method point score does not replace the training-only selector.']
    lines += ['',
              'This selector chooses among full regions, subnetwork means, and restricted regions within each training partition.',
              'A separate table compares each fixed model family across all three feature modes. It does not select a winner from outer scores.',
              '[E14 report](A2_E14_functional_subnetworks_results.md) contains that comparison and the complete individual procedures.','',
              '## How to interpret the findings','',
              'The one-month and six-month tasks contain different patient subsets and predict different outcomes. Their BA values are not a direct improvement comparison.',
              'Higher six-month BA does not necessarily mean smaller score errors. We report both outcomes and select regressors by MAE.',
              'A confidence interval above or below a reference is descriptive here. It does not provide correction for the expanded experiment family.',
              'Frozen representations make inner selection conditional on the outer encoder. The encoders did not exclude every inner validation patient from pretraining.',
              'These patient folds concern the two known sites. Generalization to another hospital remains untested.','',
              '## Completion and validation','',
              '- All 635 outer-fold predictions passed replay and patient-role checks.',
              '- Every saved inner candidate passed its signature, metric, and training-role checks.',
              '- Independent checks repeated the selected inner searches and verified subnetwork reductions and clinical references.',
              '- A real restart reused all completed candidates and folds. Saved job bytes and modification times stayed unchanged.',
              '- The original Aim 1 training artifacts stayed unchanged.',
              '- All 51 project tests passed. STE-flavored documentation uses aggregate results only.','',
              '## Inspect or resume','',
              '```bash','uv run python HGCN/scripts/A2_E12_14_prediction_studies.py status','uv run python HGCN/scripts/A2_E12_14_prediction_studies.py start','uv run python HGCN/scripts/A2_E12_14_report.py','```','',
              'The start command launches an independent process. It checks fingerprints before reusing saved work.',
              'After a resumed run completes, the report command restores this overview and the annotated stage reports.',
              'Local outputs remain under ignored `HGCN/results/aim2_extended/`. Patient-level files stay outside Git.','']
    lines += ['', '## Reference to Yash’s six-month subnetwork result','',
              'These rows compare our shared M4 procedure with Yash’s archived M4 reports. Both tables report 52 patients and the same target.',
              'They provide context for the subnetwork hypothesis. They do not isolate geometry or establish a joint inferential comparison.',
              'FHNN uses globally Aim-1-selected encoders. HGCN retains the original fixed baseline encoders.','',
              '| Band | Features | HGCN M4 BA | HGCN MAE | Archived FHNN M4 BA | Archived FHNN MAE |',
              '|---|---|---:|---:|---:|---:|']
    archived={}
    for band in ['Alpha','Theta']:
        base=e.ROOT/'VCI_FHNN/results/aim2'
        if band=='Theta':base=base/'theta'
        for mode in ['all','subnet_means','subnet_regions']:
            src=(base if mode=='all' else base/mode)/'aim2_fhnn_summary_moca6m.csv'
            peer=pd.read_csv(src);rr=row(peer,model='M4');assert rr.n==52 and rr.n_impaired==16
            archived[str(src.relative_to(e.ROOT))]=e.sha(src)
            ours=row(data['E13'] if mode=='all' else data['E14'],task='moca6m',band=band,source='hgcn',mode=mode,model='M4',procedure='shared')
            lines.append(f'| {band} | {mode} | {ours.balanced_accuracy:.1%} | {ours.mae:.2f} | {rr.balanced_accuracy:.1%} | {rr.mae:.2f} |')
    e.atomic(e.BASE/'archived_fhnn_sources.json',dict(source_sha256=archived,scope='Descriptive M4 reference only. Encoder selection and tuning differ.'))
    overview=paragraphs('\n'.join(lines))+'\n';(W/'A2_E12_14_results_summary.md').write_text(overview);(e.BASE/'report.md').write_text(overview)
    for exp,findings in [('E12',e12_find),('E13',e13_find),('E14',e14_find)]:
        cfg,_=e.config(exp);e.report(exp,cfg,data[exp]);p=W/f'{e.NAMES[exp]}_results.md';text=p.read_text()
        text=text.replace('## Purpose','## Main findings\n\n'+'\n'.join(findings)+'\n\nSee the [follow-up overview](A2_E12_14_results_summary.md) for cross-method comparisons and their limits.\n\n## Purpose',1)
        if exp=='E14':
            block=['## Full regions versus subnetworks','',
                   'These rows compare matching model families and tuning procedures. Full-region references come from E12 and E13.',
                   'The chart above focuses on M4 and the training-only selector. The tables retain every method.','',
                   '| Task | Band | Model | Procedure | Full BA | Mean BA | Regional BA | Full MAE | Mean MAE | Regional MAE |',
                   '|---|---|---|---|---:|---:|---:|---:|---:|---:|']
            for r in comp.itertuples():
                fmt=lambda v:'—' if pd.isna(v) else f'{v:.2f}'
                block.append(f'| {r.task} | {r.band} | {r.model} | {r.procedure} | {r.full_ba:.1%} | {r.means_ba:.1%} | {r.regions_ba:.1%} | {fmt(r.full_mae)} | {fmt(r.means_mae)} | {fmt(r.regions_mae)} |')
            text=text.replace('## Interpretation rules','\n'.join(block)+'\n\n## Interpretation rules',1)
        text=text.replace('## Saved evidence','## Validation\n\nAll saved folds and inner candidates passed their integrity and patient-role checks.\nIndependent replays reproduced outer predictions and selected inner searches.\nThe restart check reused completed work without changing saved jobs.\nAll 51 tests passed.\n\n## Saved evidence',1)
        text=paragraphs(text);p.write_text(text);(e.BASE/exp/'report.md').write_text(text)
    figures(data)
    # Update existing entry points while preserving the earlier fixed-baseline findings.
    p=e.HERE/'README.md';t=p.read_text();latest='Latest follow-ups: [E12-E14 results](wiki/A2_E12_14_results_summary.md). Classifier sweeps, six-month prediction, and functional subnetworks are complete.';t=t if latest in t else t.replace('## Experiment order',latest+'\n\n## Experiment order',1);heading='## E12-E14 follow-up results'
    if heading in t:t=t[:t.index(heading)].rstrip()+'\n'
    t+='''\n## E12-E14 follow-up results\n\nThe classifier sweeps, six-month score prediction, and functional-subnetwork studies are complete.\nRead the [follow-up findings](wiki/A2_E12_14_results_summary.md) for audited results, clinical references, and interpretation limits.\n\n| Stage | Script and config | Report |\n|---|---|---|\n'''
    for exp,stem in e.NAMES.items():t+=f'| {exp} | [Script](scripts/{stem}.py), [config](config/{stem}.yaml) | [Report](wiki/{stem}_results.md) |\n'
    t+='''\n```bash\nuv run python HGCN/scripts/A2_E12_14_prediction_studies.py status\n```\n\nThe shared runner saves each inner candidate and completed outer fold. A restart checks frozen inputs before reusing them.\nNew tuned results remain exploratory. Earlier fixed-method p-values do not apply to these searches.\n''';p.write_text(paragraphs(t))
    p=W/'index.md';t=p.read_text();link='[E12-E14 follow-up findings](A2_E12_14_results_summary.md)'
    if link not in t:t=t.replace('## Start here','Latest studies: '+link+'. Classifier sweeps, six-month prediction, and functional-network readouts are complete.\n\n## Start here',1)
    t=re.sub(r'Snapshot: \*\*.*?\*\*\.',f'Snapshot: **{now}**.',t,count=1);p.write_text(paragraphs(t))
    p=W/'00_final_results_summary.md';t=p.read_text();banner='Later E12-E14 findings:'
    if banner not in t:t=t.replace('# Final HGCN findings\n','# Final HGCN findings\n\nLater E12-E14 findings: [classifier sweeps, six-month prediction, and subnetworks](A2_E12_14_results_summary.md).\nThis page preserves the earlier fixed-baseline findings.\n',1)
    p.write_text(t)
    p=W/'00_results_explained.md';t=p.read_text();head='## 9. Later follow-ups: E12-E14'
    if head not in t:t+='''\n## 9. Later follow-ups: E12-E14\n\nE12 tunes the patient classifiers while keeping the HGCN encoders frozen.\nE13 predicts the six-month MoCA score using information available at one month.\nIt tests whether graph embeddings add information beyond the one-month MoCA score.\nE14 tests functional-network means and selected regions after embedding.\n\nEach sweep chooses parameters inside the outer training partition. No new permutation p-values accompany these expanded searches.\nSee the [follow-up findings](A2_E12_14_results_summary.md) for the completed results and clinical references.\n'''
    p.write_text(paragraphs(t))
    reports=[W/'A2_E12_14_results_summary.md']+[W/f'{s}_results.md' for s in e.NAMES.values()]
    e.atomic(e.BASE/'report_provenance.json',dict(reporter_sha256=e.sha(Path(__file__)),reports={str(p.relative_to(e.ROOT)):e.sha(p) for p in reports},source_summary_sha256={x:e.sha(e.BASE/x/'summary.csv') for x in e.NAMES},status='completed exploratory reports'))
    print('REPORTS FINALIZED',now)
    print(data['E13'][data['E13'].model.isin(['selector','linear','carry'])][['band','source','model','balanced_accuracy','mae']].to_string(index=False))

if __name__=='__main__':main()
