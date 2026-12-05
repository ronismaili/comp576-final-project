"""Create aggregate reports from the audited E15-E18 artifacts."""
from pathlib import Path
import json,re,itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score
import A2_E15_18_subnetwork_studies as e

W=e.HERE/'wiki'
LABELS={'all':'All 90 regions','functional':'Functional 52 regions','plus_moca':'52 regions + one-month MoCA','moca_only':'One-month MoCA only','linear':'Linear MoCA reference','carry':'Carry forward one-month MoCA','mean':'Training mean'}

def paragraphs(text):
    out=[]
    for b in text.split('\n\n'):
        if b.startswith(('#','|','-','```','![')):out.append(b);continue
        group=[];count=0
        for line in b.splitlines():
            n=len(re.findall(r'[.!?](?:\s|$)',line))
            if group and count+n>6:out.append('\n'.join(group));group=[];count=0
            group.append(line);count+=n
        if group:out.append('\n'.join(group))
    return '\n\n'.join(out)

def seed_summary(exp,mode,method):
    seeds=[-1] if mode in ['moca_only','linear','carry','mean'] else [1,2,3]
    gs=e.arrays(exp,mode,method,seeds)
    rng=np.random.default_rng(0);y=e.A['yc'];groups=[np.flatnonzero(y==c) for c in [0,1]]
    ix=np.stack([np.r_[rng.choice(groups[0],len(groups[0])),rng.choice(groups[1],len(groups[1]))] for _ in range(2000)])
    pc=np.stack([g.predicted_class.to_numpy(int) for g in gs]);correct=(pc==y).astype(float)
    ba=(correct[:,groups[0]].mean()+correct[:,groups[1]].mean())/2
    boot=(correct[:,ix[:,:len(groups[0])]].mean((0,2))+correct[:,ix[:,len(groups[0]):]].mean((0,2)))/2
    sm=pd.read_csv(e.BASE/exp/'per_seed_metrics.csv');sm=sm[sm['mode'].eq(mode)&sm.method.eq(method)&sm.seed.isin(seeds)]
    r=dict(exp=exp,mode=mode,method=method,ba=ba,ba_ci_lo=np.percentile(boot,2.5),ba_ci_hi=np.percentile(boot,97.5),auc=sm.auc.mean(),ba_JHU=sm.ba_JHU.mean(),ba_UTH=sm.ba_UTH.mean())
    if method!='logistic':
        err=np.stack([np.abs(g.prediction-e.A['y6']) for g in gs]);bs=err[:,ix].mean((0,2))
        r.update(mae=err.mean(),mae_ci_lo=np.percentile(bs,2.5),mae_ci_hi=np.percentile(bs,97.5),r2=sm.r2.mean())
    return r

def header(exp,title):
    return [f'# {exp}: {title}','','[Wiki home](index.md) | [Follow-up summary](A2_E15_18_results_summary.md) | [Protocol](A2_E15_18_execution_protocol.md)','','Status: completed experiments, prediction audits, and restart checks. Date: 2026-12-05.','']

def common():
    return ['## Shared design and limits','','All results use the same 52 VCI patients with one-month inputs and six-month scores. Sixteen patients have six-month impairment.','JHU contributes 32 patients, including 12 impaired patients. UTH contributes 20 patients, including four impaired patients.','Site-specific class results can change substantially with one patient.','Five patient folds separate outer evaluation patients from encoder training, checkpoint selection, and classifier fitting.','These patient folds contain both known sites. They do not test transfer to an unseen hospital.','','Each Alpha encoder uses the original 90-node graphs and two intrinsic embedding dimensions.','The encoder stores three hyperboloid coordinates per region. Tangent projection supplies two classifier features per region.','All-region classifiers use 180 features. Functional-region classifiers use 104 features.','The functional mask changes classifier inputs after embedding. It does not remove regions from encoder graphs.','','Seed zero supplies historical context. The primary results average performance across new seeds one, two, and three.','Reported graph scores average three separately evaluated seed results.','The same patients appear across seeds. Seeds do not add independent patients, and we do not select the best seed.','','Ridge repeats original M4 score regression. It selects alpha by three-fold inner mean absolute error.','Regression predicts impairment below 25.5. The true six-month class uses MoCA below 26.','Direct logistic regression selects C by pooled inner balanced accuracy, then AUC, then fixed candidate order.','The scaler uses each inner training split. Outer evaluation labels never select parameters.','','Encoders remain fixed during inner classifier selection. Inner validation patients can inform unsupervised encoder training within the outer training partition.','The ridge target normalization repeats the original outer-training affine scale. These rules preserve the historical comparison.','','Intervals use 2,000 class-stratified patient resamples. Each resample retains all seeds and paired procedures.','The intervals condition on saved fits. They exclude earlier experiment selection and uncertainty from fitting a new training population.','The same patients informed earlier experiments. All findings remain exploratory.']

def table(rows):
    lines=['| Features | Procedure | BA | 95% patient interval | AUC | MAE | JHU BA | UTH BA |','|---|---|---:|---|---:|---:|---:|---:|']
    for r in rows:
        mae='—' if 'mae' not in r else f'{r["mae"]:.3f}'
        lines.append(f'| {LABELS[r["mode"]]} | {r["method"]} | {r["ba"]:.1%} | {r["ba_ci_lo"]:.1%}–{r["ba_ci_hi"]:.1%} | {r["auc"]:.3f} | {mae} | {r["ba_JHU"]:.1%} | {r["ba_UTH"]:.1%} |')
    return lines

def paired_table(df):
    lines=['| Comparison | BA change, pp | 95% interval, pp | MAE change | 95% MAE interval | JHU change, pp | UTH change, pp |','|---|---:|---|---:|---|---:|---:|']
    labels={'new_seed_mean':'52 minus 90 regions, new-seed mean','all_seed_mean':'52 minus 90 regions, all four seeds','functional_minus_all_direct_classification':'52 minus 90 regions, logistic','direct_classification_minus_score_conversion':'Logistic minus ridge, 52 regions','combined_minus_moca_only_ridge':'Graph + MoCA minus MoCA, ridge','combined_minus_moca_only_logistic':'Graph + MoCA minus MoCA, logistic','combined_minus_linear_moca_reference':'Graph + MoCA ridge minus linear MoCA'}
    for r in df.to_dict('records'):
        mc='—' if pd.isna(r.get('mae_change',np.nan)) else f'{r["mae_change"]:+.3f}';ci='—' if mc=='—' else f'[{r["mae_ci_lo"]:+.3f}, {r["mae_ci_hi"]:+.3f}]'
        lines.append(f'| {labels.get(r["analysis"],r["analysis"])} | {r["ba_change"]*100:+.2f} | [{r["ba_ci_lo"]*100:+.2f}, {r["ba_ci_hi"]*100:+.2f}] | {mc} | {ci} | {r["ba_change_JHU"]*100:+.2f} | {r["ba_change_UTH"]*100:+.2f} |')
    return lines

def finish(exp,lines):
    lines += ['', '## Evidence','','The workflow saved each encoder and outer classifier with an integrity record.','The final audit re-encoded 20 checkpoints and refit all 645 outer classifier jobs.','Historical ridge predictions matched E13 and E14. Original protected artifacts remained unchanged.','','Local aggregate files: `HGCN/results/subnetwork_followup/'+exp+'/per_seed_metrics.csv` and `'+('region_count_comparison.csv' if exp=='E16' else 'paired_changes.csv')+'`.','Private patient predictions, embeddings, and fitted models remain ignored by Git.','',f'![{exp} aggregate results]({e.NAMES[exp]}_results.png)']
    text=paragraphs('\n'.join(lines))+'\n';(W/f'{e.NAMES[exp]}_results.md').write_text(text);(e.BASE/exp/'report.md').write_text(text)

def savefig(fig,exp):
    fig.savefig(W/f'{e.NAMES[exp]}_results.png',dpi=160,bbox_inches='tight');fig.savefig(e.BASE/exp/'results.png',dpi=160,bbox_inches='tight');plt.close(fig)

def pointplot(rows,title,exp):
    fig,ax=plt.subplots(figsize=(10,4.5))
    for j,r in enumerate(rows):
        ax.errorbar(100*r['ba'],j,xerr=[[max(0,100*(r['ba']-r['ba_ci_lo']))],[max(0,100*(r['ba_ci_hi']-r['ba']))]],fmt='o',capsize=3,color='#2863a8')
    ax.set_yticks(range(len(rows)),[LABELS[r['mode']]+' | '+r['method'] for r in rows]);ax.invert_yaxis();ax.set_xlim(0,100);ax.axvline(50,ls='--',color='gray');ax.set_xlabel('Balanced accuracy (%) | mean across three new encoder seeds');ax.set_title(title+'\nBars: 95% patient intervals, conditional on saved fits',fontsize=11);fig.tight_layout();savefig(fig,exp)

def build():
    e.prepare(write=False)
    for filename in ['audit.json','independent_validation.json','resume_validation.json']:
        assert json.loads((e.BASE/filename).read_text())['status']=='passed',filename
    stability=pd.read_csv(e.BASE/'E15/paired_changes.csv');primary=stability[stability.analysis.eq('new_seed_mean')].iloc[0]
    r15=[seed_summary('E15',m,'ridge') for m in ['all','functional']]
    lines=header('E15','Does the functional-region lead survive new training seeds?')
    lines+=['## Finding','',f'The functional readout changed balanced accuracy by {primary.ba_change*100:+.2f} percentage points across the three new seeds.',f'The paired 95% interval was [{primary.ba_ci_lo*100:+.2f}, {primary.ba_ci_hi*100:+.2f}] percentage points.','All three new seeds produced positive BA changes. The interval still includes zero.','The mean change was positive at JHU and negative at UTH. The declared stability gate did not pass.','The historical seed-zero result does not determine the primary conclusion.','','## Primary new-seed results','']+table(r15)
    lines+=['','## Individual encoder seeds','','| Seed | Role | All-region BA | Functional BA | Change, pp | All-region MAE | Functional MAE |','|---|---|---:|---:|---:|---:|---:|']
    sm=pd.read_csv(e.BASE/'E15/per_seed_metrics.csv')
    for s in [0,1,2,3]:
        a=sm[sm.seed.eq(s)&sm['mode'].eq('all')].iloc[0];b=sm[sm.seed.eq(s)&sm['mode'].eq('functional')].iloc[0]
        lines.append(f'| {s} | {"historical" if s==0 else "new"} | {a.balanced_accuracy:.1%} | {b.balanced_accuracy:.1%} | {100*(b.balanced_accuracy-a.balanced_accuracy):+.2f} | {a.mae:.3f} | {b.mae:.3f} |')
    lines+=['','## Paired comparisons','']+paired_table(stability[stability.analysis.isin(['new_seed_mean','all_seed_mean'])])+['']+common();finish('E15',lines)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),gridspec_kw={'width_ratios':[1,1.1]})
    for s in [0,1,2,3]:
        g=sm[sm.seed.eq(s)].set_index('mode');axes[0].plot([0,1],100*g.loc[['all','functional'],'balanced_accuracy'],marker='o',alpha=.85,ls='--' if s==0 else '-',label=f'Seed {s}'+(' (historical)' if s==0 else ''))
    axes[0].set_xticks([0,1],['All 90 regions','Functional 52 regions']);axes[0].set_ylabel('Balanced accuracy (%)');axes[0].set_title('Same 52 patients, each seed evaluated separately',fontsize=10);axes[0].set_ylim(35,90);axes[0].legend(fontsize=8)
    for j,r in enumerate(stability[stability.analysis.str.match(r'seed[0-3]|new_seed_mean')].itertuples()):
        axes[1].errorbar(100*r.ba_change,j,xerr=[[max(0,100*(r.ba_change-r.ba_ci_lo))],[max(0,100*(r.ba_ci_hi-r.ba_change))]],fmt='o',color='#c36f29' if r.analysis=='new_seed_mean' else '#2863a8',capsize=3)
    labels=stability[stability.analysis.str.match(r'seed[0-3]|new_seed_mean')].analysis.tolist();axes[1].set_yticks(range(len(labels)),[s.replace('new_seed_mean','New-seed mean').replace('seed','Seed ') for s in labels]);axes[1].invert_yaxis();axes[1].axvline(0,color='gray',ls='--');axes[1].set_xlabel('52 minus 90 regions | BA change (percentage points)');axes[1].set_title('Paired gain with 95% patient intervals',fontsize=10);fig.suptitle('E15: six-month impairment from Alpha embeddings\nNew seeds test training stability on the same 52 patients',fontsize=11);fig.tight_layout();savefig(fig,'E15')

    cc=pd.read_csv(e.BASE/'E16/region_count_comparison.csv');actual=cc[cc['mode'].eq('functional')].iloc[0];random=cc[~cc['mode'].eq('functional')];count=int((random.mean_ba>=actual.mean_ba-1e-12).sum())
    lines=header('E16','Do functional regions outperform equal-size random region sets?')
    lines+=['## Finding','',f'The functional mask reached {actual.mean_ba:.1%} mean balanced accuracy across new seeds.',f'The median result from 25 random masks was {random.mean_ba.median():.1%}.',f'{count} of 25 random masks matched or exceeded the functional-mask result.','','Each random mask contains 26 bilateral pairs. This preserves the functional mask\'s region count and paired-side structure.','The fixed masks do not use outcomes. All masks reuse the same encoders, patient folds, and ridge procedure.','Functional membership remains a plausible lead in this diagnostic.','This is a region-count diagnostic, not a formal significance test. We did not select the best random mask.','','| Mask | Mean BA across new seeds | Mean MAE |','|---|---:|---:|']
    for r in cc.itertuples():lines.append(f'| {r.mode} | {r.mean_ba:.1%} | {r.mean_mae:.3f} |')
    lines+=['']+common();finish('E16',lines)
    fig,ax=plt.subplots(figsize=(8,4.5));ax.hist(random.mean_ba*100,bins=np.linspace(min(random.mean_ba.min(),actual.mean_ba)*100-1,max(random.mean_ba.max(),actual.mean_ba)*100+1,11),color='#8794a6',edgecolor='white');ax.axvline(actual.mean_ba*100,color='#2863a8',lw=2,label=f'Functional 52 regions: {actual.mean_ba:.1%}');ax.set(xlabel='Balanced accuracy (%) | mean across three new encoder seeds',ylabel='Number of random masks',title='E16: functional regions versus 25 equal-size bilateral masks');ax.legend();fig.tight_layout();savefig(fig,'E16')

    r17=[seed_summary('E15','functional','ridge')]+[seed_summary('E17',m,'logistic') for m in ['all','functional']]
    d17=pd.read_csv(e.BASE/'E17/paired_changes.csv');r=d17[d17.analysis.eq('direct_classification_minus_score_conversion')].iloc[0];e17change=r.copy()
    lines=header('E17','Does direct classification improve six-month impairment prediction?')
    lines+=['## Finding','',f'Direct classification changed functional-region BA by {r.ba_change*100:+.2f} percentage points versus ridge score conversion.',f'The paired 95% interval was [{r.ba_ci_lo*100:+.2f}, {r.ba_ci_hi*100:+.2f}] percentage points.','Logistic regression targets the impairment category. Ridge targets the continuous MoCA score and uses a fixed cutoff afterward.','','## Primary new-seed results','']+table(r17)+['','## Paired comparisons','']+paired_table(d17)+['']+common();finish('E17',lines);pointplot(r17,'E17: direct classification versus score conversion','E17')

    r18=[seed_summary('E18','linear','reference'),seed_summary('E18','moca_only','ridge'),seed_summary('E15','functional','ridge'),seed_summary('E18','plus_moca','ridge'),seed_summary('E18','moca_only','logistic'),seed_summary('E17','functional','logistic'),seed_summary('E18','plus_moca','logistic')]
    d18=pd.read_csv(e.BASE/'E18/paired_changes.csv');lines=header('E18','Do functional embeddings add value beyond one-month MoCA?')
    lines+=['## Finding','','Adding these graph features did not improve either fixed procedure over one-month MoCA alone.','The conclusion applies to these features and procedures.','', '## Primary comparisons','','Each combined model uses the same fitting rule as its MoCA-only counterpart.','A positive BA change favors combined features. A negative MAE change favors combined features.','']+paired_table(d18)+['','## Primary new-seed results','']+table(r18)+['','The linear MoCA reference uses only the one-month score. It remains a separate simple reference.','Clinical models require no encoder. Their scores do not change across encoder seeds.','The combined ridge model has 105 inputs: 104 tangent features plus one-month MoCA.','The combined logistic model has the same 105 inputs.','','## Other clinical references','']+table([seed_summary('E18',m,'reference') for m in ['carry','mean']])+['']+common();finish('E18',lines)
    fig,axes=plt.subplots(1,2,figsize=(13,5.3),gridspec_kw={'width_ratios':[1.3,1]})
    for j,r in enumerate(r18):
        axes[0].errorbar(100*r['ba'],j,xerr=[[max(0,100*(r['ba']-r['ba_ci_lo']))],[max(0,100*(r['ba_ci_hi']-r['ba']))]],fmt='o',color='#c36f29' if r['mode']=='plus_moca' else '#2863a8',capsize=3)
    axes[0].set_yticks(range(len(r18)),[LABELS[r['mode']]+' | '+r['method'] for r in r18]);axes[0].invert_yaxis();axes[0].set_xlim(0,100);axes[0].set_xlabel('Balanced accuracy (%) | higher is better');axes[0].axvline(50,ls='--',color='gray')
    reg=[r for r in r18 if 'mae' in r]
    for j,r in enumerate(reg):axes[1].errorbar(r['mae'],j,xerr=[[max(0,r['mae']-r['mae_ci_lo'])],[max(0,r['mae_ci_hi']-r['mae'])]],fmt='o',color='#c36f29' if r['mode']=='plus_moca' else '#2863a8',capsize=3)
    axes[1].set_yticks(range(len(reg)),[LABELS[r['mode']] for r in reg]);axes[1].invert_yaxis();axes[1].set_xlim(0,max(r['mae_ci_hi'] for r in reg)+.2);axes[1].set_xlabel('MAE in MoCA points | lower is better');fig.suptitle('E18: do functional embeddings add to one-month MoCA?\nDots: new-seed means or clinical references. Bars: 95% patient intervals.',fontsize=11);fig.tight_layout();savefig(fig,'E18')

    inf=json.loads((e.BASE/'inference/status.json').read_text());regchange=d18[d18.analysis.eq('combined_minus_moca_only_ridge')].iloc[0];classchange=d18[d18.analysis.eq('combined_minus_moca_only_logistic')].iloc[0]
    summary=['# E15–E18: functional-subnetwork follow-up findings','','[Wiki home](index.md) | [Execution protocol](A2_E15_18_execution_protocol.md)','','Status: all four experiments, prediction audits, and restart checks completed on 2026-12-05.','','## Findings','','The functional-region readout retained a modest average lead over all regions.','Its paired interval included zero, and the two sites showed different directions of change.','MoCA alone outperformed graph-plus-MoCA under both fixed fitting procedures.','','| Experiment | Question | Result |','|---|---|---|',f'| E15 | Does the 52-region lead survive new encoder seeds? | BA change {primary.ba_change*100:+.2f} pp, paired 95% interval [{primary.ba_ci_lo*100:+.2f}, {primary.ba_ci_hi*100:+.2f}] pp |',f'| E16 | Is functional membership better than equal-size random masks? | Functional BA {actual.mean_ba:.1%}, random median {random.mean_ba.median():.1%}. {count}/25 random masks matched or exceeded it |',f'| E17 | Does direct classification help the functional readout? | BA change {e17change.ba_change*100:+.2f} pp versus ridge score conversion |',f'| E18 | Do the functional features add to one-month MoCA? | Ridge BA change {regchange.ba_change*100:+.2f} pp, MAE change {regchange.mae_change:+.3f}. Logistic BA change {classchange.ba_change*100:+.2f} pp |','','BA means balanced accuracy. It averages sensitivity and specificity.','MAE means mean absolute error in MoCA points. Lower MAE means smaller score errors.','A percentage point is an absolute difference between percentages. These changes compare paired procedures on the same patients.','','## What we ran','','- Fifteen new Alpha encoders: three seeds with five patient folds each.','- Five historical Alpha checkpoints for context and exact prediction checks.','- Six hundred forty-five outer classifier jobs with saved predictions and fitting roles.','- Twenty-five fixed random bilateral masks as a region-count diagnostic.','- Two thousand patient resamples for each reported interval.','','All primary graph results average seeds one, two, and three. We did not choose the seed with the highest score.','There are 52 patients, not 156 independent seed-patient observations.','All graph classifiers use first-visit embeddings to predict six-month outcomes.','','## Conditional inference','',('The E15 stability gate passed. The workflow completed the declared 1,000 restricted label shuffles.' if inf['gate_passed'] else 'The E15 stability gate did not pass. The workflow skipped additional permutation tests.'),'All four fixed experiments completed. The workflow did not expand the search.','The conditional inference does not establish incremental brain value beyond MoCA or correct all earlier experiment selection.','','## Detailed reports','']
    for exp in e.NAMES:summary.append(f'- [{exp}: {e.configs()[exp]["title"]}]({e.NAMES[exp]}_results.md)')
    summary+=['- [Conditional inference](A2_E15_18_inference.md)','','## Interpretation limits','','These patients informed earlier experiments. The findings remain exploratory, including the new-seed comparisons.','The analysis tests repeatability across encoder training seeds on the same patient population. It does not provide independent clinical confirmation.','The patient intervals condition on the saved models. They do not include every source of training or site uncertainty.','Both known sites appear in the patient folds. Site summaries do not test a new hospital.','','## Validation','','All saved checkpoints re-encoded successfully. All 645 outer predictions and selected classifier parameters reproduced.','The historical seed-zero ridge predictions matched the earlier E13 and E14 artifacts.','An additional audit checked independent metrics, patient separation, feature counts, mask construction, and protected original files.','A real restart preserved all completed encoder and classifier files.','All 59 HGCN tests passed. Patient-level files remain ignored by Git.','','## Reproduce and monitor','','```bash','uv run python HGCN/scripts/A2_E15_18_subnetwork_studies.py status','uv run python HGCN/scripts/A2_E15_18_subnetwork_studies.py start','```','','The second command resumes valid completed jobs. It does not create a new experiment.','After the workflow completes, regenerate the final report format:','','```bash','uv run python HGCN/scripts/A2_E15_18_report.py','```','','Local artifacts: `HGCN/results/subnetwork_followup/`.','The workflow records source hashes, settings, package versions, selected checkpoints, classifier choices, and audit results.']
    (W/'A2_E15_18_results_summary.md').write_text(paragraphs('\n'.join(summary))+'\n')
    aggregate=[dict(r) for r in r15+r17+r18];pd.DataFrame(aggregate).to_csv(e.BASE/'report_aggregates.csv',index=False)
    # Update the wiki entry points without changing frozen source or settings.
    index=W/'index.md';txt=index.read_text();old='Latest studies: [E12-E14 follow-up findings](A2_E12_14_results_summary.md). Classifier sweeps, six-month prediction, and functional-network readouts are complete.';new='Latest studies: [E15–E18 functional-subnetwork findings](A2_E15_18_results_summary.md). Seed stability, region-count controls, direct classification, and added MoCA value are complete.\n\nEarlier follow-ups: [E12–E14 results](A2_E12_14_results_summary.md).'
    if old in txt:txt=txt.replace(old,new)
    elif 'E15–E18 functional-subnetwork findings' not in txt:txt+='\n\n'+new+'\n'
    txt=txt.replace('Snapshot: **2026-12-04 12:14 CST**.', 'Latest follow-up snapshot: **2026-12-05**. Earlier pages retain their recorded snapshots.')
    index.write_text(txt)
    readme=e.HERE/'README.md';txt=readme.read_text().replace('HGCN learns embeddings of MEG brain graphs for link prediction and one-month MoCA classification.', 'HGCN learns embeddings of MEG brain graphs for link prediction and cognitive prediction.');old='Latest follow-ups: [E12-E14 results](wiki/A2_E12_14_results_summary.md). Classifier sweeps, six-month prediction, and functional subnetworks are complete.';new='Latest follow-ups: [E15–E18 results](wiki/A2_E15_18_results_summary.md). All four functional-subnetwork experiments and validation checks are complete.\n\nEarlier follow-ups: [E12–E14 results](wiki/A2_E12_14_results_summary.md).'
    if old in txt:txt=txt.replace(old,new)
    section='\n\n## E15–E18 functional-subnetwork follow-ups\n\nRead the [findings](wiki/A2_E15_18_results_summary.md) and [fixed protocol](wiki/A2_E15_18_execution_protocol.md).\n\n| Stage | Script and config | Report |\n|---|---|---|\n'
    for exp,stem in e.NAMES.items():section+=f'| {exp} | [Script](scripts/{stem}.py), [config](config/{stem}.yaml) | [Report](wiki/{stem}_results.md) |\n'
    section+='\n```bash\nuv run python HGCN/scripts/A2_E15_18_subnetwork_studies.py status\nuv run python HGCN/scripts/A2_E15_18_subnetwork_studies.py start\n```\n\nThe runner saves completed encoders and classifiers. A restart verifies their integrity before reusing them.\nRebuild the final report format after a completed restart:\n\n```bash\nuv run python HGCN/scripts/A2_E15_18_report.py\n```\n'
    if '## E15–E18 functional-subnetwork follow-ups' not in txt:txt+=section
    readme.write_text(txt)
    prior=W/'00_final_results_summary.md';txt=prior.read_text();banner='Latest E15–E18 findings: [functional-subnetwork stability and clinical value](A2_E15_18_results_summary.md).'
    if banner not in txt:txt=txt.replace('# Final HGCN findings\n','# Final HGCN findings\n\n'+banner+'\n')
    prior.write_text(txt)
    provenance={'runner_manifest_sha256':e.sha(e.BASE/'manifest.json'),'audit_sha256':{n:e.sha(e.BASE/n) for n in ['audit.json','independent_validation.json','resume_validation.json']},'source_sha256':e.sha(Path(__file__)),'aggregate_sha256':e.sha(e.BASE/'report_aggregates.csv'),'figures':{str(p.relative_to(e.ROOT)):e.sha(p) for p in W.glob('A2_E1[5678]*_results.png')}}
    e.atomic(e.BASE/'report_provenance.json',provenance)
    print('E15-E18 final reports and figures saved')

if __name__=='__main__':build()
