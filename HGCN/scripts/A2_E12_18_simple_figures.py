"""Create six simple, aggregate-only Aim 2 figures from audited results."""
from pathlib import Path
import hashlib,json,textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
BASE=HERE/'results/subnetwork_followup'
OUT=HERE/'figures'
BLUE='#356DA8';TEAL='#257E75';ORANGE='#B46B32';GRAY='#9AA5B3';INK='#243447'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK,'savefig.facecolor':'white'})
RECORD=[]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def one(df,**match):
    for k,v in match.items():df=df[df[k].eq(v)]
    df=df.drop_duplicates()
    if len(df)!=1:raise ValueError(f'Ambiguous metric row: {match}')
    return df.iloc[0]

def note(fig,text):
    fig.text(.035,.045,'\n'.join(textwrap.wrap(text,115)),fontsize=10,color='#596575',va='bottom',linespacing=1.5)

def save(fig,stem,title,caption,rows):
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/f'{stem}.png'
    fig.savefig(path,dpi=180);plt.close(fig)
    assert path.stat().st_size>15000
    RECORD.append(dict(file=str(path.relative_to(HERE)),title=title,caption=caption,sha256=sha(path),rows=rows))

def bars(stem,title,subtitle,rows,metric='ba',footer='',grouped=False):
    fig,ax=plt.subplots(figsize=(10,5.7));fig.subplots_adjust(left=.37,right=.89,bottom=.25,top=.76)
    fig.text(.035,.94,title,fontsize=20,fontweight='bold',va='top')
    fig.text(.035,.866,subtitle,fontsize=12,color='#596575',va='top')
    percent=metric=='ba';scale=100 if percent else 1
    positions=np.array([0,1,2.5,3.5]) if grouped else np.arange(len(rows))
    ax.set_axisbelow(True);ax.grid(axis='x',color='#E4E8ED',linewidth=.8)
    for y,r in zip(positions,rows):
        value,low,high=[float(r[x])*scale for x in [metric,metric+'_ci_lo',metric+'_ci_hi']]
        assert 0<=low<=value<=high
        if percent:assert high<=100+1e-9
        ax.barh(y,value,height=.48,color=r.get('color',BLUE),zorder=2)
        ax.errorbar(value,y,xerr=[[value-low],[high-value]],fmt='none',ecolor=INK,elinewidth=1.3,capsize=4,zorder=4)
        ax.text(1.025,y,f'{value:.1f}%' if percent else f'{value:.2f}',transform=ax.get_yaxis_transform(),va='center',fontsize=13,fontweight='bold')
    ax.set_yticks(positions,[r['label'] for r in rows]);ax.tick_params(axis='y',length=0,pad=12)
    ax.set_ylim(positions[-1]+.65,-.65)
    for s in ['top','right','left']:ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#CED5DE')
    if percent:
        ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100]);ax.axvline(50,color='#717C88',ls='--',lw=1,zorder=3)
        ax.set_xlabel('Balanced accuracy (%) — higher is better',labelpad=10)
    else:
        ax.set_xlim(0,4.5);ax.set_xticks([0,1,2,3,4]);ax.set_xlabel('MAE in MoCA points — lower is better',labelpad=10)
    explanation='Whiskers show 95% patient intervals.'+(' The dashed line marks 50% balanced accuracy.' if percent else '')
    note(fig,explanation+' '+footer)
    save(fig,stem,title,footer,[{k:(float(v) if isinstance(v,(np.floating,np.integer)) else v) for k,v in r.items() if k!='color'} for r in rows])

def ba_row(r,label,color=BLUE,extended=False):
    pre='ba' if extended else 'balanced_accuracy'
    return dict(label=label,ba=float(r[pre]),ba_ci_lo=float(r['ba_ci_lo']),ba_ci_hi=float(r['ba_ci_hi']),color=color)

def main():
    for name in ['audit.json','independent_validation.json','resume_validation.json','final_validation.json']:
        assert json.loads((BASE/name).read_text())['status']=='passed'
    prior=HERE/'results/aim2_extended'
    prior_audit=json.loads((prior/'audit.json').read_text())
    assert all(r['status']=='passed' for r in prior_audit) if isinstance(prior_audit,list) else prior_audit['status']=='passed'
    inputs=[prior/'E12/summary.csv',prior/'E13/summary.csv',BASE/'report_aggregates.csv',BASE/'E15/paired_changes.csv',BASE/'E16/region_count_comparison.csv',BASE/'E17/paired_changes.csv',BASE/'E18/paired_changes.csv']
    original_hashes={str(p.relative_to(HERE)):sha(p) for p in inputs}
    e12=pd.read_csv(inputs[0]);e13=pd.read_csv(inputs[1]);new=pd.read_csv(inputs[2]).drop_duplicates()
    rows=[]
    for band in ['Alpha','Theta']:
        for model,procedure,label,col in [('M3','shared','original classifier',GRAY),('selector','sweep','tuned model selector',BLUE)]:
            r=one(e12,band=band,source='hgcn',model=model,procedure=procedure)
            rows.append(ba_row(r,band+': '+label,col))
    bars('A2_E12_classifier_tuning_simple','E12: Did classifier tuning help?',
         'One-month cognitive category • 71 patients • five patient folds',rows,grouped=True,
         footer='Original: geodesic SVM. Tuned: select among four classifier families inside training folds. Results remain exploratory.')
    rows=[]
    for band,model,source,label,col in [('clinical','linear','moca','One-month MoCA alone',TEAL),('Alpha','selector','hgcn','Brain embeddings: Alpha',BLUE),('Theta','selector','hgcn','Brain embeddings: Theta',BLUE)]:
        r=one(e13,band=band,model=model,source=source)
        rows.append(dict(label=label,mae=float(r.mae),mae_ci_lo=float(r.mae_ci_lo),mae_ci_hi=float(r.mae_ci_hi),color=col))
    bars('A2_E13_six_month_score_simple','E13: What predicts the six-month score?',
         'One-month inputs → six-month MoCA • 52 patients',rows,metric='mae',
         footer='MoCA alone uses linear regression. Graph models use training-only classifier selection and historical encoder seed 0.')
    a=one(new,exp='E15',mode='all',method='ridge');b=one(new,exp='E15',mode='functional',method='ridge')
    change=one(pd.read_csv(inputs[3]),analysis='new_seed_mean')
    bars('A2_E15_functional_regions_simple','E15: Does selecting functional regions help?',
         'Six-month impairment • 52 patients • mean across three new encoder seeds',
         [ba_row(a,'All 90 regions',GRAY,True),ba_row(b,'Functional 52 regions',BLUE,True)],
         footer=f'Paired gain: {change.ba_change*100:+.1f} percentage points, 95% interval [{change.ba_ci_lo*100:+.1f}, {change.ba_ci_hi*100:+.1f}]. Site results differ.')
    cc=pd.read_csv(inputs[4]);functional=one(cc,mode='functional');random=cc[~cc['mode'].eq('functional')]
    assert len(random)==25 and np.isclose(functional.mean_ba,b.ba)
    count=int((random.mean_ba>=functional.mean_ba-1e-12).sum())
    fig,ax=plt.subplots(figsize=(10,5.7));fig.subplots_adjust(left=.1,right=.94,bottom=.25,top=.76)
    fig.text(.035,.94,'E16: Do functional regions beat random regions?',fontsize=20,fontweight='bold',va='top')
    fig.text(.035,.866,'Each region set contains 52 regions in 26 left/right pairs',fontsize=12,color='#596575',va='top')
    ax.hist(random.mean_ba*100,bins=np.arange(44,66,2),color=GRAY,edgecolor='white')
    ax.axvline(functional.mean_ba*100,color=BLUE,linewidth=2.5,label=f'Functional regions: {functional.mean_ba:.1%}')
    ax.set(xlabel='Balanced accuracy (%) — mean across three new encoder seeds',ylabel='Number of random region sets',xlim=(44,65))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True));ax.legend(frameon=False,loc='upper left',fontsize=12)
    for s in ['top','right']:ax.spines[s].set_visible(False)
    caption=f'{count} of 25 random sets matched or exceeded the functional set. This is a region-count diagnostic, not a significance test.'
    note(fig,caption);save(fig,'A2_E16_random_region_controls_simple','E16: Do functional regions beat random regions?',caption,cc.to_dict('records'))
    c=one(new,exp='E17',mode='functional',method='logistic');delta=one(pd.read_csv(inputs[5]),analysis='direct_classification_minus_score_conversion')
    bars('A2_E17_direct_classification_simple','E17: Does direct classification help?',
         'Six-month impairment • same 52 functional regions • three new encoder seeds',
         [ba_row(b,'Predict score, then apply cutoff',BLUE,True),ba_row(c,'Predict impairment directly',ORANGE,True)],
         footer=f'Ridge score regression versus logistic classification. Paired change: {delta.ba_change*100:+.1f} percentage points, interval [{delta.ba_ci_lo*100:+.1f}, {delta.ba_ci_hi*100:+.1f}].')
    rows=[]
    for method in ['ridge','logistic']:
        for mode,label,col in [('moca_only','MoCA alone',TEAL),('plus_moca','MoCA + brain embeddings',ORANGE)]:
            r=one(new,exp='E18',mode=mode,method=method)
            rows.append(ba_row(r,label+' — '+method,col,True))
    bars('A2_E18_moca_added_value_simple','E18: Do graph features add to MoCA?',
         'Six-month impairment • same 52 patients • matched fitting procedures',rows,grouped=True,
         footer='Graph inputs use 52 functional regions. Combined results average three new encoder seeds. These models show no added value.')
    gallery=['# Simple Aim 2 experiment graphs','','[Wiki home](index.md) | [E12–E14 findings](A2_E12_14_results_summary.md) | [E15–E18 findings](A2_E15_18_results_summary.md)','','Each graph shows one experiment. These graphs summarize saved results and do not introduce new experiments.','Balanced accuracy averages sensitivity and specificity. Higher values mean better category prediction.','MAE means mean absolute error in MoCA points. Lower values mean smaller score errors.','','Whiskers show 95% patient intervals. They describe uncertainty conditional on the saved fits.','The results remain exploratory because earlier experiments used the same patients.','New encoder seeds do not add independent patients.','','## Classifier tuning','','Tuning did not produce a clear improvement in one-month cognitive classification.','The original classifier and the tuned selector are different procedures.','![Classifier tuning](../figures/A2_E12_classifier_tuning_simple.png)','','## Six-month score prediction','','One-month MoCA alone produced smaller score errors than either graph-only selector.','This graph uses MAE, not classification accuracy.','![Six-month score prediction](../figures/A2_E13_six_month_score_simple.png)','','## Functional-region selection','','The 52-region readout performed better on average than the 90-region readout.','The paired improvement interval included zero. JHU improved, while UTH worsened.','![Functional-region selection](../figures/A2_E15_functional_regions_simple.png)','','## Random-region controls','','The functional set performed better than 23 of 25 fixed random sets of the same size.','This comparison tests region choice while preserving region count and bilateral pairs.','It is a diagnostic comparison, not a formal significance test.','![Random-region controls](../figures/A2_E16_random_region_controls_simple.png)','','## Direct classification','','Predicting impairment directly did not improve the average result over score regression with a cutoff.','The paired interval does not establish a difference between the procedures.','![Direct classification](../figures/A2_E17_direct_classification_simple.png)','','## Added value beyond MoCA','','Adding these brain embeddings reduced performance under both fitting procedures.','This conclusion applies to the tested features and procedures.','![Added value beyond MoCA](../figures/A2_E18_moca_added_value_simple.png)','','## Reproduce the graphs','','```bash','uv run python HGCN/scripts/A2_E12_18_simple_figures.py','```','','The script requires the existing local result folders. It uses only aggregate metrics and does not train models.','The script records source hashes and plotted values in `HGCN/results/subnetwork_followup/simple_figures_manifest.json`.']
    (HERE/'wiki/A2_E12_18_simple_graphs.md').write_text('\n'.join(gallery)+'\n')
    assert original_hashes=={str(p.relative_to(HERE)):sha(p) for p in inputs},'Source results changed'
    (BASE/'simple_figures_manifest.json').write_text(json.dumps(dict(source_sha256=original_hashes,script_sha256=sha(Path(__file__)),figures=RECORD),indent=2)+'\n')
    index=HERE/'wiki/index.md';text=index.read_text();link='[Simple Aim 2 graphs](A2_E12_18_simple_graphs.md): one graph per experiment, with short explanations.'
    if link not in text:text=text.replace('## Start here',link+'\n\n## Start here');index.write_text(text)
    print('Created six separate graphs and the graph guide.')
    for r in RECORD:print(r['file'])

if __name__=='__main__':main()
