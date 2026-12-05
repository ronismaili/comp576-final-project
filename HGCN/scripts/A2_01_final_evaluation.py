"""Close the original Aim 2 evaluation with required controls and saved permutation rounds.

Use original fold-specific encoders. Do not promote global Aim 1 sweep winners.
"""
from __future__ import annotations
import argparse,concurrent.futures,contextlib,fcntl,hashlib,importlib.metadata,json,multiprocessing,os,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1');os.environ.setdefault('LOKY_MAX_CPU_COUNT','1')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,f1_score
from threadpoolctl import threadpool_limits
import yaml
import A2_E7_10_encoder_studies as tools
from _paths import recorded_path
ROOT,HERE=tools.ROOT,tools.HERE
CLASSIFIERS=tools.pilot.classifiers
STEM='A2_01_final_evaluation'
DEFAULT=HERE/'config'/f'{STEM}.yaml'
ORIGINAL=['M3','M1','M4','M2']
CONTROLS=['raw_RF','raw_SVM','degree_RF','degree_SVM']
MODELS=ORIGINAL+CONTROLS
STATE=None


def read_config(path):
    cfg=yaml.safe_load(Path(path).read_text())
    if cfg['bands']!=['Alpha','Theta'] or cfg['models']!=MODELS or cfg['n_permutations']!=1000:
        raise ValueError('Keep the fixed two-band, eight-procedure, 1000-permutation evaluation')
    if cfg['permutation_scheme']!='within_site' or cfg['permutation_seed']!=10000 or cfg['bootstrap_samples']!=2000:
        raise ValueError('Use the declared shared shuffle scheme and statistical budgets')
    if cfg['threads_per_worker']!=1 or not 1<=cfg['workers']<=2:raise ValueError('Use at most two single-thread workers')
    out=(ROOT/cfg['output_root']).resolve()
    if not out.is_relative_to(HERE/'results'):raise ValueError('Outputs must remain ignored')
    return cfg,out


def prepare(cfg):
    old,_=tools.prior.read_config(ROOT/cfg['audited_features_config'])
    people,_,files=tools.prior.load_inputs(old)
    arrays={'y':people.true_impaired.to_numpy(dtype=np.int64),'folds':people.fold.to_numpy(dtype=np.int64),
            'sites':people.site.to_numpy(dtype=str)}
    degree_rows=[]
    for band in cfg['bands']:
        tag=band.lower();cache=ROOT/cfg['feature_run']/tag/'features.npz';files.append(cache)
        with np.load(cache) as z:
            for key in ['radii','tangent','D']:arrays[f'{tag}_{key}']=z[key].copy()
            assert np.array_equal(z['subject_key'],people.subject_key)
        raw_path=ROOT/f'VCI_FHNN/data/interim/plv_{tag}.npy';adj_path=ROOT/f'VCI_FHNN/data/interim/adj_top5_{tag}.npy'
        files += [raw_path,adj_path]
        raw=np.load(raw_path)[people.row.to_numpy()];adj=np.load(adj_path)[people.row.to_numpy()]
        iu=np.triu_indices(90,1);arrays[f'{tag}_raw']=raw[:,iu[0],iu[1]]
        if not np.isin(adj,[0,1]).all() or not np.all(adj.sum((1,2))==400):raise ValueError('Degree control must use full 200-edge binary graphs')
        arrays[f'{tag}_degree']=adj.sum(2).astype(float)
        if arrays[f'{tag}_raw'].shape!=(71,4005):raise ValueError('Raw connectivity must retain all unique PLV values')
        for i,row in people.iterrows():
            r=arrays[f'{tag}_radii'][int(row.fold)-1,i]
            rho=float(spearmanr(r,arrays[f'{tag}_degree'][i]).statistic)
            if not np.isfinite(rho):raise ValueError('Undefined radius-degree correlation')
            degree_rows.append(dict(band=band,patient_index=i,subject_key=row.subject_key,site=row.site,fold=int(row.fold),radius_degree_spearman=rho))
    pilot=ROOT/cfg['feature_run']
    for band in cfg['bands']:
        files += [pilot/band.lower()/'predictions.csv',pilot/band.lower()/'permutation_null.csv']
    files += [ROOT/cfg['audited_features_config'],Path(__file__).resolve(),Path(CLASSIFIERS.__file__).resolve()]
    return people,arrays,pd.DataFrame(degree_rows),sorted(set(files))


def features(arrays,band,fold,model):
    tag=band.lower()
    if model in ORIGINAL:return {n:arrays[f'{tag}_{n}'][fold-1] for n in ['radii','tangent','D']},model
    key='raw' if model.startswith('raw') else 'degree'
    return {'radii':arrays[f'{tag}_{key}']},('M1' if model.endswith('RF') else 'M2')


def fit_fold(arrays,band,model,fold,y):
    train=np.flatnonzero(arrays['folds']!=fold);test=np.flatnonzero(arrays['folds']==fold)
    if set(train)&set(test):raise ValueError('Classifier patient overlap')
    if model=='majority':
        p=np.full(len(test),np.argmax(np.bincount(y[train],minlength=2)),dtype=int)
        return test,p,p.astype(float)
    f,which=features(arrays,band,fold,model)
    p,score=CLASSIFIERS.fit_predict(which,'current',f,train,test,y)
    if not np.isfinite(p).all() or not np.isfinite(score).all():raise ValueError('Non-finite classification output')
    return test,p.astype(int),np.asarray(score,float)


def shuffle_within_site(y,sites,seed):
    rng=np.random.default_rng(seed);yp=y.copy()
    for site in np.unique(sites):
        idx=np.flatnonzero(sites==site);yp[idx]=y[rng.permutation(idx)]
    return yp


def round_signature(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def read_round(path,index=None):
    if not path.exists():return None
    obj=json.loads(path.read_text());signature=obj.pop('payload_sha256')
    if round_signature(obj)!=signature:raise ValueError('Damaged permutation round')
    if index is not None and (obj['index']!=index or obj['seed']!=10000+index):raise ValueError('Permutation identity mismatch')
    if set(obj['scores'])!={f'{b}/{m}' for b in ['Alpha','Theta'] for m in MODELS}:raise ValueError('Permutation procedures differ')
    if not all(np.isfinite(x) and 0<=x<=1 for x in obj['scores'].values()):raise ValueError('Invalid permutation score')
    return obj


def worker_init(bundle,cfg):
    global STATE
    with np.load(bundle,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    STATE=(arrays,cfg)
    try:os.nice(10)
    except OSError:pass


def permutation_round(index):
    arrays,cfg=STATE;start=time.perf_counter();y=shuffle_within_site(arrays['y'],arrays['sites'],cfg['permutation_seed']+index)
    scores={}
    with threadpool_limits(limits=1):
        for band in cfg['bands']:
            for model in cfg['models']:
                pred=np.full(len(y),-1,int)
                for fold in range(1,6):
                    test,p,_=fit_fold(arrays,band,model,fold,y);pred[test]=p
                if np.any(pred<0):raise ValueError('Incomplete permuted outer-fold predictions')
                scores[f'{band}/{model}']=float(balanced_accuracy_score(y,pred))
    return {'index':index,'seed':cfg['permutation_seed']+index,'scores':scores,'label_sha256':hashlib.sha256(y.tobytes()).hexdigest(),
            'elapsed_seconds':time.perf_counter()-start}


def frozen_manifest(cfg,files,bundle):
    return {'schema':1,'config':cfg,'source_sha256':{str(p.relative_to(ROOT)):tools.digest(p) for p in files},
            'bundle_sha256':tools.digest(bundle),
            'versions':{k:importlib.metadata.version(k) for k in ['numpy','scipy','pandas','scikit-learn','torch','pyyaml']},
            'encoder_scope':'Original baseline fold encoders exclude outer evaluation patients; no global Aim 1 sweep winner.',
            'inference_scope':'Holm over the 16 final fixed procedure/band cells. Does not correct the entire adaptive E1-E11 search.',
            'status':'Previously inspected population; final standard-pipeline analysis remains exploratory.'}


def observed(cfg,out,people,arrays):
    tables=[]
    for band in cfg['bands']:
        for model in cfg['models']+['majority']:
            for fold in range(1,6):
                final=out/'observed'/band.lower()/model/f'fold{fold}'
                if not tools.complete(final):
                    partial=final.with_name(final.name+'.partial')
                    if partial.exists():__import__('shutil').rmtree(partial)
                    partial.mkdir(parents=True)
                    test,p,score=fit_fold(arrays,band,model,fold,arrays['y'])
                    table=people.iloc[test][['subject_key','site','fold','true_impaired']].copy()
                    table['patient_index']=test;table['band']=band;table['model']=model;table['prediction']=p;table['score']=score
                    table.to_csv(partial/'predictions.csv',index=False)
                    tools.atomic_json(partial/'roles.json',{'train':np.flatnonzero(arrays['folds']!=fold).tolist(),'test':test.tolist(),
                                                           'selection':'Original three-fold training-only classifier tuning; fixed procedure list'})
                    tools.commit(partial,final)
                tables.append(pd.read_csv(final/'predictions.csv'))
            print(f'OBSERVED {band} {model} saved',flush=True)
    preds=pd.concat(tables,ignore_index=True);preds.to_csv(out/'predictions.csv',index=False)
    summary=[]
    for (band,model),g in preds.groupby(['band','model']):
        g=g.sort_values('patient_index');assert np.array_equal(g.patient_index,np.arange(71))
        assert np.array_equal(g.true_impaired,arrays['y']) and np.array_equal(g.fold,arrays['folds'])
        row=dict(band=band,model=model,primary=(band=='Alpha' and model=='M3'),
                 family='HGCN' if model in ORIGINAL else 'reference',
                 **CLASSIFIERS.class_metrics(arrays['y'],g.prediction.to_numpy(),arrays['folds'],arrays['sites']),
                 **CLASSIFIERS.auc_metrics(arrays['y'],g.score.to_numpy()))
        summary.append(row)
        if model in ORIGINAL:
            old=pd.read_csv(ROOT/cfg['feature_run']/band.lower()/'predictions.csv')
            assert np.array_equal(old.subject_key,people.subject_key)
            np.testing.assert_array_equal(g.prediction,old[f'prediction_{model}'])
            np.testing.assert_allclose(g.score,old[f'score_{model}'],rtol=0,atol=1e-10)
    result=pd.DataFrame(summary);result.to_csv(out/'observed_summary.csv',index=False)
    result[['band','model','tn','fp','fn','tp']].to_csv(out/'confusion.csv',index=False)
    return result


def validation_pilot(cfg,arrays):
    worker_init(ROOT/cfg['output_root']/'data_bundle.npz',cfg)
    start=time.perf_counter();record=permutation_round(0)
    for band in cfg['bands']:
        old=pd.read_csv(ROOT/cfg['feature_run']/band.lower()/'permutation_null.csv')
        for model in ORIGINAL:np.testing.assert_allclose(record['scores'][f'{band}/{model}'],old.iloc[0][model],rtol=0,atol=1e-12)
    print(f"CHECK first shuffle matches the original pilot; all 16 procedures took {time.perf_counter()-start:.1f}s",flush=True)
    return record


def run_permutations(cfg,out,arrays):
    folder=out/'permutations';folder.mkdir(exist_ok=True)
    existing={i:read_round(folder/f'round{i:04d}.json',i) for i in range(cfg['n_permutations'])}
    pending=[i for i,r in existing.items() if r is None]
    if not pending:return [existing[i] for i in range(cfg['n_permutations'])]
    def save(record):
        i=record['index']
        if i<20:
            for band in cfg['bands']:
                prior=pd.read_csv(ROOT/cfg['feature_run']/band.lower()/'permutation_null.csv')
                for model in ORIGINAL:np.testing.assert_allclose(record['scores'][f'{band}/{model}'],prior.iloc[i][model],rtol=0,atol=1e-12)
        obj=dict(record,payload_sha256=round_signature(record));tools.atomic_json(folder/f'round{i:04d}.json',obj);existing[i]=record
    # Verify exact historical compatibility before submitting the expensive continuation.
    if existing[0] is None:
        record=validation_pilot(cfg,arrays);save(record);pending.remove(0)
    done=sum(r is not None for r in existing.values());print(f'PERMUTATIONS {done}/{cfg["n_permutations"]} saved',flush=True)
    tools.atomic_json(out/'status.json',{'state':'running','phase':'permutations','saved_rounds':done,'total_rounds':cfg['n_permutations'],'workers':cfg['workers'],'updated_at':time.time()})
    ctx=multiprocessing.get_context('spawn')
    with concurrent.futures.ProcessPoolExecutor(max_workers=cfg['workers'],mp_context=ctx,initializer=worker_init,
                                                 initargs=(out/'data_bundle.npz',cfg)) as pool:
        queue=iter(pending);active={}
        for _ in range(min(len(pending),cfg['workers']*2)):
            i=next(queue);active[pool.submit(permutation_round,i)]=i
        while active:
            ready,_=concurrent.futures.wait(active,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in ready:
                index=active.pop(future)
                try:record=future.result();save(record)
                except BaseException as exc:
                    tools.atomic_json(folder/f'round{index:04d}.failed.json',{'index':index,'error':str(exc)});raise
                done+=1
                if done%10==0 or done==cfg['n_permutations']:
                    print(f'PERMUTATIONS {done}/{cfg["n_permutations"]} saved; last round {record["elapsed_seconds"]:.1f}s',flush=True)
                tools.atomic_json(out/'status.json',{'state':'running','phase':'permutations','saved_rounds':done,'total_rounds':cfg['n_permutations'],'workers':cfg['workers'],'updated_at':time.time()})
                try:i=next(queue)
                except StopIteration:continue
                active[pool.submit(permutation_round,i)]=i
    return [read_round(folder/f'round{i:04d}.json',i) for i in range(cfg['n_permutations'])]


def inference(summary,rounds,out):
    null=pd.DataFrame([r['scores'] for r in rounds]);null.insert(0,'permutation_seed',[r['seed'] for r in rounds]);null.to_csv(out/'permutation_null.csv',index=False)
    result=summary.copy();result['n_permutations']=0;result['permutation_p']=np.nan;result['null_ba_mean']=np.nan
    valid=result.model.isin(MODELS)
    for i,r in result[valid].iterrows():
        samples=null[f'{r.band}/{r.model}'].to_numpy();result.loc[i,'n_permutations']=len(samples)
        result.loc[i,'permutation_p']=(1+np.sum(samples+1e-12>=r.balanced_accuracy))/(len(samples)+1)
        result.loc[i,'null_ba_mean']=samples.mean()
    result['holm_16']=np.nan;result.loc[valid,'holm_16']=CLASSIFIERS.holm(result.loc[valid,'permutation_p'].tolist())
    result['holm_within_band_8']=np.nan
    for band in ['Alpha','Theta']:
        m=valid&result.band.eq(band);result.loc[m,'holm_within_band_8']=CLASSIFIERS.holm(result.loc[m,'permutation_p'].tolist())
    result.to_csv(out/'summary.csv',index=False)
    return result,null


def report(cfg,out,summary,null,degree):
    lines=['# Aim 2: final standard-pipeline findings','', '[Wiki home](index.md) | [Evaluation protocol](A2_01_final_evaluation_protocol.md)','',
           'Status: completed observed comparisons and 1,000 within-site permutation rounds.',
           f"Date: {datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M %Z')}.",'',
           '## What we finalized','',
           'We retained the original 71 VCI patients and the binary one-month MoCA target: normal at 26 or higher, impaired below 26.',
           'The evaluation used the same five patient folds. Every patient supplied one outer-fold prediction per procedure.',
           'The original baseline encoders stayed frozen. They excluded each outer evaluation patient from pretraining and encoder validation.','',
           'The global Aim 1 sweep winner did not enter this classification evaluation.',
           'Clinical classification used each patient\'s full visit-1 graph. The task predicted cognitive labels, so it did not hide graph edges at inference.','',
           '## Fixed procedures','',
           '| ID | Input | Classifier | Purpose |','|---|---|---|---|',
           '| M3 | Sum of corresponding-region hyperbolic distances | Geodesic-kernel SVM | Original primary readout |',
           '| M1 | 90 regional radii | Random forest | Original radius-feature readout |',
           '| M4 | 180 tangent coordinates | Logistic regression | Alternative coordinate readout |',
           '| M2 | 90 regional radii | RBF-SVM | Original nonlinear radius readout |',
           '| raw_RF / raw_SVM | 4,005 full PLV values | Matched RF / RBF-SVM | Test connectivity without HGCN |',
           '| degree_RF / degree_SVM | 90 node degrees from the full binary graph | Matched RF / RBF-SVM | Test simple hub counts |',
           '| majority | Training-majority class | Constant prediction | Minimum reference |','',
           'Random forests used 500 trees and balanced class weights. SVM and logistic settings used the original inner three-fold selection.',
           'The controls reused the same RF and RBF-SVM functions as M1 and M2. No new classifier grid or threshold search ran.',
           'Scalers fitted within the classifier training pipeline. M3 used the shared outer-training distance normalization.',
           'Frozen encoder representations make this a conditional classifier analysis. It is not fully nested encoder selection inside every inner split.','',
           '## Results','',f'![Observed balanced accuracy and permutation nulls]({STEM}_results.png)','',
           'Intervals resample patients within target class. Fold standard deviations are descriptive, not confidence intervals.',
           'Holm correction below covers the 16 fixed procedure/band cells. The majority reference has no permutation test.','',
           '| Band | Procedure | Balanced accuracy | 95% patient interval | Macro-F1 | ROC-AUC | Permutation p | Holm p, 16 cells |',
           '|---|---|---:|---|---:|---:|---:|---:|']
    for r in summary.to_dict('records'):
        p='—' if pd.isna(r['permutation_p']) else f"{r['permutation_p']:.4f}";a='—' if pd.isna(r['holm_16']) else f"{r['holm_16']:.4f}"
        lines.append(f"| {r['band']} | {r['model']} | {r['balanced_accuracy']:.1%} | {r['ba_ci_lo']:.1%}–{r['ba_ci_hi']:.1%} | {r['macro_f1']:.3f} | {r['auc']:.3f} | {p} | {a} |")
    lines+=['','## Confusion matrices and site results','',
            'Impaired is the positive class. TN and FP describe normal patients; FN and TP describe impaired patients.'.replace(';','.'),'',
            '| Band | Procedure | TN | FP | FN | TP | Sensitivity | Specificity | JHU BA | UTH BA |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary.to_dict('records'):
        lines.append(f"| {r['band']} | {r['model']} | {int(r['tn'])} | {int(r['fp'])} | {int(r['fn'])} | {int(r['tp'])} | {r['sensitivity']:.1%} | {r['specificity']:.1%} | {r['ba_JHU']:.1%} | {r['ba_UTH']:.1%} |")
    lines+=['','## Radius versus degree','',
            'For each patient, we correlated the 90 radii with the 90 binary node degrees using that patient\'s held-out fold encoder.',
            'This diagnostic uses no cognitive labels. Correlation alone does not establish that radius adds clinical information.','',
            '| Band | Median Spearman correlation | Interquartile range |','|---|---:|---|']
    for band,g in degree.groupby('band'):
        lo,hi=np.percentile(g.radius_degree_spearman,[25,75]);lines.append(f'| {band} | {g.radius_degree_spearman.median():.3f} | [{lo:.3f}, {hi:.3f}] |')
    lines+=['','## Statistical scope and limits','',
            'Each permutation shuffled the target labels within site. It preserved site-specific class counts and reran all label-dependent classifier selection.',
            'The encoders used no cognitive labels, so we kept them frozen during these shuffles.',
            'Every final procedure used 1,000 shuffles. The first 20 HGCN shuffle results reproduced the earlier pilot exactly.','',
            'The Holm family contains these 16 standard-pipeline cells. It does not correct the entire adaptive E1-E11 exploration.',
            'The population already informed earlier development. These final findings therefore remain exploratory and need independent replication.',
            'A non-significant result does not prove that brain connectivity contains no cognitive information.','',
            '## Earlier experiments','',
            'The E1-E11 experiments remain separate exploratory analyses. Their largest outer-fold scores do not replace the fixed standard-pipeline results.',
            'The Theta density lead failed its new-seed stability check. Larger dimensions, tested fine-tuning, and contrastive pretraining did not establish improvement.',
            '[E7-E10 summary](A2_E7_10_encoder_comparison_results.md) and [E11 stability report](A2_E11_theta_density_stability_results.md) preserve those results.','',
            '## Checks and evidence','',
            '- Frozen feature provenance and patient roles passed verification.',
            '- All original M1-M4 observed predictions and scores matched the earlier pilot.',
            '- Each shuffled round saved its statistics and integrity signature before the next progress update.',
            '- Every clinical scaler and classifier excluded its outer evaluation patients.',
            '- The final tables include majority, raw-connectivity, and binary-degree controls.','',
            f"Local output folder: `{cfg['output_root']}/`.",
            '[Final metrics](../results/final_evaluation/aim2/summary.csv), [confusion counts](../results/final_evaluation/aim2/confusion.csv), and [permutation nulls](../results/final_evaluation/aim2/permutation_null.csv) support this report.',
            'Patient-level features, labels, and predictions remain under ignored results.','']
    text='\n'.join(lines);(out/'report.md').write_text(text);(HERE/'wiki'/f'{STEM}_results.md').write_text(text)
    fig,axes=plt.subplots(1,2,figsize=(14,5.5),sharey=True)
    for ax,band in zip(axes,cfg['bands']):
        x=summary[summary.band.eq(band)&summary.model.isin(MODELS)].set_index('model').loc[MODELS]
        values=[null[f'{band}/{m}'].to_numpy()*100 for m in MODELS]
        ax.boxplot(values,positions=np.arange(len(MODELS)),widths=.45,showfliers=False,
                   patch_artist=True,boxprops={'facecolor':'#d9e0e8'},medianprops={'color':'#7f8c9e'})
        y=x.balanced_accuracy.to_numpy()*100;lo=x.ba_ci_lo.to_numpy()*100;hi=x.ba_ci_hi.to_numpy()*100
        ax.errorbar(np.arange(len(MODELS)),y,yerr=[y-lo,hi-y],fmt='o',capsize=3,color='#235c9e',label='Observed and patient CI')
        ax.axhline(50,ls='--',color='gray',lw=1);ax.set_xticks(np.arange(len(MODELS)),MODELS,rotation=35,ha='right')
        ax.set(title=band,ylabel='Balanced accuracy (%)',ylim=(0,100))
    axes[0].legend(loc='lower left');fig.suptitle('Aim 2: final fixed procedures — gray boxes show 1,000 within-site label shuffles')
    fig.tight_layout();fig.savefig(HERE/'wiki'/f'{STEM}_results.png',dpi=160);fig.savefig(out/'results.png',dpi=160);plt.close(fig)


def run(path,mode):
    cfg,out=read_config(path);people,arrays,degree,source=prepare(cfg);source.append(Path(path).resolve())
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock,threadpool_limits(limits=1):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bundle=out/'data_bundle.npz'
        if not bundle.exists():np.savez_compressed(bundle,**arrays)
        else:
            with np.load(bundle) as saved:
                for k,v in arrays.items():np.testing.assert_array_equal(saved[k],v)
        frozen=frozen_manifest(cfg,source,bundle)
        if (out/'manifest.json').exists():
            if json.loads((out/'manifest.json').read_text())!=frozen:raise ValueError('Frozen Aim 2 finalization inputs changed')
        else:tools.atomic_json(out/'manifest.json',frozen)
        (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False));degree.to_csv(out/'radius_degree_correlations.csv',index=False)
        tools.atomic_json(out/'status.json',{'state':'running','phase':'observed','updated_at':time.time()})
        try:
            summary=observed(cfg,out,people,arrays)
            if mode=='observed':
                tools.atomic_json(out/'status.json',{'state':'observed_complete','permutations_complete':False,'updated_at':time.time()})
                print(summary[['band','model','balanced_accuracy','auc']].to_string(index=False),flush=True);return
            if mode=='benchmark':
                record=validation_pilot(cfg,arrays);tools.atomic_json(out/'benchmark.json',record)
                tools.atomic_json(out/'status.json',{'state':'benchmark_complete','seconds_per_round':record['elapsed_seconds'],'updated_at':time.time()});return
            rounds=run_permutations(cfg,out,arrays)
            if frozen_manifest(cfg,source,bundle)!=frozen:raise ValueError('Source/input changed during inference')
            result,null=inference(summary,rounds,out);report(cfg,out,result,null,degree)
            tools.atomic_json(out/'status.json',{'state':'complete','saved_rounds':len(rounds),'total_rounds':cfg['n_permutations'],
                              'procedures_per_round':16,'n_patients':71,'updated_at':time.time()})
            print(result[['band','model','balanced_accuracy','auc','permutation_p','holm_16']].to_string(index=False),flush=True)
        except BaseException as exc:
            saved=len(list((out/'permutations').glob('round[0-9][0-9][0-9][0-9].json'))) if (out/'permutations').exists() else 0
            tools.atomic_json(out/'status.json',{'state':'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed','error':str(exc),'saved_rounds':saved,'updated_at':time.time()});raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['run','observed','benchmark','status']);p.add_argument('--config',type=Path,default=DEFAULT)
    a=p.parse_args();cfg,out=read_config(a.config)
    if a.command=='status':
        f=out/'status.json';print(f.read_text() if f.exists() else 'Not started.');return
    out.mkdir(parents=True,exist_ok=True)
    class Tee:
        def __init__(self,stream,log):self.stream,self.log=stream,log
        def write(self,s):self.stream.write(s);self.log.write(s);self.log.flush()
        def flush(self):self.stream.flush();self.log.flush()
    with (out/'run.log').open('a',buffering=1) as log:
        with contextlib.redirect_stdout(Tee(__import__('sys').stdout,log)),contextlib.redirect_stderr(Tee(__import__('sys').stderr,log)):
            run(a.config,a.command)


if __name__=='__main__':main()
