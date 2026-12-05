"""Run E12-E14 with frozen HGCN encoders and training-only classifier selection.

Commands: check, benchmark, E12, E13, E14, all, start, status, audit.
"""
from __future__ import annotations
import argparse, concurrent.futures, contextlib, fcntl, hashlib, importlib.metadata
import itertools, json, multiprocessing, os, shutil, subprocess, sys, time, warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name,'1')
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge, LinearRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, f1_score, mean_absolute_error, r2_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, KFold, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from threadpoolctl import threadpool_limits
import yaml
import A2_E1_4_classifier_comparison as prior
import A2_00_moca_baseline as baseline
from src import subnetworks
ROOT=prior.ROOT
HERE=prior.HERE
BASE=HERE/'results/aim2_extended'
NAMES={'E12':'A2_E12_classifier_sweep','E13':'A2_E13_six_month_prediction','E14':'A2_E14_functional_subnetworks'}
MODELS=['M3','M1','M4','M2']
WORK=None


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def signature(o):return hashlib.sha256(json.dumps(o,sort_keys=True,allow_nan=False).encode()).hexdigest()
def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def atomic(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(clean(o),indent=2,allow_nan=False)+'\n');q.replace(p)

def signed_save(p,o):atomic(p,dict(payload=o,sha256=signature(o)))
def signed_read(p):
    o=json.loads(Path(p).read_text())
    if signature(o['payload'])!=o['sha256']:raise ValueError(f'Damaged artifact: {p}')
    return o['payload']

def config(experiment):
    p=HERE/'config'/f'{NAMES[experiment]}.yaml';c=yaml.safe_load(p.read_text())
    assert c['experiment']==experiment and c['inner_folds']==3 and c['workers']==2 and c['threads_per_worker']==1
    assert c['n_permutations']==0 and c['bootstrap_samples']==2000
    return c,p

def specifications(exp):
    out=[]
    def add(task,band,source,mode,model,procedure):
        name='_'.join([task,band.lower(),source,mode,model,procedure])
        out.append(dict(id=name,task=task,band=band,source=source,mode=mode,model=model,procedure=procedure))
    if exp=='E12':
        for b in ['Alpha','Theta']:
            for source,mods in [('hgcn',MODELS),('raw',['M1','M2']),('degree',['M1','M2'])]:
                for m in mods:
                    for proc in ['shared','sweep']:add('current',b,source,'all',m,proc)
    if exp=='E13':
        for b in ['Alpha','Theta']:
            for m in MODELS:
                for proc in ['shared','sweep']:add('moca6m',b,'hgcn','all',m,proc)
                add('moca6m',b,'plus_moca','all',m,'sweep')
        for m in MODELS:add('moca6m','clinical','moca','all',m,'sweep')
        for m in ['carry','linear','mean']:add('moca6m','clinical','moca','all',m,'reference')
    if exp=='E14':
        for task,b,mode,m,proc in itertools.product(['current','moca6m'],['Alpha','Theta'],['subnet_means','subnet_regions'],MODELS,['shared','sweep']):
            add(task,b,'hgcn',mode,m,proc)
    assert len({s['id'] for s in out})==len(out)
    return out

def prepare(write=True):
    old,_=prior.read_config(prior.DEFAULT_CONFIG)
    people,_,files=prior.load_inputs(old)
    labs=pd.read_csv(ROOT/old['labels']).set_index('subject_key').loc[people.subject_key]
    a={'y1':labs.moca_1m.to_numpy(float),'y6':labs.moca_6m.to_numpy(float),'folds':people.fold.to_numpy(int),
       'sites':people.site.to_numpy(str),'keys':people.subject_key.to_numpy(str)}
    mask=np.isfinite(a['y6']);assert mask.sum()==52 and (a['y6'][mask]<26).sum()==16
    assert np.isfinite(a['y1']).all() and np.all((a['y6'][mask]>=0)&(a['y6'][mask]<=30))
    roi=ROOT/'VCI_FHNN/data/interim/roi_labels.txt';nets=subnetworks.subnetwork_indices(roi);files.append(roi)
    for b in ['alpha','theta']:
        p=ROOT/old['feature_run']/b/'features.npz';files.append(p)
        with np.load(p) as z:
            np.testing.assert_array_equal(z['subject_key'],a['keys'])
            for k in ['radii','tangent','D','Z']:
                if not np.isfinite(z[k]).all():raise ValueError('Non-finite cached feature')
            for mode in ['all','subnet_means','subnet_regions']:
                values={k:[] for k in ['radii','tangent','D']}
                for fold in range(5):
                    f={k:z[k][fold] for k in values} if mode=='all' else subnetworks.make_features(z['radii'][fold],z['tangent'][fold],z['Z'][fold],nets,mode)
                    for k in values:
                        v=np.asarray(f[k],float).copy()
                        if k=='D':v=(v+v.T)/2;np.fill_diagonal(v,0.)
                        if not np.isfinite(v).all():raise ValueError('Invalid subnetwork feature')
                        values[k].append(v)
                for k,v in values.items():a[f'{b}_{mode}_{k}']=np.stack(v)
        a[f'{b}_raw']=np.load(ROOT/f'VCI_FHNN/data/interim/plv_{b}.npy')[people.row.to_numpy()][:,np.triu_indices(90,1)[0],np.triu_indices(90,1)[1]]
        adj_path=ROOT/f'VCI_FHNN/data/interim/adj_top5_{b}.npy';files.append(adj_path)
        adj=np.load(adj_path)[people.row.to_numpy()];assert np.isin(adj,[0,1]).all() and np.all(adj.sum((1,2))==400)
        a[f'{b}_degree']=adj.sum(2).astype(float)
    files += [Path(__file__).resolve(),Path(baseline.classifiers.__file__).resolve(),Path(subnetworks.__file__).resolve(),ROOT/'uv.lock']
    files += [HERE/'config'/f'{v}.yaml' for v in NAMES.values()]
    files += [HERE/'scripts'/f'{v}.py' for v in NAMES.values()]
    files += [HERE/'wiki/A2_E12_14_execution_protocol.md',Path(prior.__file__).resolve(),Path(baseline.__file__).resolve()]
    if write:
        BASE.mkdir(parents=True,exist_ok=True);bundle=BASE/'data_bundle.npz'
        if not bundle.exists():np.savez_compressed(bundle,**a)
        else:
            with np.load(bundle) as z:
                assert set(z.files)==set(a)
                for k,v in a.items():np.testing.assert_array_equal(z[k],v)
        people.assign(moca_1m=a['y1'],moca_6m=a['y6']).to_csv(BASE/'population.csv',index=False)
    return a,sorted(set(files)),nets

def task_arrays(a,task):
    idx=np.arange(len(a['y1'])) if task=='current' else np.flatnonzero(np.isfinite(a['y6']))
    y=(a['y1'][idx]<26).astype(int) if task=='current' else a['y6'][idx].copy()
    return idx,y,a['folds'][idx],a['sites'][idx]

def inputs(a,s,fold):
    idx,_,_,_=task_arrays(a,s['task']);source=s['source'];b=s['band'].lower();m=s['model']
    clinical=a['y1'][idx]
    if source=='moca':return (None if m=='M3' else clinical[:,None]),None,clinical
    if source in ['raw','degree']:return a[f'{b}_{source}'][idx],None,None
    key={'M1':'radii','M2':'radii','M3':'D','M4':'tangent'}[m]
    full=a[f'{b}_{s["mode"]}_{key}'][fold-1]
    if key=='D':return None,full[np.ix_(idx,idx)],clinical if source=='plus_moca' else None
    X=full[idx]
    if source=='plus_moca':X=np.c_[X,clinical]
    return X,None,None

def grid(model,task,width,cfg):
    g=cfg['grid'];clf=task=='current'
    if model=='M1':
        ps=list(ParameterGrid(dict(n_estimators=g['forest_trees'],max_depth=g['forest_depth'],min_samples_leaf=g['forest_leaf'],max_features=g['forest_features'])))
        ps.insert(0,dict(n_estimators=500,max_depth=None,min_samples_leaf=1,max_features='sqrt' if clf else 1.0))
    elif model=='M2':
        values=dict(C=g['C'],gamma=g['gamma'])
        if not clf:values['epsilon']=g['epsilon']
        ps=list(ParameterGrid(values))
    elif model=='M3':
        values=dict(C=g['C'],lam=g['lambda'])
        if not clf:values['epsilon']=g['epsilon']
        ps=list(ParameterGrid(values))
    elif model=='M4':
        values=dict(pca=[n for n in g['pca'] if n is None or n<=width])
        values['C' if clf else 'alpha']=g['logistic_C'] if clf else g['ridge_alpha']
        ps=list(ParameterGrid(values))
    else:return [{}]
    return [clean(x) for x in ps]

def fit_predict(s,p,X,D,clinical,y,tr,te):
    clf=s['task']=='current';m=s['model'];target=y[tr]
    mu,sd=(0.,1.) if clf else (float(target.mean()),float(target.std()) or 1.)
    target=(target-mu)/sd if not clf else target
    if m in ['carry','linear','mean']:
        if m=='carry':pred=clinical[te].copy()
        elif m=='mean':pred=np.full(len(te),y[tr].mean())
        else:pred=LinearRegression().fit(clinical[tr,None],y[tr]).predict(clinical[te,None])
        return pred,-pred
    if m=='M3':
        n=len(y);Dnorm=np.zeros((n,n))
        if D is not None:
            block=D[np.ix_(tr,tr)];med=float(np.median(block[np.triu_indices(len(tr),1)])) or 1.
            Dnorm=D/med
        if clinical is not None:
            csd=float(clinical[tr].std()) or 1.
            Dnorm=Dnorm+np.abs(clinical[:,None]-clinical[None,:])/csd
        K=np.exp(-p['lam']*Dnorm)
        est=SVC(C=p['C'],kernel='precomputed',class_weight='balanced') if clf else SVR(C=p['C'],epsilon=p['epsilon'],kernel='precomputed')
        est.fit(K[np.ix_(tr,tr)],target);xt=K[np.ix_(te,tr)]
    else:
        if m=='M1':
            est=(RandomForestClassifier if clf else RandomForestRegressor)(**p,random_state=0,n_jobs=1,**({'class_weight':'balanced'} if clf else {}))
        elif m=='M2':
            est=Pipeline([('scale',StandardScaler()),('model',SVC(C=p['C'],gamma=p['gamma'],class_weight='balanced') if clf else SVR(C=p['C'],gamma=p['gamma'],epsilon=p['epsilon']))])
        else:
            steps=[('scale',StandardScaler())]
            if p['pca'] is not None:steps.append(('pca',PCA(n_components=p['pca'],svd_solver='full')))
            steps.append(('model',LogisticRegression(C=p['C'],class_weight='balanced',max_iter=5000,random_state=0) if clf else Ridge(alpha=p['alpha'])))
            est=Pipeline(steps)
        est.fit(X[tr],target);xt=X[te]
    pred=est.predict(xt)
    if clf:
        score=est.predict_proba(xt)[:,1] if m=='M1' else est.decision_function(xt)
    else:pred=pred*sd+mu;score=-pred
    return np.asarray(pred),np.asarray(score)

def measures(y,pred,score,task):
    yc=(y.astype(int) if task=='current' else (y<26).astype(int));pc=pred.astype(int) if task=='current' else (pred<25.5).astype(int)
    r=dict(balanced_accuracy=float(balanced_accuracy_score(yc,pc)),auc=float(roc_auc_score(yc,score)),macro_f1=float(f1_score(yc,pc,average='macro')))
    if task!='current':r.update(mae=float(mean_absolute_error(y,pred)),rmse=float(np.sqrt(np.mean((y-pred)**2))),r2=float(r2_score(y,pred)),spearman=float(spearmanr(y,pred).statistic) if np.std(pred)>0 else None)
    return r

def rank(metrics,task,candidate):
    return (metrics['balanced_accuracy'],metrics['auc'],metrics['macro_f1'],-candidate) if task=='current' else (-metrics['mae'],-metrics['rmse'],-candidate)

def inner_result(s,p,X,D,clinical,y,tr,cfg):
    inner=StratifiedKFold(3,shuffle=True,random_state=0) if s['task']=='current' else KFold(3,shuffle=True,random_state=0)
    pred=np.empty(len(tr));score=np.empty(len(tr));roles=[]
    for i,(it,iv) in enumerate(inner.split(tr,y[tr] if s['task']=='current' else None)):
        train,test=tr[it],tr[iv];pred[iv],score[iv]=fit_predict(s,p,X,D,clinical,y,train,test)
        roles.append(dict(train=train.tolist(),validation=test.tolist()))
    return dict(metrics=measures(y[tr],pred,score,s['task']),predictions=pred.tolist(),scores=score.tolist(),roles=roles)

def initialize_worker(bundle,cfg):
    global WORK
    with np.load(bundle,allow_pickle=False) as z:a={k:z[k] for k in z.files}
    WORK=(a,cfg)
    try:os.nice(10)
    except OSError:pass

def completed(final):
    if not (final/'complete.json').exists():return False
    for name,h in json.loads((final/'complete.json').read_text())['sha256'].items():
        if sha(final/name)!=h:raise ValueError(f'Damaged saved fold: {final}')
    return True

def fit_job(s,fold,base_path=None):
    a,cfg=WORK;out=Path(base_path) if base_path else BASE/cfg['experiment'];folder=out/'jobs'/s['id']/f'fold{fold}';final=folder/'final'
    if completed(final):return dict(id=s['id'],fold=fold,skipped=True)
    folder.mkdir(parents=True,exist_ok=True);idx,y,folds,sites=task_arrays(a,s['task']);tr=np.flatnonzero(folds!=fold);te=np.flatnonzero(folds==fold)
    assert len(tr)+len(te)==len(y) and not set(tr)&set(te)
    X,D,clinical=inputs(a,s,fold);search=[];start=time.perf_counter()
    with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if s['procedure']=='sweep':
            params=grid(s['model'],s['task'],X.shape[1] if X is not None else 0,cfg)
            for i,p in enumerate(params):
                file=folder/'search'/f'candidate{i:03d}.json'
                if file.exists():r=signed_read(file);assert r['params']==p and r['candidate']==i
                else:
                    t=time.perf_counter();r=dict(candidate=i,params=p,**inner_result(s,p,X,D,clinical,y,tr,cfg),elapsed_seconds=time.perf_counter()-t)
                    signed_save(file,r)
                search.append(r)
            best=max(search,key=lambda r:rank(r['metrics'],s['task'],r['candidate']))
            pred,score=fit_predict(s,best['params'],X,D,clinical,y,tr,te)
            choice=dict(candidate=best['candidate'],params=best['params'],inner_metrics=best['metrics'],n_candidates=len(params))
        elif s['procedure']=='shared':
            key={'M1':'radii','M2':'radii','M3':'D','M4':'tangent'}[s['model']]
            F={key:D if key=='D' else X}
            pred,score=baseline.classifiers.fit_predict(s['model'],s['task'],F,tr,te,y)
            choice=dict(helper='VCI_FHNN/scripts/aim2_classify.py',n_candidates=None)
        else:
            pred,score=fit_predict(s,{},X,D,clinical,y,tr,te);choice=dict(reference=s['model'],n_candidates=0)
        if not np.isfinite(pred).all() or not np.isfinite(score).all():raise ValueError('Non-finite outer prediction')
        partial=folder/'final.partial'
        if partial.exists():shutil.rmtree(partial)
        partial.mkdir()
        pc=pred.astype(int) if s['task']=='current' else (pred<25.5).astype(int)
        if s['model']=='carry':pc=(pred<26).astype(int)
        pd.DataFrame(dict(patient_index=idx[te],subject_key=a['keys'][idx[te]],fold=fold,site=sites[te],target=y[te],prediction=pred,score=score,predicted_class=pc)).to_csv(partial/'predictions.csv',index=False)
        atomic(partial/'selection.json',choice)
        atomic(partial/'roles.json',dict(train=idx[tr].tolist(),test=idx[te].tolist(),outer_train_local=tr.tolist(),outer_test_local=te.tolist(),spec=s))
        unique_warnings=sorted({str(w.message) for w in caught})
        atomic(partial/'runtime.json',dict(seconds=time.perf_counter()-start,warnings=unique_warnings,source='Frozen outer-fold encoder'))
        atomic(partial/'complete.json',dict(sha256={p.name:sha(p) for p in partial.iterdir() if p.is_file()}));partial.rename(final)
    return dict(id=s['id'],fold=fold,skipped=False,seconds=time.perf_counter()-start)


def boot_metrics(g,task,B=2000):
    y=g.target.to_numpy();yc=y.astype(int) if task=='current' else (y<26).astype(int);p=g.prediction.to_numpy();sc=g.score.to_numpy();pc=g.predicted_class.to_numpy(int)
    r=measures(y,p,sc,task);r['balanced_accuracy']=float(balanced_accuracy_score(yc,pc));r['macro_f1']=float(f1_score(yc,pc,average='macro'))
    tn,fp,fn,tp=confusion_matrix(yc,pc,labels=[0,1]).ravel();r.update(n=len(g),n_impaired=int(yc.sum()),n_normal=int((yc==0).sum()),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),sensitivity=tp/(tp+fn),specificity=tn/(tn+fp))
    rng=np.random.default_rng(0);i0=np.flatnonzero(yc==0);i1=np.flatnonzero(yc==1)
    inds=[np.r_[rng.choice(i0,len(i0)),rng.choice(i1,len(i1))] for _ in range(B)];ix=np.stack(inds)
    ba=((pc[ix[:,:len(i0)]]==0).mean(1)+(pc[ix[:,len(i0):]]==1).mean(1))/2
    pos=sc[ix[:,len(i0):]][:,:,None];neg=sc[ix[:,:len(i0)]][:,None,:];auc=((pos>neg)+.5*(pos==neg)).mean((1,2))
    for name,values in [('ba',ba),('auc',auc)]:r[name+'_ci_lo'],r[name+'_ci_hi']=map(float,np.percentile(values,[2.5,97.5]))
    if task!='current':
        err=np.abs(y[ix]-p[ix]).mean(1);r['mae_ci_lo'],r['mae_ci_hi']=map(float,np.percentile(err,[2.5,97.5]))
    for site in np.unique(g.site):
        sub=g.site.eq(site).to_numpy();r['ba_'+site]=float(balanced_accuracy_score(yc[sub],pc[sub]))
        if task!='current':r['mae_'+site]=float(mean_absolute_error(y[sub],p[sub]))
    return clean(r)


def load_predictions(exp,s):
    if s['model']=='selector':return pd.read_csv(BASE/exp/'selectors'/s['id']/'predictions.csv').sort_values('patient_index').reset_index(drop=True)
    return pd.concat([pd.read_csv(BASE/exp/'jobs'/s['id']/f'fold{k}'/'final/predictions.csv') for k in range(1,6)]).sort_values('patient_index').reset_index(drop=True)

def selector_rows(exp,specs):
    result=[]
    # Selection across model families, and across feature modes for E14, remains inside outer training folds.
    groups={}
    for s in specs:
        if s['procedure']=='sweep' and s['source'] in ['hgcn','plus_moca','moca']:
            groups.setdefault((s['task'],s['band'],s['source']),[]).append((exp,s))
    if exp=='E14':
        for e in ['E12','E13']:
            for s in specifications(e):
                if s['procedure']=='sweep' and s['source']=='hgcn':
                    key=(s['task'],s['band'],'hgcn')
                    if key in groups:groups[key].append((e,s))
    for (task,band,source),cases in groups.items():
        parts=[];choices=[]
        for fold in range(1,6):
            opts=[]
            for e,s in cases:
                p=BASE/e/'jobs'/s['id']/f'fold{fold}'/'final'
                c=json.loads((p/'selection.json').read_text());opts.append((rank(c['inner_metrics'],task,0),e,s,c))
            _,e,s,c=max(opts,key=lambda x:(x[0],-cases.index((x[1],x[2]))))
            parts.append(pd.read_csv(BASE/e/'jobs'/s['id']/f'fold{fold}'/'final/predictions.csv'))
            choices.append(dict(fold=fold,experiment=e,spec=s['id'],selection=c))
        g=pd.concat(parts).sort_values('patient_index').reset_index(drop=True)
        name=f'{task}_{band.lower()}_{source}_training_selector';dest=BASE/exp/'selectors'/name;dest.mkdir(parents=True,exist_ok=True)
        g.to_csv(dest/'predictions.csv',index=False);atomic(dest/'choices.json',choices)
        result.append((dict(id=name,task=task,band=band,source=source,mode='training_selected',model='selector',procedure='sweep'),g))
    return result


def aggregate(exp,cfg):
    specs=specifications(exp);items=[(s,load_predictions(exp,s)) for s in specs]+selector_rows(exp,specs)
    rows=[];pairs=[]
    for s,g in items:
        if g.subject_key.duplicated().any():raise ValueError('Duplicate outer predictions')
        r=dict(**s,**boot_metrics(g,s['task'],cfg['bootstrap_samples']));rows.append(r)
    summary=pd.DataFrame(rows);summary.to_csv(BASE/exp/'summary.csv',index=False)
    summary[['id','task','band','tn','fp','fn','tp']].to_csv(BASE/exp/'confusion.csv',index=False)
    # Paired uncertainty uses identical resampled patients and conditions on saved fitted procedures.
    a=WORK[0] if WORK else None
    for s,g in items:
        references=[]
        if s['procedure']=='sweep':
            if exp in ['E12','E13']:references=[(exp,t) for t in specs if all(t[k]==s[k] for k in ['task','band','source','mode','model']) and t['procedure']=='shared']
            elif exp=='E14' and s['source']=='hgcn':
                refexp='E12' if s['task']=='current' else 'E13'
                references=[(refexp,t) for t in specifications(refexp) if t['source']=='hgcn' and t['band']==s['band'] and t['task']==s['task'] and t['model']==s['model'] and t['procedure']==s['procedure']]
        if exp=='E14' and s['procedure']=='shared':
            re='E12' if s['task']=='current' else 'E13'
            references += [(re,t) for t in specifications(re) if t['source']=='hgcn' and t['band']==s['band'] and t['task']==s['task'] and t['model']==s['model'] and t['procedure']=='shared']
        if s['task']=='moca6m' and exp in ['E13','E14']:
            references += [('E13',t) for t in specifications('E13') if t['model'] in ['carry','linear']]
        if exp=='E13' and s['source']=='plus_moca':
            references += [('E13',t) for t in specs if t['source'] in ['moca','hgcn'] and t['procedure']=='sweep' and t['model']==s['model'] and (t['band']==s['band'] or t['band']=='clinical')]
        if s['model']=='selector' and s['source']=='plus_moca':
            references.append(('E13',dict(id='moca6m_clinical_moca_training_selector',model='selector')))
        if exp=='E14' and s['model']=='selector':
            e='E12' if s['task']=='current' else 'E13'
            references.append((e,dict(id=f'{s["task"]}_{s["band"].lower()}_hgcn_training_selector',model='selector')))
        for re,t in references:
            other=load_predictions(re,t);np.testing.assert_array_equal(g.subject_key,other.subject_key)
            y=g.target.to_numpy();yc=y.astype(int) if s['task']=='current' else (y<26).astype(int)
            rng=np.random.default_rng(0);i0=np.flatnonzero(yc==0);i1=np.flatnonzero(yc==1);ix=np.stack([np.r_[rng.choice(i0,len(i0)),rng.choice(i1,len(i1))] for _ in range(2000)])
            cp=g.predicted_class.to_numpy();cq=other.predicted_class.to_numpy();dp=(cp==yc).astype(float)-(cq==yc).astype(float)
            vals=(dp[ix[:,:len(i0)]].mean(1)+dp[ix[:,len(i0):]].mean(1))/2
            row=dict(id=s['id'],reference=t['id'],task=s['task'],band=s['band'],ba_change=float((dp[i0].mean()+dp[i1].mean())/2),ba_ci_lo=float(np.percentile(vals,2.5)),ba_ci_hi=float(np.percentile(vals,97.5)))
            if s['task']!='current':
                de=np.abs(y-g.prediction.to_numpy())-np.abs(y-other.prediction.to_numpy());vv=de[ix].mean(1);row.update(mae_change=float(de.mean()),mae_ci_lo=float(np.percentile(vv,2.5)),mae_ci_hi=float(np.percentile(vv,97.5)))
            pairs.append(row)
    pd.DataFrame(pairs).to_csv(BASE/exp/'paired_differences.csv',index=False)
    return summary


def report(exp,cfg,summary):
    out=BASE/exp;date=datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M %Z')
    lines=[f'# {exp}: {cfg["title"]}','', '[Wiki home](index.md) | [Fixed protocol](A2_E12_14_execution_protocol.md)','',f'Status: completed exploratory observed analysis. Date: {date}.','',
           '## Purpose','',cfg['purpose'],'',
           'We retained the original five patient folds and frozen baseline encoders. All evaluation patients stayed outside encoder training and validation.',
           'Each patient supplied one outer-fold prediction per procedure. Selection used inner three-fold training predictions only.','',
           'Classification selection ranked pooled inner balanced accuracy, then AUC and macro-F1. Regression selection ranked pooled inner MAE, then RMSE.',
           'Scalers, PCA, target normalization, and kernel normalization used each fitting split only.',
           'The shared reference calls Yash\'s unchanged helper. Its M3 median uses outer-training distances during inner selection.',
           'The sweep recomputes that median inside each inner split. An M3 difference therefore also includes this stricter normalization.','',
           '## Results','',f'![Results]({NAMES[exp]}_results.png)','',
           'BA means balanced accuracy. MAE measures average absolute error in MoCA points. Lower MAE and higher BA are better.',
           'The intervals resample patients within target class. They condition on saved predictions and exclude training-seed and earlier selection uncertainty.','',
           '| Task | Band | Input | Features | Method | Procedure | N | BA | 95% patient interval | AUC | MAE | R² | Spearman |',
           '|---|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|']
    for r in summary.to_dict('records'):
        fmt=lambda k:'—' if pd.isna(r.get(k,np.nan)) else f'{r[k]:.3f}'
        lines.append(f'| {r["task"]} | {r["band"]} | {r["source"]} | {r["mode"]} | {r["model"]} | {r["procedure"]} | {int(r["n"])} | {r["balanced_accuracy"]:.1%} | {r["ba_ci_lo"]:.1%}–{r["ba_ci_hi"]:.1%} | {r["auc"]:.3f} | {fmt("mae")} | {fmt("r2")} | {fmt("spearman")} |')
    lines += ['','## Interpretation rules','',
              'A training selector chooses the method inside each outer training fold. Its reported score is not the largest outer score across methods.',
              'The study population already informed earlier experiments. These results remain exploratory, even with training-only classifier selection.',
              'Frozen features make inner classifier selection conditional on the outer-fold encoder. We did not retrain encoders inside each inner split.',
              'We ran no new permutation tests for this expanded search. Existing fixed-method p-values do not validate newly tuned procedures.',
              'Paired intervals describe fixed saved procedures. They do not correct the expanded family or the earlier E1-E11 exploration.',
              'Results concern the two known sites. Transfer to another hospital remains untested.','',
              'The six-month subset contains 52 patients, including 16 impaired patients. One-month classification uses 71 patients, including 29 impaired patients.',
              'Six-month graph inputs use visit 1 only. The shared impairment rule compares predicted scores with 25.5 and true scores with 26.',
              'Carry-forward class decisions use the observed one-month score cutoff of 26, matching Yash\'s reference.',
              'The combined-input M3 kernel adds absolute one-month MoCA differences divided by training SD to normalized graph distances.',
              'M1, M2, and M4 append the one-month score as one additional feature. These combined inputs extend Yash\'s original graph-only task.','',
              'Subnetwork features use Yash\'s unchanged Baker mapping: eight overlapping networks, 52 distinct regions, and 38 unassigned regions.',
              'The SN map follows the supplementary region list. The unresolved main-text versus supplement discrepancy remains unchanged.',
              'Subnetwork means contain eight radii and 16 tangent values. Subnetwork regions contain 52 radii and 104 tangent values.',
              'Subnetwork distance definitions match Yash\'s helper. They compare corresponding regions between patients.','',
              '## Saved evidence','',
              f'Local outputs: `HGCN/results/aim2_extended/{exp}/`.',
              'The folder contains every inner candidate, outer-fold selection, prediction, patient role, warning, and timing.',
              'The manifest fixes source, configuration, input, and dependency fingerprints. Patient-level outputs remain ignored by Git.',
              '[Aggregate metrics](../results/aim2_extended/'+exp+'/summary.csv) and [paired changes](../results/aim2_extended/'+exp+'/paired_differences.csv) support this report.','']
    text='\n'.join(lines);(out/'report.md').write_text(text);(HERE/'wiki'/f'{NAMES[exp]}_results.md').write_text(text)
    tasks=list(summary.task.unique());fig,axes=plt.subplots(len(tasks),2,figsize=(15,5*len(tasks)),squeeze=False)
    for row,task in enumerate(tasks):
        d=summary[summary.task.eq(task)];d=d[d.procedure.eq('sweep')|d.procedure.eq('reference')]
        if exp=='E14':d=d[d.model.eq('selector')|d.model.eq('M4')]
        elif exp=='E12':d=d[d.source.eq('hgcn')|d.model.eq('selector')]
        elif exp=='E13':d=d[d.model.isin(['selector','carry','linear','mean'])]
        for col,band in enumerate(['Alpha','Theta']):
            ax=axes[row,col];x=d[d.band.isin([band,'clinical'])].copy();labels=[f'{r.source}/{r.mode}/{r.model}' for r in x.itertuples()]
            vals=x.balanced_accuracy.to_numpy()*100 if task=='current' else x.mae.to_numpy();lo=x.ba_ci_lo.to_numpy()*100 if task=='current' else x.mae_ci_lo.to_numpy();hi=x.ba_ci_hi.to_numpy()*100 if task=='current' else x.mae_ci_hi.to_numpy()
            ax.errorbar(np.arange(len(x)),vals,yerr=[np.maximum(0,vals-lo),np.maximum(0,hi-vals)],fmt='o',capsize=3)
            ax.set_xticks(np.arange(len(x)),labels,rotation=55,ha='right',fontsize=8);ax.set_title(f'{band}: {task}');ax.set_ylabel('Balanced accuracy (%)' if task=='current' else 'MAE (MoCA points)')
            if task=='current':ax.axhline(50,color='gray',ls='--');ax.set_ylim(0,100)
    fig.suptitle(f'{exp}: training-only selection, exploratory outer-fold results');fig.tight_layout();fig.savefig(out/'results.png',dpi=150);fig.savefig(HERE/'wiki'/f'{NAMES[exp]}_results.png',dpi=150);plt.close(fig)


def source_manifest(exp,cfg,files):
    return dict(experiment=exp,config=cfg,specifications=specifications(exp),source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},bundle_sha256=sha(BASE/'data_bundle.npz'),versions={k:importlib.metadata.version(k) for k in ['numpy','scipy','scikit-learn','pandas','torch','pyyaml']},selection='Pooled inner three-fold BA/AUC/F1 for current; MAE/RMSE for six-month score',inference='Exploratory observed results. No new permutation p-values.')


def execute(exp,a,files):
    cfg,_=config(exp);out=BASE/exp;out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=source_manifest(exp,cfg,files)
        if (out/'manifest.json').exists():assert json.loads((out/'manifest.json').read_text())==manifest,'Frozen experiment changed'
        else:atomic(out/'manifest.json',manifest)
        specs=specifications(exp);jobs=[(s,k) for s in specs for k in range(1,6)]
        pending=[(s,k) for s,k in jobs if not completed(out/'jobs'/s['id']/f'fold{k}'/'final')];done=len(jobs)-len(pending)
        atomic(out/'status.json',dict(state='running',saved_folds=done,total_folds=len(jobs),updated_at=time.time()))
        print(f'{exp}: {done}/{len(jobs)} outer folds saved; {len(pending)} pending',flush=True)
        ctx=multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=ctx,initializer=initialize_worker,initargs=(BASE/'data_bundle.npz',cfg)) as pool:
            queue=iter(pending);active={}
            for _ in range(min(4,len(pending))):
                s,k=next(queue);active[pool.submit(fit_job,s,k)]=(s,k)
            while active:
                ready,_=concurrent.futures.wait(active,return_when=concurrent.futures.FIRST_COMPLETED)
                for f in ready:
                    s,k=active.pop(f)
                    try:r=f.result()
                    except BaseException as e:
                        atomic(out/'status.json',dict(state='failed',spec=s['id'],fold=k,error=repr(e),saved_folds=done,total_folds=len(jobs)));raise
                    done+=1;print(f'{exp} {done}/{len(jobs)} saved: {s["id"]} fold {k} ({r.get("seconds",0):.1f}s)',flush=True)
                    atomic(out/'status.json',dict(state='running',saved_folds=done,total_folds=len(jobs),last_job=s['id'],updated_at=time.time()))
                    try:ns,nk=next(queue)
                    except StopIteration:continue
                    active[pool.submit(fit_job,ns,nk)]=(ns,nk)
        assert source_manifest(exp,cfg,files)==manifest,'Source changed during run'
        initialize_worker(BASE/'data_bundle.npz',cfg)
        summary=aggregate(exp,cfg);report(exp,cfg,summary)
        atomic(out/'status.json',dict(state='complete',saved_folds=len(jobs),total_folds=len(jobs),summary_rows=len(summary),updated_at=time.time()))
        print(f'{exp}: REPORT SAVED',flush=True)


def audit():
    a,files,_=prepare();checks=[]
    for exp in NAMES:
        cfg,_=config(exp);out=BASE/exp;assert json.loads((out/'status.json').read_text())['state']=='complete'
        assert json.loads((out/'manifest.json').read_text())==source_manifest(exp,cfg,files)
        initialize_worker(BASE/'data_bundle.npz',cfg)
        count=0;candidate_count=0;hashes={}
        for s in specifications(exp):
            idx,y,folds,sites=task_arrays(a,s['task'])
            for fold in range(1,6):
                folder=out/'jobs'/s['id']/f'fold{fold}';final=folder/'final';assert completed(final)
                tr=np.flatnonzero(folds!=fold);te=np.flatnonzero(folds==fold)
                roles=json.loads((final/'roles.json').read_text());assert roles['train']==idx[tr].tolist() and roles['test']==idx[te].tolist()
                g=pd.read_csv(final/'predictions.csv');np.testing.assert_array_equal(g.patient_index,idx[te]);np.testing.assert_array_equal(g.target,y[te])
                choice=json.loads((final/'selection.json').read_text());X,D,clinical=inputs(a,s,fold)
                if s['procedure']=='sweep':
                    params=grid(s['model'],s['task'],X.shape[1] if X is not None else 0,cfg);records=[]
                    for j,p in enumerate(params):
                        r=signed_read(folder/'search'/f'candidate{j:03d}.json');assert r['params']==p
                        met=measures(y[tr],np.asarray(r['predictions']),np.asarray(r['scores']),s['task'])
                        assert met==r['metrics']
                        for z in r['roles']:
                            assert not set(z['train'])&set(z['validation']) and set(z['train'])|set(z['validation'])==set(tr)
                            assert not set(z['train']+z['validation'])&set(te)
                        records.append(r);candidate_count+=1
                    best=max(records,key=lambda z:rank(z['metrics'],s['task'],z['candidate']));assert best['candidate']==choice['candidate']
                    p,score=fit_predict(s,choice['params'],X,D,clinical,y,tr,te)
                elif s['procedure']=='shared':
                    key={'M1':'radii','M2':'radii','M3':'D','M4':'tangent'}[s['model']];p,score=baseline.classifiers.fit_predict(s['model'],s['task'],{key:D if key=='D' else X},tr,te,y)
                else:p,score=fit_predict(s,{},X,D,clinical,y,tr,te)
                np.testing.assert_allclose(g.prediction,p,rtol=0,atol=1e-10);np.testing.assert_allclose(g.score,score,rtol=0,atol=1e-10)
                for file in folder.rglob('*'):
                    if file.is_file():hashes[str(file.relative_to(out))]=sha(file)
                count+=1
        # Audit original full-region shared current results against their earlier published metrics.
        sm=pd.read_csv(out/'summary.csv')
        if exp=='E12':
            old=pd.read_csv(HERE/'results/final_evaluation/aim2/summary.csv')
            for s in specifications(exp):
                if s['procedure']!='shared':continue
                m=s['model'] if s['source']=='hgcn' else f'{s["source"]}_{"RF" if s["model"]=="M1" else "SVM"}'
                o=old[(old.band==s['band'])&(old.model==m)].iloc[0];r=sm[sm.id==s['id']].iloc[0]
                for k in ['balanced_accuracy','auc','macro_f1']:np.testing.assert_allclose(r[k],o[k],atol=1e-12,rtol=0)
        rebuilt=aggregate(exp,cfg)
        for c in sm.select_dtypes(include=np.number).columns:np.testing.assert_allclose(sm[c],rebuilt[c],atol=1e-10,rtol=0,equal_nan=True)
        assert all(sha(out/n)==h for n,h in hashes.items())
        record=dict(status='passed',outer_fold_predictions_reproduced=count,inner_candidates_checked=candidate_count,source_fingerprints_unchanged=True,training_only_selection_checked=True,aggregate_metrics_reproduced=True,cached_job_bytes_unchanged=True)
        atomic(out/'audit.json',record);checks.append(dict(experiment=exp,**record));print('AUDIT PASSED',exp,flush=True)
    atomic(BASE/'audit.json',checks)


def status():
    for e in NAMES:
        p=BASE/e/'status.json'
        print(e+': '+(p.read_text().strip() if p.exists() else 'not started'))
    candidates=len(list(BASE.glob('E*/jobs/*/fold*/search/candidate*.json')))
    print('Saved inner candidates:',candidates)
    print('Log:',BASE/'workflow.log')


def run_main(command):
    with threadpool_limits(limits=1):
        a,files,nets=prepare();print('INPUTS VERIFIED: 71 one-month patients, 52 six-month patients, 8 subnetworks, 52 distinct ROIs',flush=True)
        if command=='check':
            print({e:dict(procedures=len(specifications(e)),outer_jobs=5*len(specifications(e))) for e in NAMES});return
        if command=='audit':audit();return
        if command=='benchmark':
            cfg,_=config('E12');initialize_worker(BASE/'data_bundle.npz',cfg);s=next(s for s in specifications('E12') if s['procedure']=='sweep' and s['model']=='M1' and s['source']=='hgcn')
            print(fit_job(s,1,BASE/'benchmark'));return
        for exp in (list(NAMES) if command=='all' else [command]):execute(exp,a,files)
        if command=='all':audit();print('ALL E12-E14 EXPERIMENTS AND AUDITS COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['check','benchmark','E12','E13','E14','all','start','status','audit']);args=p.parse_args()
    if args.command=='status':status();return
    if args.command=='start':
        BASE.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,'-u',str(Path(__file__).resolve()),'all']
        if sys.platform=='darwin':command=['caffeinate','-i']+command
        with (BASE/'launcher.log').open('a') as log:
            proc=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        atomic(BASE/'launcher.json',dict(pid=proc.pid,started_at=time.time()));print('Started independent workflow, PID',proc.pid);return
    BASE.mkdir(parents=True,exist_ok=True)
    with (BASE/'.workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        class Tee:
            def __init__(self,stream,log):self.stream,self.log=stream,log
            def write(self,s):self.stream.write(s);self.log.write(s);self.log.flush()
            def flush(self):self.stream.flush();self.log.flush()
        with (BASE/'workflow.log').open('a',buffering=1) as log,contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
            run_main(args.command)


if __name__=='__main__':main()
