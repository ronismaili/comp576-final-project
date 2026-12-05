"""Run fixed Alpha subnetwork follow-ups E15-E18 with resumable artifacts."""
from __future__ import annotations
import argparse,contextlib,copy,fcntl,importlib.metadata,itertools,json,os,shutil,subprocess,sys,time,warnings
from functools import lru_cache
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','LOKY_MAX_CPU_COUNT']:os.environ.setdefault(n,'1')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
# Establish precision before graph normalization, matching the original training path.
torch.set_default_dtype(torch.float64)
import joblib,yaml
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression,LinearRegression
from sklearn.model_selection import GridSearchCV,KFold,StratifiedKFold
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,f1_score
from threadpoolctl import threadpool_limits
import A2_E12_14_prediction_studies as old
import A2_E7_10_encoder_studies as study
ROOT,HERE=old.ROOT,old.HERE
BASE=HERE/'results/subnetwork_followup'
NAMES={'E15':'A2_E15_subnetwork_seed_stability','E16':'A2_E16_region_count_controls','E17':'A2_E17_six_month_classifier','E18':'A2_E18_subnetwork_moca_added_value'}
sha,atomic,clean,signed_save,signed_read=old.sha,old.atomic,old.clean,old.signed_save,old.signed_read
A=None
CFG=None


def configs():
 out={e:yaml.safe_load((HERE/'config'/f'{name}.yaml').read_text()) for e,name in NAMES.items()}
 c=out['E15']
 for e,v in out.items():
  assert v['experiment']==e
  for k in ['seeds','new_seeds','folds','band','random_mask_seed','random_masks','C','ridge_alpha','bootstrap_samples','permutations_if_stable','threads']:
   assert v[k]==c[k]
 assert c['seeds']==[0,1,2,3] and c['new_seeds']==[1,2,3] and c['folds']==[1,2,3,4,5] and c['band']=='Alpha'
 assert c['threads']==1 and c['random_masks']==25 and c['bootstrap_samples']==2000 and c['permutations_if_stable']==1000
 return out


def prepare(write=True):
 global A,CFG
 allcfg=configs();CFG=allcfg['E15']
 a,files,nets=old.prepare(write=False)
 oldcfg,_=old.prior.read_config(old.prior.DEFAULT_CONFIG);people,_,extra=old.prior.load_inputs(oldcfg);files+=extra
 idx=np.flatnonzero(np.isfinite(a['y6']));assert len(idx)==52
 A={'idx':idx,'y1':a['y1'][idx],'y6':a['y6'][idx],'yc':(a['y6'][idx]<26).astype(int),'folds':a['folds'][idx],'sites':a['sites'][idx],'keys':a['keys'][idx],'all_keys':a['keys'],'rows':people.row.to_numpy(int)}
 roi=ROOT/'VCI_FHNN/data/interim/roi_labels.txt';labels=roi.read_text().splitlines();pairs={}
 for i,label in enumerate(labels):
  side,name=label.split(' ',1);assert side in ['Left','Right'];pairs.setdefault(name,[]).append(i)
 assert len(pairs)==45 and all(len(v)==2 for v in pairs.values())
 bilateral=np.array([pairs[k] for k in sorted(pairs)]);functional=np.unique(np.concatenate(list(nets.values())));assert len(functional)==52
 rng=np.random.default_rng(CFG['random_mask_seed']);masks={'functional':functional.tolist(),'all':list(range(90))};seen={tuple(functional)}
 while len(masks)<27:
  selected=np.sort(bilateral[rng.choice(45,26,replace=False)].ravel())
  if tuple(selected) in seen:continue
  seen.add(tuple(selected));masks[f'random{len(masks)-2:02d}']=selected.tolist()
 A['masks']=masks
 enc,common=study.hgcn.read_config(ROOT/'HGCN/config/A1_01_link_prediction.yaml')
 assert enc['model']['intrinsic_dim']==2 and enc['model']['hidden_dim']==24 and enc['model']['activation'] is None
 files += [Path(__file__).resolve(),roi,old.prior.DEFAULT_CONFIG,HERE/'config/A1_01_link_prediction.yaml',HERE/'config/A2_00_moca_baseline.yaml']
 files += [HERE/'config'/f'{v}.yaml' for v in NAMES.values()]+[HERE/'scripts'/f'{v}.py' for v in NAMES.values()]
 files += [Path(study.__file__).resolve(),Path(study.hgcn.__file__).resolve(),ROOT/'VCI_FHNN/scripts/aim1_train_fold.py']
 files += list(study.hgcn.UPSTREAM_ROOT.rglob('*.py'))
 for seed in [0]:
  for fold in CFG['folds']:files.append(HERE/'results/run_2c0ecef539/alpha'/f'seed{seed}'/f'fold{fold}/checkpoint.pt')
 files=sorted(set(files))
 if write:
  BASE.mkdir(parents=True,exist_ok=True)
  bundle=BASE/'population.npz';arrays={k:v for k,v in A.items() if k!='masks'}
  if not bundle.exists():np.savez_compressed(bundle,**arrays)
  else:
   with np.load(bundle) as z:
    assert set(z.files)==set(arrays)
    for k,v in arrays.items():np.testing.assert_array_equal(z[k],v)
  mp=BASE/'region_masks.json'
  if mp.exists():assert json.loads(mp.read_text())==masks
  else:atomic(mp,masks)
  frozen=dict(configs=allcfg,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},population_sha256=sha(bundle),region_masks_sha256=sha(mp),versions={k:importlib.metadata.version(k) for k in ['torch','numpy','scipy','scikit-learn','pandas','pyyaml']},primary='Mean paired six-month BA change across new encoder seeds 1,2,3: functional 52 regions minus all 90. Historical seed zero is secondary.',scope='Reused patient population. Conditional classifier CV. New seeds are not new patients.')
  m=BASE/'manifest.json'
  if m.exists():assert json.loads(m.read_text())==frozen,'Frozen study changed'
  else:atomic(m,frozen)
 return enc,common,people,files


def complete(p):return study.complete(p)

def encode_job(seed,fold,enc,common,people,adj,graphs,man,splits):
 out=BASE/'E15/encoders'/f'seed{seed}'/f'fold{fold}'
 if complete(out):print(f'SKIP encoder seed{seed} fold{fold}',flush=True);return
 partial=out.with_name(out.name+'.partial')
 if partial.exists():shutil.rmtree(partial)
 partial.mkdir(parents=True)
 current=copy.deepcopy(enc);current['study'].update(bands=['Alpha'],folds=[fold],seeds=[seed])
 fg=study.hgcn.shared.fold_graphs(man,splits,fold)
 keys=set(A['keys'][A['folds']==fold]);seen=set(man.loc[man.row.isin(fg.train+fg.val),'subject_key']);assert not keys&seen
 print(f'START encoder seed{seed} fold{fold}',flush=True);start=time.perf_counter()
 if seed==0:
  src=HERE/'results/run_2c0ecef539/alpha/seed0'/f'fold{fold}'
  (partial/'model').mkdir();shutil.copy2(src/'checkpoint.pt',partial/'model/checkpoint.pt')
  with np.load(HERE/'results/aim2/run_c8f0742f0d/alpha/features.npz') as z:
   np.testing.assert_array_equal(z['subject_key'],A['all_keys']);Z=z['Z'][fold-1].copy()
  audit=dict(reused_historical=True,checkpoint_source=str(src.relative_to(ROOT)))
 else:
  audit=study.hgcn.train_fold(current,common,graphs,man,splits,'Alpha',fold,seed,partial/'model')
  model=study.hgcn.HGCNModel(current,90);model.load_state_dict(torch.load(partial/'model/checkpoint.pt',map_location='cpu',weights_only=True))
  Z=study.encode_people(model,[study.normalized_input(adj[r]) for r in people.row]);audit['reused_historical']=False
 f,error=study.geometry(Z);np.savez_compressed(partial/'features.npz',Z=Z,**f)
 (partial/'encoder_config.yaml').write_text(yaml.safe_dump(current,sort_keys=False))
 audit.update(seed=seed,fold=fold,training_rows=fg.train,validation_rows=fg.val,test_rows=fg.test,encoder_outer_overlap=0,constraint_error=error,elapsed_seconds=time.perf_counter()-start)
 atomic(partial/'audit.json',audit);study.commit(partial,out)
 print(f'DONE encoder seed{seed} fold{fold} ({audit["elapsed_seconds"]:.1f}s)',flush=True)


@lru_cache(maxsize=20)
def tangent(seed,fold):
 folder=BASE/'E15/encoders'/f'seed{seed}'/f'fold{fold}';assert complete(folder)
 with np.load(folder/'features.npz') as z:return z['tangent'][A['idx']].reshape(52,90,2).copy()


def features(seed,fold,mode):
 if mode in ['moca_only','linear','carry','mean']:return A['y1'][:,None]
 mask=A['masks']['functional' if mode=='plus_moca' else mode]
 x=tangent(seed,fold)[:,mask].reshape(52,-1)
 return np.c_[x,A['y1']] if mode=='plus_moca' else x


def specs(exp):
 if exp=='E15':return [dict(seed=s,mode=m,method='ridge') for s,m in itertools.product(CFG['seeds'],['all','functional'])]
 if exp=='E16':return [dict(seed=s,mode=f'random{j:02d}',method='ridge') for s,j in itertools.product(CFG['seeds'],range(CFG['random_masks']))]
 if exp=='E17':return [dict(seed=s,mode=m,method='logistic') for s,m in itertools.product(CFG['seeds'],['all','functional'])]
 if exp=='E18':return [dict(seed=s,mode='plus_moca',method=m) for s,m in itertools.product(CFG['seeds'],['ridge','logistic'])]+[dict(seed=-1,mode='moca_only',method=m) for m in ['ridge','logistic']]+[dict(seed=-1,mode=m,method='reference') for m in ['linear','carry','mean']]
 raise ValueError(exp)

def ident(s):return f'seed{s["seed"]}_{s["mode"]}_{s["method"]}'

def logistic_model(C):return Pipeline([('scale',StandardScaler()),('model',LogisticRegression(C=C,class_weight='balanced',max_iter=5000,random_state=0))])

def fit(X,method,mode,tr,te,y6=None):
 y=A['y6'] if y6 is None else np.asarray(y6);yc=(y<26).astype(int)
 if method=='reference':
  if mode=='carry':p=A['y1'][te].copy()
  elif mode=='mean':p=np.full(len(te),y[tr].mean())
  else:p=LinearRegression().fit(A['y1'][tr,None],y[tr]).predict(A['y1'][te,None])
  return p,-p,dict(reference=mode),None
 if method=='ridge':
  mu,sd=float(y[tr].mean()),float(y[tr].std()) or 1.
  est=GridSearchCV(Pipeline([('scale',StandardScaler()),('model',Ridge())]),{'model__alpha':CFG['ridge_alpha']},cv=KFold(3,shuffle=True,random_state=0),scoring='neg_mean_absolute_error').fit(X[tr],(y[tr]-mu)/sd)
  p=est.predict(X[te])*sd+mu
  return p,-p,dict(best_params=est.best_params_,inner_scores=est.cv_results_['mean_test_score'].tolist(),target_mean=mu,target_sd=sd,inner_target_scope='Shared original helper: outer-training affine scale'),est
 inner=StratifiedKFold(3,shuffle=True,random_state=0);candidates=[]
 for C in CFG['C']:
  p=np.empty(len(tr),int);sc=np.empty(len(tr));roles=[]
  for it,iv in inner.split(tr,yc[tr]):
   a,b=tr[it],tr[iv];est=logistic_model(C).fit(X[a],yc[a]);p[iv]=est.predict(X[b]);sc[iv]=est.decision_function(X[b]);roles.append(dict(train=a.tolist(),validation=b.tolist()))
  score=(float(balanced_accuracy_score(yc[tr],p)),float(roc_auc_score(yc[tr],sc)))
  candidates.append(dict(C=C,ba=score[0],auc=score[1],predictions=p.tolist(),scores=sc.tolist(),roles=roles))
 best=max(range(len(candidates)),key=lambda j:(candidates[j]['ba'],candidates[j]['auc'],-j));est=logistic_model(candidates[best]['C']).fit(X[tr],yc[tr]);p=est.predict(X[te]);sc=est.decision_function(X[te])
 return p,sc,dict(best_candidate=best,best_params=dict(C=candidates[best]['C']),candidates=candidates),est


def run_readout(exp,s,fold):
 out=BASE/exp/'jobs'/ident(s)/f'fold{fold}'
 if complete(out):return False
 partial=out.with_name(out.name+'.partial')
 if partial.exists():shutil.rmtree(partial)
 partial.mkdir(parents=True);tr=np.flatnonzero(A['folds']!=fold);te=np.flatnonzero(A['folds']==fold)
 X=features(s['seed'],fold,s['mode']);start=time.perf_counter()
 with warnings.catch_warnings(record=True) as w:
  warnings.simplefilter('always');p,score,choice,model=fit(X,s['method'],s['mode'],tr,te)
 pc=p.astype(int) if s['method']=='logistic' else (p<(26 if s['mode']=='carry' else 25.5)).astype(int)
 assert np.isfinite(p).all() and np.isfinite(score).all()
 g=pd.DataFrame(dict(patient_index=te,subject_key=A['keys'][te],site=A['sites'][te],fold=fold,moca_6m=A['y6'][te],true_impaired=A['yc'][te],target=A['yc'][te] if s['method']=='logistic' else A['y6'][te],prediction=p,score=score,predicted_class=pc))
 g.to_csv(partial/'predictions.csv',index=False);atomic(partial/'selection.json',choice);atomic(partial/'roles.json',dict(train=tr.tolist(),test=te.tolist(),spec=s))
 if model is not None:joblib.dump(model,partial/'classifier.joblib')
 atomic(partial/'runtime.json',dict(seconds=time.perf_counter()-start,warnings=sorted({str(x.message) for x in w})))
 study.commit(partial,out);return True


def pred(exp,s):
 return pd.concat([pd.read_csv(BASE/exp/'jobs'/ident(s)/f'fold{f}/predictions.csv') for f in CFG['folds']]).sort_values('patient_index').reset_index(drop=True)

def summarize(exp):
 items=[(exp,s) for s in specs(exp)]
 if exp in ['E16','E17']:items += [('E15',s) for s in specs('E15')]
 if exp=='E18':items += [('E15',s) for s in specs('E15') if s['mode']=='functional']+[('E17',s) for s in specs('E17') if s['mode']=='functional']
 rows=[]
 for origin,s in items:
  g=pred(origin,s);assert len(g)==52 and np.array_equal(g.subject_key,A['keys']) and np.array_equal(g.fold,A['folds'])
  r=old.boot_metrics(g,'current' if s['method']=='logistic' else 'moca6m',CFG['bootstrap_samples'])
  rows.append(dict(origin=origin,id=ident(s),**s,historical=s['seed']==0,**r))
 sm=pd.DataFrame(rows);sm.to_csv(BASE/exp/'per_seed_metrics.csv',index=False)
 return sm


def arrays(exp,mode,method,seeds):
 values=[]
 for s in seeds:
  g=pred(exp,dict(seed=s,mode=mode,method=method));values.append(g)
 return values

def paired(left,right,label):
 assert len(left)==len(right)
 for g,h in zip(left,right):np.testing.assert_array_equal(g.subject_key,h.subject_key)
 p=np.stack([g.predicted_class.to_numpy(int) for g in left]);q=np.stack([g.predicted_class.to_numpy(int) for g in right]);y=A['yc'];groups=[np.flatnonzero(y==c) for c in [0,1]]
 dp=(p==y).astype(float)-(q==y).astype(float);rng=np.random.default_rng(0);ix=np.stack([np.r_[rng.choice(groups[0],len(groups[0])),rng.choice(groups[1],len(groups[1]))] for _ in range(CFG['bootstrap_samples'])])
 values=(dp[:,ix[:,:len(groups[0])]].mean((0,2))+dp[:,ix[:,len(groups[0]):]].mean((0,2)))/2
 ba_left=float(sum((p[:,i]==c).mean() for c,i in enumerate(groups))/2);ba_right=float(sum((q[:,i]==c).mean() for c,i in enumerate(groups))/2)
 r=dict(analysis=label,n_patients=52,n_seeds=len(left),ba_left=ba_left,ba_right=ba_right,ba_change=ba_left-ba_right,ba_ci_lo=float(np.percentile(values,2.5)),ba_ci_hi=float(np.percentile(values,97.5)))
 for site in np.unique(A['sites']):
  mask=A['sites']==site;ys=y[mask];r['ba_change_'+site]=float(np.mean([balanced_accuracy_score(ys,a[mask])-balanced_accuracy_score(ys,b[mask]) for a,b in zip(p,q)]))
 if all(np.array_equal(g.target.to_numpy(),A['y6']) for g in left+right):
  err=np.stack([np.abs(g.prediction.to_numpy()-A['y6'])-np.abs(h.prediction.to_numpy()-A['y6']) for g,h in zip(left,right)])
  boot=err[:,ix].mean((0,2));r.update(mae_change=float(err.mean()),mae_ci_lo=float(np.percentile(boot,2.5)),mae_ci_hi=float(np.percentile(boot,97.5)))
 return r


def stage_analysis(exp,sm):
 changes=[]
 if exp=='E15':
  for seeds,label in [([s],f'seed{s}') for s in CFG['seeds']]+[(CFG['new_seeds'],'new_seed_mean'),(CFG['seeds'],'all_seed_mean')]:
   changes.append(paired(arrays('E15','functional','ridge',seeds),arrays('E15','all','ridge',seeds),label))
 if exp=='E16':
  records=[]
  for mode in ['functional']+[f'random{j:02d}' for j in range(25)]:
   origin='E15' if mode=='functional' else 'E16';gs=arrays(origin,mode,'ridge',CFG['new_seeds']);records.append(dict(mode=mode,mean_ba=float(np.mean([balanced_accuracy_score(A['yc'],g.predicted_class) for g in gs])),mean_mae=float(np.mean([np.abs(g.prediction-A['y6']).mean() for g in gs]))))
  pd.DataFrame(records).to_csv(BASE/exp/'region_count_comparison.csv',index=False)
 if exp=='E17':
  changes += [paired(arrays('E17','functional','logistic',CFG['new_seeds']),arrays('E17','all','logistic',CFG['new_seeds']),'functional_minus_all_direct_classification'),paired(arrays('E17','functional','logistic',CFG['new_seeds']),arrays('E15','functional','ridge',CFG['new_seeds']),'direct_classification_minus_score_conversion')]
 if exp=='E18':
  for method in ['ridge','logistic']:
   combined=arrays('E18','plus_moca',method,CFG['new_seeds']);clinical=pred('E18',dict(seed=-1,mode='moca_only',method=method));changes.append(paired(combined,[clinical]*3,'combined_minus_moca_only_'+method))
  linear=pred('E18',dict(seed=-1,mode='linear',method='reference'));combined=arrays('E18','plus_moca','ridge',CFG['new_seeds']);changes.append(paired(combined,[linear]*3,'combined_minus_linear_moca_reference'))
 pd.DataFrame(changes).to_csv(BASE/exp/'paired_changes.csv',index=False)
 return pd.DataFrame(changes)


def mean_table(sm):
 new=sm[sm.seed.isin(CFG['new_seeds'])|sm.seed.eq(-1)]
 columns=[k for k in ['balanced_accuracy','auc','mae','r2','ba_JHU','ba_UTH'] if k in sm]
 return new.groupby(['origin','mode','method'],sort=False)[columns].mean().reset_index()


def report(exp,sm,changes):
 title=configs()[exp]['title'];out=BASE/exp;mt=mean_table(sm)
 lines=[f'# {exp}: {title}','', '[Wiki home](index.md) | [Protocol](A2_E15_18_execution_protocol.md)','',
        f'Status: completed exploratory experiment. Date: {datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d %H:%M %Z")}.','',
        '## Design','',configs()[exp]['purpose'],'',
        'Alpha encoders use the original 90-node, 200-edge graph construction and five patient folds.',
        'Historical encoder seed zero supplies context. New seeds one, two, and three form the primary analysis.',
        'All evaluations use the same 52 patients, including 16 impaired patients at six months.',
        'The 52-region restriction changes the readout after embedding. It does not change encoder graphs.','',
        'Ridge repeats the original M4 score-regression helper and its MAE-based inner selection.',
        'Direct logistic classifiers select C from four values using pooled inner three-fold balanced accuracy, then AUC.',
        'Regression class decisions threshold predicted scores at 25.5. True impairment means a score below 26.',
        'Combined models append one-month MoCA as an additional feature. Clinical-only models use the same fitting rules.','',
        '## Primary new-seed averages','',
        'Each entry averages patient-level performance across the three new encoder seeds. Clinical references require only one fit per fold.',
        'Seeds do not add patients. They do not provide independent clinical replication.','',
        '| Origin | Features | Procedure | BA | AUC | MAE | R² | JHU BA | UTH BA |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
 for r in mt.to_dict('records'):
  f=lambda k:'—' if pd.isna(r.get(k,np.nan)) else f'{r[k]:.3f}'
  lines.append(f'| {r["origin"]} | {r["mode"]} | {r["method"]} | {r["balanced_accuracy"]:.1%} | {r["auc"]:.3f} | {f("mae")} | {f("r2")} | {r["ba_JHU"]:.1%} | {r["ba_UTH"]:.1%} |')
 lines += ['', '## Paired changes','',
           'Positive BA changes favor the left-hand procedure. Negative MAE changes favor it.',
           'Intervals use 2,000 class-stratified patient resamples. Each resample retains all seeds and both paired procedures.',
           'The intervals condition on the saved fits. They exclude unseen-site uncertainty and the earlier experiment selection.','',
           '| Comparison | BA change, pp | 95% interval, pp | MAE change | 95% MAE interval | JHU change, pp | UTH change, pp |',
           '|---|---:|---|---:|---|---:|---:|']
 for r in changes.to_dict('records'):
  mc='—' if 'mae_change' not in r or pd.isna(r['mae_change']) else f'{r["mae_change"]:+.3f}';ci='—' if mc=='—' else f'[{r["mae_ci_lo"]:+.3f}, {r["mae_ci_hi"]:+.3f}]'
  lines.append(f'| {r["analysis"]} | {100*r["ba_change"]:+.2f} | [{100*r["ba_ci_lo"]:+.2f}, {100*r["ba_ci_hi"]:+.2f}] | {mc} | {ci} | {100*r["ba_change_JHU"]:+.2f} | {100*r["ba_change_UTH"]:+.2f} |')
 if exp=='E16':
  cc=pd.read_csv(out/'region_count_comparison.csv');actual=cc[cc['mode']=='functional'].iloc[0];random=cc[cc['mode']!='functional']
  lines += ['', '## Does functional membership matter?','',
            f'The functional mask reached {actual.mean_ba:.1%} mean BA. The median random-mask result was {random.mean_ba.median():.1%}.',
            f'{int((random.mean_ba>=actual.mean_ba-1e-12).sum())} of 25 random masks matched or exceeded the functional-mask BA.',
            'Each random mask contains 26 bilateral pairs, for 52 regions. We fixed masks without using outcomes.',
            'This is a region-count diagnostic. It is not a formal permutation significance test.']
 lines += ['', '## Limits and evidence','',
           'These patients informed earlier experiments. The findings remain exploratory.',
           'Mixed-site patient folds evaluate the two known sites. They do not evaluate transfer to a new hospital.',
           'Frozen outer-fold encoders make inner classifier selection conditional. Encoders are not retrained inside inner classifier splits.',
           'No best seed or best random region set replaces the declared averages.',
           'The conditional inference report states whether the predeclared stability gate allowed permutation validation.','',
           f'Local artifacts: `HGCN/results/subnetwork_followup/{exp}/`.',
           'Saved jobs contain predictions, fitting roles, classifier choices, and integrity records. Patient-level outputs remain ignored by Git.',
           '[Per-seed results](../results/subnetwork_followup/'+exp+'/per_seed_metrics.csv) and [paired changes](../results/subnetwork_followup/'+exp+'/paired_changes.csv) support this report.','']
 text='\n'.join(lines);(out/'report.md').write_text(text);(HERE/'wiki'/f'{NAMES[exp]}_results.md').write_text(text)
 fig,ax=plt.subplots(figsize=(9,4 if exp=='E16' else max(3.5,.4*len(mt))))
 if exp=='E16':
  cc=pd.read_csv(out/'region_count_comparison.csv');random=cc[cc['mode']!='functional'];actual=cc[cc['mode']=='functional'].iloc[0]
  ax.hist(random.mean_ba*100,bins=10,color='#8794a6');ax.axvline(actual.mean_ba*100,color='#2863a8',lw=2,label='Functional 52-region mask');ax.set(xlabel='Mean new-seed balanced accuracy (%)',ylabel='Random masks');ax.legend()
 else:
  for j,r in enumerate(mt.itertuples()):ax.plot(100*r.balanced_accuracy,j,'o',color='#2863a8')
  ax.set_yticks(range(len(mt)),[f'{r.origin}: {r.mode}, {r.method}' for r in mt.itertuples()]);ax.invert_yaxis();ax.set_xlim(0,100);ax.axvline(50,color='gray',ls='--');ax.set_xlabel('Balanced accuracy (%) — primary new-seed averages')
 ax.set_title(exp+': '+title);fig.tight_layout();fig.savefig(out/'results.png',dpi=150,bbox_inches='tight');fig.savefig(HERE/'wiki'/f'{NAMES[exp]}_results.png',dpi=150,bbox_inches='tight');plt.close(fig)


def run_stage(exp):
 out=BASE/exp;out.mkdir(parents=True,exist_ok=True);jobs=[(s,f) for s in specs(exp) for f in CFG['folds']]
 for j,(s,f) in enumerate(jobs,1):
  done=run_readout(exp,s,f)
  if done and (j%5==0 or exp!='E16'):print(f'{exp}: {j}/{len(jobs)} fits saved',flush=True)
  atomic(out/'status.json',dict(state='running',saved_jobs=j,total_jobs=len(jobs),updated_at=time.time()))
 sm=summarize(exp);changes=stage_analysis(exp,sm);report(exp,sm,changes)
 atomic(out/'status.json',dict(state='complete',saved_jobs=len(jobs),total_jobs=len(jobs),updated_at=time.time()));print(f'{exp}: REPORT SAVED',flush=True)


def gate():
 d=pd.read_csv(BASE/'E15/paired_changes.csv');r=d[d.analysis.eq('new_seed_mean')].iloc[0]
 return bool(r.ba_change>0 and r.ba_ci_lo>0 and r.ba_change_JHU>=0 and r.ba_change_UTH>=0),clean(r.to_dict())


def permutation_one(i):
 # Restricted score-label shuffles preserve site-by-outer-fold score distributions.
 rng=np.random.default_rng(20000+i);y=A['y6'].copy()
 for site,f in itertools.product(np.unique(A['sites']),CFG['folds']):
  ix=np.flatnonzero((A['sites']==site)&(A['folds']==f));y[ix]=A['y6'][rng.permutation(ix)]
 yc=(y<26).astype(int);scores={}
 for method in ['ridge','logistic']:
  for mode in ['all','functional']:
   values=[]
   for seed in CFG['new_seeds']:
    p=np.zeros(52)
    for fold in CFG['folds']:
     tr=np.flatnonzero(A['folds']!=fold);te=np.flatnonzero(A['folds']==fold);pr,_,_,_=fit(features(seed,fold,mode),method,mode,tr,te,y)
     p[te]=pr if method=='logistic' else (pr<25.5).astype(int)
    values.append(balanced_accuracy_score(yc,p))
   scores[method+'_'+mode]=float(np.mean(values))
 return dict(index=i,seed=20000+i,label_sha256=__import__('hashlib').sha256(y.tobytes()).hexdigest(),scores=scores)


def inference():
 passed,evidence=gate();p=BASE/'inference';p.mkdir(exist_ok=True)
 record=dict(gate_passed=passed,stability_gate=evidence,scope='Conditional exploratory validation. Reused cohort. Does not correct all adaptive history or establish added value beyond MoCA.')
 if passed:
  scores=[]
  for i in range(CFG['permutations_if_stable']):
   file=p/f'round{i:04d}.json'
   if file.exists():v=signed_read(file)
   else:v=permutation_one(i);signed_save(file,v)
   assert v['index']==i;scores.append(v['scores'])
   if (i+1)%25==0:print(f'PERMUTATIONS {i+1}/1000 saved',flush=True)
  null=pd.DataFrame(scores);null.to_csv(p/'null.csv',index=False);tests=[]
  for method in ['ridge','logistic']:
   for mode in ['all','functional']:
    exp='E15' if method=='ridge' else 'E17';value=float(np.mean([balanced_accuracy_score(A['yc'],g.predicted_class) for g in arrays(exp,mode,method,CFG['new_seeds'])]));v=null[method+'_'+mode].to_numpy();tests.append(dict(method=method,mode=mode,ba=value,p=(1+np.sum(v+1e-12>=value))/1001))
  hp=old.baseline.classifiers.holm([r['p'] for r in tests])
  for r,h in zip(tests,hp):r['holm_4']=h
  pd.DataFrame(tests).to_csv(p/'summary.csv',index=False);record.update(state='complete',rounds=1000,tests=tests)
 else:record.update(state='skipped_by_predeclared_gate',rounds=0,reason='New-seed BA gain did not clear the paired interval and known-site consistency gate.')
 atomic(p/'status.json',record)
 text='# E15-E18: conditional inference\n\n[Wiki home](index.md)\n\n'+('The predeclared stability gate passed. We completed 1,000 site-by-fold label shuffles.\nEvery shuffle repeated classifier selection. Holm correction covers four declared graph-only procedures.\n' if passed else 'The predeclared stability gate did not pass. We ran no additional permutation tests.\nAll four requested fixed experiments still completed. We did not expand the search.\n')+'\nThese findings remain exploratory on previously studied patients. The inference does not test added brain value beyond one-month MoCA.\n'
 (HERE/'wiki/A2_E15_18_inference.md').write_text(text)


def verify_sources():
 m=json.loads((BASE/'manifest.json').read_text())
 for name,h in m['source_sha256'].items():assert sha(ROOT/name)==h,name
 assert sha(BASE/'population.npz')==m['population_sha256'];assert sha(BASE/'region_masks.json')==m['region_masks_sha256']


def audit(enc,common,people,adj,man,splits):
 checked=0
 for seed,fold in itertools.product(CFG['seeds'],CFG['folds']):
  folder=BASE/'E15/encoders'/f'seed{seed}'/f'fold{fold}';assert complete(folder)
  cfg=yaml.safe_load((folder/'encoder_config.yaml').read_text());study.hgcn.initialize(cfg,seed);model=study.hgcn.HGCNModel(cfg,90);model.load_state_dict(torch.load(folder/'model/checkpoint.pt',map_location='cpu',weights_only=True));Z=study.encode_people(model,[study.normalized_input(adj[r]) for r in people.row]);f,err=study.geometry(Z)
  with np.load(folder/'features.npz') as saved:
   np.testing.assert_allclose(Z,saved['Z'],atol=1e-7,rtol=1e-8);np.testing.assert_allclose(f['tangent'],saved['tangent'],atol=1e-7,rtol=1e-8)
  fg=study.hgcn.shared.fold_graphs(man,splits,fold);test=set(A['keys'][A['folds']==fold]);seen=set(man.loc[man.row.isin(fg.train+fg.val),'subject_key']);assert not test&seen;checked+=1
 tangent.cache_clear()
 for exp in NAMES:
  count=0
  for s,fold in itertools.product(specs(exp),CFG['folds']):
   folder=BASE/exp/'jobs'/ident(s)/f'fold{fold}';assert complete(folder);g=pd.read_csv(folder/'predictions.csv');roles=json.loads((folder/'roles.json').read_text());tr=np.flatnonzero(A['folds']!=fold);te=np.flatnonzero(A['folds']==fold);assert roles['train']==tr.tolist() and roles['test']==te.tolist()
   np.testing.assert_array_equal(g.subject_key,A['keys'][te]);p,sc,choice,_=fit(features(s['seed'],fold,s['mode']),s['method'],s['mode'],tr,te)
   np.testing.assert_allclose(g.prediction,p,atol=1e-10,rtol=0);np.testing.assert_allclose(g.score,sc,atol=1e-10,rtol=0)
   stored=json.loads((folder/'selection.json').read_text());assert clean(choice)==stored
   if s['method']=='logistic':
    for c in stored['candidates']:
     for r in c['roles']:assert not set(r['train'])&set(te) and not set(r['validation'])&set(te)
   if s['seed']==0 and s['mode'] in ['all','functional'] and s['method']=='ridge':
    mode='all' if s['mode']=='all' else 'subnet_regions';origin='E13' if mode=='all' else 'E14';sp=next(x for x in old.specifications(origin) if x['task']=='moca6m' and x['band']=='Alpha' and x['source']=='hgcn' and x['mode']==mode and x['model']=='M4' and x['procedure']=='shared');ref=old.load_predictions(origin,sp);ref=ref[ref.fold==fold];np.testing.assert_allclose(g.prediction,ref.prediction,atol=1e-9,rtol=0)
   count+=1
  sm=pd.read_csv(BASE/exp/'per_seed_metrics.csv');re=summarize(exp)
  for c in sm.select_dtypes(include=np.number).columns:np.testing.assert_allclose(sm[c],re[c],atol=1e-10,rtol=0,equal_nan=True)
  before=pd.read_csv(BASE/exp/'paired_changes.csv') if exp!='E16' else None;again=stage_analysis(exp,re)
  if before is not None:
   for c in before.select_dtypes(include=np.number).columns:np.testing.assert_allclose(before[c],again[c],atol=1e-10,rtol=0,equal_nan=True)
  atomic(BASE/exp/'audit.json',dict(status='passed',outer_jobs_replayed=count,patient_roles_checked=True,selected_parameters_reproduced=True,historical_reference_matched=True,aggregate_metrics_reproduced=True));print('AUDIT PASSED',exp,count,flush=True)
 verify_sources();atomic(BASE/'audit.json',dict(status='passed',encoders_reencoded=checked,outer_jobs_replayed=645,original_seed_zero_reproduced=True,frozen_sources_unchanged=True))


def status():
 for exp in NAMES:
  p=BASE/exp/'status.json';print(exp+': '+(p.read_text().strip() if p.exists() else 'not started'))
 print('Log:',BASE/'workflow.log')


def run(command):
 with threadpool_limits(limits=1):
  enc,common,people,files=prepare()
  if command=='check':
   print('CHECKED: 52 patients, three new seeds, 15 new encoders, 25 bilateral control masks.',flush=True);print({e:len(specs(e))*5 for e in NAMES});return
  study.hgcn.initialize(enc,0);adj,man,splits,graphs=study.hgcn.load_graphs(enc,common,'Alpha')
  if command=='audit':audit(enc,common,people,adj,man,splits);return
  if command=='all' or command=='E15':
   for i,(seed,fold) in enumerate(itertools.product(CFG['seeds'],CFG['folds']),1):
    encode_job(seed,fold,enc,common,people,adj,graphs,man,splits);atomic(BASE/'E15/status.json',dict(state='training',saved_encoders=i,total_encoders=20,new_encoders=15,updated_at=time.time()))
  for exp in (list(NAMES) if command=='all' else [command]):run_stage(exp)
  if command=='all':inference();audit(enc,common,people,adj,man,splits);print('ALL E15-E18 EXPERIMENTS AND AUDITS COMPLETE',flush=True)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['check','all','start','status','audit']+list(NAMES));a=p.parse_args()
 if a.command=='status':status();return
 BASE.mkdir(parents=True,exist_ok=True)
 if a.command=='start':
  cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'all']
  if sys.platform=='darwin':cmd=['caffeinate','-i']+cmd
  with (BASE/'launcher.log').open('a') as f:proc=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  atomic(BASE/'launcher.json',dict(pid=proc.pid,started_at=time.time()));print('Started independent E15-E18 workflow, PID',proc.pid);return
 with (BASE/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  class Tee:
   def __init__(self,s,f):self.s,self.f=s,f
   def write(self,v):self.s.write(v);self.f.write(v);self.f.flush()
   def flush(self):self.s.flush();self.f.flush()
  with (BASE/'workflow.log').open('a',buffering=1) as f,contextlib.redirect_stdout(Tee(sys.stdout,f)),contextlib.redirect_stderr(Tee(sys.stderr,f)):run(a.command)


if __name__=='__main__':main()
