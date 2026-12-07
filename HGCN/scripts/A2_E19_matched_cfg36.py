"""Run a shared cfg36 protocol with native HGCN and FHNN encoders."""
from __future__ import annotations
import argparse,concurrent.futures,contextlib,copy,fcntl,hashlib,importlib.metadata,json,os,shutil,subprocess,sys,time,warnings
from pathlib import Path
from types import SimpleNamespace
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','LOKY_MAX_CPU_COUNT']:os.environ.setdefault(k,'1')
import numpy as np,pandas as pd,torch,yaml,joblib
from sklearn.model_selection import GridSearchCV,KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score
from threadpoolctl import threadpool_limits
import A1_01_link_prediction as hg
import A2_E7_10_encoder_studies as store
import A2_E12_14_prediction_studies as util
import aim1_train_fold as ref
import aim2_classify as classifiers
from src import subnetworks
from models.base_models import LPModel
from manifolds import Lorentz
from manifolds.base import ManifoldParameter
from optim.radam import RiemannianAdam
ROOT,HERE=hg.ROOT,hg.HGCN_ROOT
CONFIG=HERE/'config/A2_E19_matched_cfg36.yaml'
BASE=HERE/'results/matched_cfg36'
CTX=None
MODELS=['M3','M1','M4','M2']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,o):util.atomic(p,o)
def complete(p):return store.complete(p)
def commit(partial,final):store.commit(partial,final)
def fresh(p):
 q=p.with_name(p.name+'.partial')
 if q.exists():shutil.rmtree(q)
 q.mkdir(parents=True);return q

def setup(write=False):
 global CTX
 cfg=yaml.safe_load(CONFIG.read_text());common=hg.shared.load_config();t=common['fhnn_tuned']
 assert t['winner']=='cfg36'
 for k in ['lr','dropout','weight_decay','margin','r','t','grad_clip','loss','neg_ratio','learn_rt','hidden_dim','act','epochs','patience','min_epochs']:assert cfg['encoder'][k]==t[k],k
 assert ref.to_none(t['lr_reduce_freq']) is None and cfg['encoder']['batch_size']==64
 assert cfg['runtime']['dtype']=='float64' and cfg['seeds']==[0] and cfg['folds']==[1,2,3,4,5]
 assert cfg['permutations']==1000 and cfg['bootstrap_samples']==2000 and cfg['permutation_seed']==10000
 torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
 adj,man,spl=hg.shared.load_dataset(common,'Alpha');graphs=[hg.shared.build_graph(adj,r,common['edges']) for r in range(len(adj))]
 for g in graphs:g['features']=g['features'].to(torch.float64);g['adj_train_norm']=g['adj_train_norm'].to(torch.float64)
 labs=pd.read_csv(ROOT/'VCI_FHNN/data/labels/labels.csv')
 first=man[man.cohort.eq('VCI')&man.session.eq(1)][['subject_key','row']]
 people=spl[spl.in_aim2.eq(1)][['subject_key','site','fold']].merge(first,on='subject_key',validate='one_to_one').merge(labs[['subject_key','moca_1m','moca_6m']],on='subject_key',validate='one_to_one').sort_values(['site','subject_key']).reset_index(drop=True)
 assert len(people)==71 and people.moca_1m.notna().all();idx=np.flatnonzero(people.moca_6m.notna());p=people.iloc[idx]
 y=p.moca_6m.to_numpy(float);folds=p.fold.to_numpy(int);sites=p.site.to_numpy(str);yc=(y<26).astype(int)
 assert len(y)==52 and yc.sum()==16 and list(pd.Series(folds).value_counts().sort_index())==[8,13,11,11,9]
 assert np.isin(y,np.arange(31)).all()
 nets=subnetworks.subnetwork_indices(ROOT/'VCI_FHNN/data/interim/roi_labels.txt');mask=np.unique(np.concatenate(list(nets.values())));assert len(mask)==52
 CTX=dict(cfg=cfg,common=common,adj=adj,man=man,spl=spl,graphs=graphs,people=people,idx=idx,y=y,yc=yc,folds=folds,sites=sites,nets=nets,mask=mask)
 paths=[CONFIG,Path(__file__),HERE/'scripts/A2_E19_matched_cfg36_report.py',ROOT/'VCI_FHNN/config/study_config.yaml',ROOT/'VCI_FHNN/scripts/aim1_train_fold.py',ROOT/'VCI_FHNN/scripts/aim1_eval.py',ROOT/'VCI_FHNN/scripts/aim1_threshold_metrics.py',ROOT/'VCI_FHNN/scripts/aim2_embed.py',ROOT/'VCI_FHNN/scripts/aim2_classify.py',ROOT/'VCI_FHNN/scripts/aim2_final_model.py',ROOT/'VCI_FHNN/src/fhnn_data.py',ROOT/'VCI_FHNN/src/subnetworks.py',ROOT/'VCI_FHNN/data/labels/labels.csv',ROOT/'VCI_FHNN/data/interim/adj_top5_alpha.npy',ROOT/'VCI_FHNN/data/interim/manifest.csv',ROOT/'VCI_FHNN/data/interim/splits.csv',ROOT/'VCI_FHNN/data/interim/roi_labels.txt']
 paths+=list(hg.UPSTREAM_ROOT.rglob('*.py'))
 paths += [Path(hg.__file__),Path(store.__file__),Path(util.__file__)]
 frozen=dict(config=cfg,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(paths))},versions={k:importlib.metadata.version(k) for k in ['torch','numpy','scipy','pandas','scikit-learn','geoopt']},selection='FHNN-selected cfg36 transferred unchanged to both encoders. No new tuning.',archive_reproduction='FHNN checkpoints and original cached embeddings are absent locally. Fresh training in one current environment.',limitations='Reused cohort. Globally selected setting and post hoc feature/model selection. This is a conditional protocol comparison, not independent clinical validation.')
 if write:
  BASE.mkdir(parents=True,exist_ok=True);m=BASE/'manifest.json'
  if m.exists():assert json.loads(m.read_text())==frozen,'Frozen study changed'
  else:atomic(m,frozen)
  population=BASE/'population.npz'
  if not population.exists():np.savez_compressed(population,subject_key=p.subject_key.to_numpy(str),y=y,yc=yc,fold=folds,site=sites,mask=mask)
 return CTX,frozen


class MatchedModel(LPModel):
 def decode(self,h,idx):
  # Match FHNN's squared Lorentz chord quantity, rather than HGCN's geodesic-squared helper.
  u,v=h[idx[:,0]],h[idx[:,1]]
  d2=-2-2*(-u[:,0]*v[:,0]+(u[:,1:]*v[:,1:]).sum(-1))
  return self.dc(d2).reshape(-1)


def model(family):
 t=CTX['cfg']['encoder'];a=SimpleNamespace(fhnn=CTX['common']['fhnn'],act=t['act'],dropout=t['dropout'],weight_decay=t['weight_decay'],lr=t['lr'],margin=t['margin'],r=t['r'],t=t['t'],use_att=0,seed=0,hidden_dim=t['hidden_dim'])
 args=ref.fhnn_namespace(a,90);args.model='HyboNet' if family=='FHNN' else 'HGCN';args.manifold='Lorentz' if family=='FHNN' else 'Hyperboloid'
 ref.patch_hidden_dim();m=MatchedModel(args);m.dc=ref.LearnedFermiDirac.build(t['r'],t['t']);return m


def groups(m):
 no_decay=('bias','scale','dc.')
 free=lambda n,p:any(k in n for k in no_decay) or isinstance(p,ManifoldParameter)
 return [{'params':[p for n,p in m.named_parameters() if p.requires_grad and not free(n,p)],'weight_decay':CTX['cfg']['encoder']['weight_decay']},{'params':[p for n,p in m.named_parameters() if p.requires_grad and free(n,p)],'weight_decay':0.0}]


def check_graphs():
 for g in CTX['graphs']:
  a=g['adj_train_norm'].to_dense().numpy();vis=a>0;np.fill_diagonal(vis,False)
  assert vis.sum()==340 and np.allclose(a.sum(1),1)
  for key in ['val_pos','test_pos']:
   pairs=g[key].numpy();assert not vis[pairs[:,0],pairs[:,1]].any()
  assert np.array_equal(g['features'].numpy(),np.eye(90)) and g['features'].dtype==torch.float64
 for fold in [1,2,3,4,5]:
  fg=hg.shared.fold_graphs(CTX['man'],CTX['spl'],fold);test=set(CTX['people'].loc[CTX['people'].fold.eq(fold),'subject_key']);seen=set(CTX['man'].loc[CTX['man'].row.isin(fg.train+fg.val),'subject_key']);assert not test&seen


def train(family,fold):
 out=BASE/'encoders'/family/f'fold{fold}'
 if complete(out):print('SKIP',family,fold,flush=True);return
 part=fresh(out);t=CTX['cfg']['encoder'];torch.manual_seed(0);np.random.seed(0);m=model(family);opt=RiemannianAdam(groups(m),lr=t['lr'],stabilize=10)
 sched=torch.optim.lr_scheduler.StepLR(opt,step_size=t['epochs'],gamma=.5);loss_fn=ref.make_loss(t['loss'],t['margin']);fg=hg.shared.fold_graphs(CTX['man'],CTX['spl'],fold);gs=CTX['graphs'];best=-np.inf;stale=0;history=[];start=time.perf_counter()
 print('TRAIN',family,'fold',fold,'parameters',sum(p.numel() for p in m.parameters()),flush=True)
 for epoch in range(1,t['epochs']+1):
  m.train();rng=np.random.default_rng([0,epoch]);order=rng.permutation(len(fg.train));losses=[]
  for offset in range(0,len(order),t['batch_size']):
   opt.zero_grad();pos=[];neg=[]
   for j in order[offset:offset+t['batch_size']]:
    g=gs[fg.train[j]];h=m.encode(g['features'],g['adj_train_norm']);n=len(g['train_pos'])*t['neg_ratio'];ix=g['neg_pool'][torch.as_tensor(rng.integers(0,len(g['neg_pool']),n))];pos.append(m.decode(h,g['train_pos']));neg.append(m.decode(h,ix))
   loss=loss_fn(torch.cat(pos),torch.cat(neg));assert torch.isfinite(loss),'Nonfinite training loss';loss.backward()
   for p in m.parameters():torch.nn.utils.clip_grad_norm_(p,t['grad_clip'],error_if_nonfinite=True)
   opt.step();losses.append(float(loss.detach()))
  sched.step();val,_=ref.evaluate(m,loss_fn,[gs[j] for j in fg.val],'val_pos','val_neg');assert all(np.isfinite(val[k]) for k in ['loss','roc_auc','ap'])
  score=(val['roc_auc']+val['ap'])/2;history.append(dict(epoch=epoch,train_loss=np.mean(losses),**{'val_'+k:v for k,v in val.items()},selection_score=score))
  if score>best:best=score;best_epoch=epoch;stale=0;best_state={k:v.detach().clone() for k,v in m.state_dict().items()}
  else:
   stale+=1
   if stale>=t['patience'] and epoch>t['min_epochs']:break
  if epoch==1 or epoch%25==0:print(f'{family} fold{fold} epoch{epoch}: validation AUC {val["roc_auc"]:.4f}, AP {val["ap"]:.4f}',flush=True)
 m.load_state_dict(best_state);error=ref.lorentz_error(m,[gs[j] for j in fg.val]);assert error<=1e-3,f'Hyperboloid error: {error}'
 torch.save(best_state,part/'checkpoint.pt');pd.DataFrame(history).to_csv(part/'history.csv',index=False)
 atomic(part/'audit.json',dict(family=family,fold=fold,best_epoch=best_epoch,epochs_run=epoch,selected_validation_score=best,n_parameters=sum(p.numel() for p in m.parameters()),constraint_error=error,training_rows=fg.train,validation_rows=fg.val,test_rows=fg.test,seconds=time.perf_counter()-start,test_evaluated_for_selection=False))
 commit(part,out);print('SAVED',family,fold,'epoch',best_epoch,flush=True)


def load_model(family,fold):
 p=BASE/'encoders'/family/f'fold{fold}';assert complete(p);m=model(family);m.load_state_dict(torch.load(p/'checkpoint.pt',map_location='cpu',weights_only=True));return m.eval()


def extract(family):
 out=BASE/'features'/family
 if complete(out):return
 part=fresh(out);allz=[];allt=[];allr=[];alld=[];pair_records=[];graph_records=[];man=CTX['man'];geo=Lorentz()
 from aim2_embed import full_graph_input
 for fold in [1,2,3,4,5]:
  m=load_model(family,fold);zs=[]
  with torch.no_grad():
   for row in CTX['people'].row:
    x,a=full_graph_input(CTX['adj'][row]);zs.append(m.encode(x.to(torch.float64),a.to(torch.float64)))
   Z=torch.stack(zs);error=float((-Z[...,0]**2+(Z[...,1:]**2).sum(-1)+1).abs().max());assert error<=1e-3
   rad=geo.dist0(Z);tan=geo.logmap0(Z)[...,1:].reshape(71,180);D=torch.stack([geo.dist(Z[s].unsqueeze(0),Z).sum(-1) for s in range(71)])
   allz.append(Z.numpy());allr.append(rad.numpy());allt.append(tan.numpy());dd=D.numpy();dd=(dd+dd.T)/2;np.fill_diagonal(dd,0);alld.append(dd)
   fg=hg.shared.fold_graphs(man,CTX['spl'],fold)
   for row in fg.test:
    g=CTX['graphs'][row];h=m.encode(g['features'],g['adj_train_norm']);ps=m.decode(h,g['test_pos']).numpy();ns=m.decode(h,g['test_neg']).numpy();truth=np.r_[np.ones(20),np.zeros(20)];sc=np.r_[ps,ns];tp=int(sum(ps>=.5));fp=int(sum(ns>=.5));tn=20-fp;fn=20-tp
    graph_records.append(dict(encoder=family,fold=fold,row=row,cohort=man.loc[man.row.eq(row),'cohort'].iloc[0],site=man.loc[man.row.eq(row),'site'].iloc[0],roc_auc=roc_auc_score(truth,sc),ap=average_precision_score(truth,sc),sensitivity=tp/20,specificity=tn/20,precision=tp/(tp+fp) if tp+fp else np.nan,f1=2*tp/(2*tp+fp+fn),accuracy=(tp+tn)/40))
    for lab,pairs,values in [(1,g['test_pos'].numpy(),ps),(0,g['test_neg'].numpy(),ns)]:
     for (i,j),score in zip(pairs,values):pair_records.append(dict(fold=fold,row=row,i=int(i),j=int(j),label=lab,score=float(score)))
 np.savez_compressed(part/'embeddings.npz',subject_key=CTX['people'].subject_key.to_numpy(str),row=CTX['people'].row.to_numpy(int),fold=CTX['people'].fold.to_numpy(int),Z=np.stack(allz),radii=np.stack(allr),tangent=np.stack(allt),D=np.stack(alld))
 pd.DataFrame(graph_records).sort_values('row').to_csv(part/'aim1_per_graph.csv',index=False);pd.DataFrame(pair_records).to_csv(part/'aim1_per_pair.csv',index=False);commit(part,out)


def features(family):
 p=BASE/'features'/family;assert complete(p)
 with np.load(p/'embeddings.npz') as z:
  idx=CTX['idx'];return {k:subnetworks.make_features(z['radii'][k-1][idx],z['tangent'][k-1][idx],z['Z'][k-1][idx].astype(np.float64),CTX['nets'],'subnet_regions') for k in [1,2,3,4,5]}


def fit_m4(X,y,tr,te):
 mu,sd=y[tr].mean(),y[tr].std() or 1.0
 est=GridSearchCV(Pipeline([('s',StandardScaler()),('m',Ridge())]),{'m__alpha':classifiers.ALPHAS},cv=KFold(3,shuffle=True,random_state=0),scoring='neg_mean_absolute_error').fit(X[tr],(y[tr]-mu)/sd)
 return est.predict(X[te])*sd+mu,est,dict(best_alpha=float(est.best_params_['m__alpha']),target_mean=mu,target_sd=sd,inner_scores=est.cv_results_['mean_test_score'].tolist(),train=tr.tolist(),test=te.tolist())


def observed(family):
 F=features(family);y=CTX['y'];folds=CTX['folds']
 for name in MODELS:
  for k in [1,2,3,4,5]:
   out=BASE/'observed'/family/name/f'fold{k}'
   if complete(out):continue
   part=fresh(out);tr=np.flatnonzero(folds!=k);te=np.flatnonzero(folds==k)
   p,sc=classifiers.fit_predict(name,'moca6m',F[k],tr,te,y)
   if name=='M4':
    pp,est,selection=fit_m4(F[k]['tangent'],y,tr,te);np.testing.assert_array_equal(p,pp);joblib.dump(est,part/'classifier.joblib');atomic(part/'selection.json',selection)
   else:atomic(part/'roles.json',dict(train=tr.tolist(),test=te.tolist()))
   pd.DataFrame(dict(subject_key=CTX['people'].iloc[CTX['idx'][te]].subject_key.to_numpy(),site=CTX['sites'][te],fold=k,true_score=y[te],true_class=CTX['yc'][te],prediction=p,predicted_class=(p<25.5).astype(int),score=sc)).to_csv(part/'predictions.csv',index=False);commit(part,out)
 print('OBSERVED SAVED',family,flush=True)


def predictions(family,name='M4'):
 keys=CTX['people'].iloc[CTX['idx']].subject_key.to_numpy();p=pd.concat([pd.read_csv(BASE/'observed'/family/name/f'fold{k}/predictions.csv') for k in [1,2,3,4,5]]).set_index('subject_key').loc[keys].reset_index();assert len(p)==52;return p

WORKER=None
def init_worker():
 global WORKER
 c,_=setup();WORKER={f:features(f) for f in ['HGCN','FHNN']};threadpool_limits(limits=1)
def perm_job(task):
 family,i=task;v=classifiers.perm_once(10000+i,MODELS,'moca6m',WORKER[family],CTX['folds'],CTX['y'],CTX['sites'],CTX['yc']);return family,i,v


def permutations():
 todo=[]
 for family in ['HGCN','FHNN']:
  for i in range(1000):
   p=BASE/'permutations'/family/f'round{i:04d}.json'
   if p.exists():v=util.signed_read(p);assert v['index']==i and v['seed']==10000+i
   else:todo.append((family,i))
 # Alternate encoders so both families progress under identical permutation seeds.
 todo.sort(key=lambda t:(t[1],t[0]));saved=2000-len(todo);print('PERMUTATION JOBS',saved,'/ 2000 already saved',flush=True)
 with concurrent.futures.ProcessPoolExecutor(max_workers=2,initializer=init_worker) as ex:
  futures={ex.submit(perm_job,t):t for t in todo}
  for future in concurrent.futures.as_completed(futures):
   family,i,v=future.result();util.signed_save(BASE/'permutations'/family/f'round{i:04d}.json',dict(index=i,seed=10000+i,metrics=v));saved+=1
   if saved%20==0:print('PERMUTATIONS',saved,'/2000 saved',flush=True);atomic(BASE/'status.json',dict(state='permutations',saved=saved,total=2000))


def metrics():
 import importlib.util
 spec=importlib.util.spec_from_file_location('fh_final_metrics',ROOT/'VCI_FHNN/scripts/aim2_final_model.py');stats=importlib.util.module_from_spec(spec);spec.loader.exec_module(stats)
 rows=[];tests=[];site=[]
 for family in ['HGCN','FHNN']:
  null=pd.DataFrame([util.signed_read(BASE/'permutations'/family/f'round{i:04d}.json')['metrics'] for i in range(1000)]);null.to_csv(BASE/f'{family.lower()}_null.csv',index=False);familytests=[]
  for name in MODELS:
   g=predictions(family,name);y=g.true_class.to_numpy(int);pred=g.predicted_class.to_numpy(int);r=stats.all_metrics(y,pred,g.score.to_numpy(),g.prediction.to_numpy(),g.true_score.to_numpy());familytests.append(dict(encoder=family,model=name,ba=r['balanced_accuracy'],mae=r['mae'],permutation_p=(1+sum(null[name]>=r['balanced_accuracy']))/1001,permutation_p_mae=(1+sum(null[name+'_mae']<=r['mae']))/1001))
   if name=='M4':
    table=stats.with_ci(y,pred,g.score.to_numpy(),g.prediction.to_numpy(),g.true_score.to_numpy());table.insert(0,'encoder',family);table['chance']=table.metric.map(stats.chance(y,pred));rows.append(table)
    for s in ['JHU','UTH']:
     sg=g[g.site.eq(s)];yy=sg.true_class.to_numpy(int);pp=sg.predicted_class.to_numpy(int);site.append(dict(encoder=family,site=s,n=len(sg),n_impaired=int(yy.sum()),tn=int(sum((yy==0)&(pp==0))),fp=int(sum((yy==0)&(pp==1))),fn=int(sum((yy==1)&(pp==0))),tp=int(sum((yy==1)&(pp==1))),**stats.class_stats(yy,pp),auc=roc_auc_score(yy,sg.score)))
  for r,h in zip(familytests,classifiers.holm([r['permutation_p'] for r in familytests])):r['holm_4']=h
  tests+=familytests
 pd.concat(rows).to_csv(BASE/'clinical_metrics.csv',index=False);pd.DataFrame(tests).to_csv(BASE/'permutation_summary.csv',index=False);pd.DataFrame(site).to_csv(BASE/'clinical_by_site.csv',index=False)
 # Match the plotted Aim 1 graph bootstrap. Reuse each resample across encoders.
 graph=[];a1=[]
 for family in ['HGCN','FHNN']:
  g=pd.read_csv(BASE/'features'/family/'aim1_per_graph.csv').sort_values('row');assert len(g)==257 and g.row.nunique()==257;graph.append(g)
 np.testing.assert_array_equal(graph[0].row,graph[1].row)
 for subset in ['all','VCI','MCI']:
  selection=np.ones(257,bool) if subset=='all' else graph[0].cohort.eq(subset).to_numpy();idx=np.random.default_rng(0).integers(0,sum(selection),(2000,sum(selection)))
  for family,g in zip(['HGCN','FHNN'],graph):
   sg=g[selection]
   for metric in ['roc_auc','ap','sensitivity','specificity','precision','f1','accuracy']:
    vals=sg[metric].to_numpy();boot=np.nanmean(vals[idx],1);lo,hi=np.percentile(boot,[2.5,97.5]);a1.append(dict(encoder=family,subset=subset,metric=metric,estimate=np.nanmean(vals),ci_lo=lo,ci_hi=hi,n_graphs=len(sg)))
 pd.DataFrame(a1).to_csv(BASE/'aim1_metrics.csv',index=False)
 # Paired differences on the exact same 52 patients, conditional on the saved models.
 a,b=predictions('HGCN'),predictions('FHNN');y=a.true_class.to_numpy();groups=[np.flatnonzero(y==c) for c in [0,1]];rng=np.random.default_rng(0);ix=np.stack([np.r_[rng.choice(groups[0],len(groups[0])),rng.choice(groups[1],len(groups[1]))] for _ in range(2000)])
 aa=a.predicted_class.to_numpy();bb=b.predicted_class.to_numpy();diff=((aa[ix[:,:36]]==0).mean(1)-(bb[ix[:,:36]]==0).mean(1)+(aa[ix[:,36:]]==1).mean(1)-(bb[ix[:,36:]]==1).mean(1))/2;err=np.abs(a.prediction.to_numpy()-CTX['y'])-np.abs(b.prediction.to_numpy()-CTX['y'])
 atomic(BASE/'paired_comparison.json',dict(direction='HGCN minus fresh FHNN',ba_change=balanced_accuracy_score(y,aa)-balanced_accuracy_score(y,bb),ba_ci=np.percentile(diff,[2.5,97.5]).tolist(),mae_change=float(err.mean()),mae_ci=np.percentile(err[ix].mean(1),[2.5,97.5]).tolist(),scope='Conditional patient intervals. Not a formal superiority test or correction for adaptive selection.'))


def audit():
 checks=0
 for family in ['HGCN','FHNN']:
  F=features(family)
  for name in MODELS:
   for k in [1,2,3,4,5]:
    folder=BASE/'observed'/family/name/f'fold{k}';assert complete(folder);g=pd.read_csv(folder/'predictions.csv');tr=np.flatnonzero(CTX['folds']!=k);te=np.flatnonzero(CTX['folds']==k);p,sc=classifiers.fit_predict(name,'moca6m',F[k],tr,te,CTX['y']);np.testing.assert_allclose(p,g.prediction,atol=1e-8,rtol=1e-7);np.testing.assert_allclose(sc,g.score,atol=1e-8,rtol=1e-7);checks+=1
  for k in [1,2,3,4,5]:
   folder=BASE/'encoders'/family/f'fold{k}';assert complete(folder);h=pd.read_csv(folder/'history.csv');a=json.loads((folder/'audit.json').read_text());assert int(h.loc[h.selection_score.idxmax(),'epoch'])==a['best_epoch']
  # Independently replay one full permutation for each encoder.
  row=classifiers.perm_once(10500,MODELS,'moca6m',F,CTX['folds'],CTX['y'],CTX['sites'],CTX['yc']);saved=util.signed_read(BASE/'permutations'/family/'round0500.json')['metrics']
  for name,value in row.items():assert np.isclose(value,saved[name],atol=1e-10)
 check_graphs();_,manifest=setup();saved=json.loads((BASE/'manifest.json').read_text());assert manifest==saved
 for key,h in saved['source_sha256'].items():assert sha(ROOT/key)==h
 atomic(BASE/'audit.json',dict(status='passed',observed_outer_fits_replayed=checks,checkpoints_verified=10,permutation_rounds=2000,four_model_families_matched=True,patient_graph_and_source_checks_passed=True))


def run(command):
 with threadpool_limits(limits=1):
  setup(write=True);check_graphs()
  if command=='check':
   for family in ['HGCN','FHNN']:
    torch.manual_seed(0);m=model(family);g=CTX['graphs'][0];h=m.encode(g['features'],g['adj_train_norm']);loss=ref.make_loss('margin',.25)(m.decode(h,g['train_pos']),m.decode(h,g['neg_pool'][:850]));assert torch.isfinite(loss);loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters());print(family,'parameters',sum(p.numel() for p in m.parameters()),'finite forward/backward checked')
   return
  if command=='all':
   for k in [1,2,3,4,5]:
    for family in ['HGCN','FHNN']:train(family,k)
   for family in ['HGCN','FHNN']:extract(family);observed(family)
   permutations();metrics();audit();subprocess.run([sys.executable,str(HERE/'scripts/A2_E19_matched_cfg36_report.py')],cwd=ROOT,check=True);atomic(BASE/'status.json',dict(state='complete'));print('MATCHED CFG36 EXPERIMENT COMPLETE',flush=True)
  elif command=='audit':audit()


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['check','start','all','status','audit']);a=p.parse_args();BASE.mkdir(parents=True,exist_ok=True)
 if a.command=='status':
  print((BASE/'status.json').read_text() if (BASE/'status.json').exists() else 'Not started');print('Checkpoints:',len(list((BASE/'encoders').glob('*/*/complete.json'))),'/10');print('Log:',BASE/'workflow.log');return
 if a.command=='start':
  cmd=[sys.executable,'-u',str(Path(__file__)),'all']
  if sys.platform=='darwin':cmd=['caffeinate','-i']+cmd
  with (BASE/'launcher.log').open('a') as f:proc=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  atomic(BASE/'launcher.json',dict(pid=proc.pid));print('Started matched cfg36 workflow, PID',proc.pid);return
 with (BASE/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  class Tee:
   def __init__(self,s,f):self.s,self.f=s,f
   def write(self,v):self.s.write(v);self.f.write(v);self.f.flush()
   def flush(self):self.s.flush();self.f.flush()
  with (BASE/'workflow.log').open('a',buffering=1) as f,contextlib.redirect_stdout(Tee(sys.stdout,f)),contextlib.redirect_stderr(Tee(sys.stderr,f)):run(a.command)

if __name__=='__main__':main()
