"""Match a two-dimensional Euclidean GCN to the frozen E19 protocol.

The original FHNN, HGCN, and Euclidean result files remain read-only.
"""
from __future__ import annotations
import argparse, concurrent.futures, contextlib, fcntl, hashlib, importlib.util, json, os, shutil, subprocess, sys, time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','LOKY_MAX_CPU_COUNT']:
    os.environ.setdefault(name,'1')
import numpy as np
import pandas as pd
import torch
import yaml
import joblib
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits
import A2_E19_matched_cfg36 as e

ROOT,HERE=e.ROOT,e.HERE
CONFIG=HERE/'config/A2_E20_matched_gcn.yaml'
BASE=HERE/'results/matched_gcn_cfg36'
CTX=None
MODELS=e.MODELS


def stamp():return datetime.now().astimezone().isoformat(timespec='seconds')
def status(**values):e.atomic(BASE/'status.json',dict(updated=stamp(),**values))
def setup(write=False):
    global CTX
    ctx,parent=e.setup(write=False)
    saved=json.loads((e.BASE/'manifest.json').read_text())
    assert parent==saved,'The E19 source, configuration, data, or software changed.'
    cfg=yaml.safe_load(CONFIG.read_text())
    assert cfg['encoder']==ctx['cfg']['encoder']
    assert cfg['runtime']['dtype']=='float64' and cfg['embedding_dim']==2
    assert cfg['seeds']==[0] and cfg['folds']==[1,2,3,4,5]
    assert cfg['permutations']==1000 and cfg['bootstrap_samples']==2000 and cfg['permutation_seed']==10000
    assert cfg['feature_regions']==52 and cfg['clinical_features']==104 and not cfg['unit_ball']
    with np.load(e.BASE/'population.npz') as pop:
        p=ctx['people'].iloc[ctx['idx']]
        for key,values in [('subject_key',p.subject_key.to_numpy(str)),('y',ctx['y']),('yc',ctx['yc']),('fold',ctx['folds']),('site',ctx['sites']),('mask',ctx['mask'])]:
            np.testing.assert_array_equal(pop[key],values)
    CTX=dict(ctx,gcn_config=cfg)
    sources=dict(parent['source_sha256'])
    for p in [CONFIG,Path(__file__),ROOT/'euclidean_gcn/scripts/euclid_patch.py']:
        sources[str(p.relative_to(ROOT))]=e.sha(p)
    frozen=dict(config=cfg,parent_manifest_sha256=e.sha(e.BASE/'manifest.json'),source_sha256=sources,versions=parent['versions'],
                selection='Fixed FHNN cfg36 transferred to GCN. No test-guided tuning.',
                geometry='Euclidean two-coordinate embeddings, raw coordinates for M4, Euclidean norms for M1/M2, summed Euclidean regional distances for M3.',
                scope='GCN matches the current E19 float64 experiment. Original reported FHNN remains an archival float32 reference.')
    if write:
        BASE.mkdir(parents=True,exist_ok=True)
        p=BASE/'manifest.json'
        if p.exists():assert json.loads(p.read_text())==frozen,'Frozen E20 study changed.'
        else:e.atomic(p,frozen)
        if not (BASE/'population.npz').exists():shutil.copy2(e.BASE/'population.npz',BASE/'population.npz')
    return frozen


class MatchedGCN(e.LPModel):
    def decode(self,h,idx):
        # The flat-space counterpart of the shared geometric distance decoder.
        # No unit-ball rescaling occurs, and the embeddings are never mutated.
        delta=h[idx[:,0]]-h[idx[:,1]]
        return self.dc((delta*delta).sum(-1)).reshape(-1)


def model():
    t=CTX['cfg']['encoder']
    a=SimpleNamespace(fhnn=CTX['common']['fhnn'],act=t['act'],dropout=t['dropout'],weight_decay=t['weight_decay'],lr=t['lr'],margin=t['margin'],r=t['r'],t=t['t'],use_att=0,seed=0,hidden_dim=t['hidden_dim'])
    args=e.ref.fhnn_namespace(a,90);args.model='GCN';args.manifold='Euclidean';args.dim=2
    path=ROOT/'euclidean_gcn/scripts/euclid_patch.py'
    spec=importlib.util.spec_from_file_location('matched_gcn_euclid_patch',path)
    patch=importlib.util.module_from_spec(spec);spec.loader.exec_module(patch);patch.patch_euclid_hidden_dim()
    m=MatchedGCN(args);m.dc=e.ref.LearnedFermiDirac.build(t['r'],t['t'])
    assert [tuple(layer.linear.weight.shape) for layer in m.encoder.layers]==[(128,90),(2,128)]
    return m


def checkpoint(fold):return BASE/'encoders/GCN'/f'fold{fold}'
def load_model(fold):
    p=checkpoint(fold);assert e.complete(p)
    m=model();m.load_state_dict(torch.load(p/'checkpoint.pt',map_location='cpu',weights_only=True));return m.eval()


def train(fold):
    out=checkpoint(fold)
    if e.complete(out):print('SKIP GCN',fold,flush=True);return
    part=e.fresh(out);t=CTX['cfg']['encoder'];torch.manual_seed(0);np.random.seed(0);m=model()
    opt=e.RiemannianAdam(e.groups(m),lr=t['lr'],stabilize=10)
    schedule=torch.optim.lr_scheduler.StepLR(opt,step_size=t['epochs'],gamma=.5)
    loss_fn=e.ref.make_loss(t['loss'],t['margin']);fg=e.hg.shared.fold_graphs(CTX['man'],CTX['spl'],fold)
    graphs=CTX['graphs'];best=-np.inf;stale=0;history=[];start=time.perf_counter()
    print('TRAIN GCN fold',fold,'parameters',sum(p.numel() for p in m.parameters()),flush=True)
    for epoch in range(1,t['epochs']+1):
        m.train();rng=np.random.default_rng([0,epoch]);order=rng.permutation(len(fg.train));losses=[]
        for offset in range(0,len(order),t['batch_size']):
            opt.zero_grad();pos=[];neg=[]
            for j in order[offset:offset+t['batch_size']]:
                g=graphs[fg.train[j]];h=m.encode(g['features'],g['adj_train_norm'])
                n=len(g['train_pos'])*t['neg_ratio'];pairs=g['neg_pool'][torch.as_tensor(rng.integers(0,len(g['neg_pool']),n))]
                pos.append(m.decode(h,g['train_pos']));neg.append(m.decode(h,pairs))
            loss=loss_fn(torch.cat(pos),torch.cat(neg));assert torch.isfinite(loss),'Nonfinite GCN training loss'
            loss.backward()
            for p in m.parameters():torch.nn.utils.clip_grad_norm_(p,t['grad_clip'],error_if_nonfinite=True)
            opt.step();losses.append(float(loss.detach()))
        schedule.step();val,_=e.ref.evaluate(m,loss_fn,[graphs[j] for j in fg.val],'val_pos','val_neg')
        assert all(np.isfinite(val[k]) for k in ['loss','roc_auc','ap'])
        score=(val['roc_auc']+val['ap'])/2
        history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),**{'val_'+k:v for k,v in val.items()},selection_score=score))
        if score>best:
            best=score;best_epoch=epoch;stale=0;best_state={k:v.detach().clone() for k,v in m.state_dict().items()}
        else:
            stale+=1
            if stale>=t['patience'] and epoch>t['min_epochs']:break
        if epoch==1 or epoch%25==0:
            print(f'GCN fold{fold} epoch{epoch}: validation AUC {val["roc_auc"]:.4f}, AP {val["ap"]:.4f}',flush=True)
            status(state='training',fold=fold,epoch=epoch,max_epochs=t['epochs'],saved_folds=fold-1)
    m.load_state_dict(best_state)
    assert all(torch.isfinite(p).all() for p in m.parameters())
    with torch.no_grad():
        z=m.encode(graphs[fg.val[0]]['features'],graphs[fg.val[0]]['adj_train_norm'])
        assert z.shape==(90,2) and torch.isfinite(z).all()
    torch.save(best_state,part/'checkpoint.pt');pd.DataFrame(history).to_csv(part/'history.csv',index=False)
    e.atomic(part/'audit.json',dict(family='GCN',fold=fold,best_epoch=best_epoch,epochs_run=epoch,selected_validation_score=best,n_parameters=sum(p.numel() for p in m.parameters()),embedding_dim=2,clinical_feature_count=104,training_rows=fg.train,validation_rows=fg.val,test_rows=fg.test,seconds=time.perf_counter()-start,test_evaluated_for_selection=False))
    e.commit(part,out);print('SAVED GCN',fold,'epoch',best_epoch,flush=True)


def extract():
    out=BASE/'features/GCN'
    if e.complete(out):return
    part=e.fresh(out);allz=[];records=[];pair_records=[]
    from aim2_embed import full_graph_input
    for fold in range(1,6):
        m=load_model(fold)
        with torch.no_grad():
            z=torch.stack([m.encode(*(v.double() for v in full_graph_input(CTX['adj'][row]))) for row in CTX['people'].row])
            assert z.shape==(71,90,2) and torch.isfinite(z).all();allz.append(z.numpy())
            fg=e.hg.shared.fold_graphs(CTX['man'],CTX['spl'],fold)
            for row in fg.test:
                g=CTX['graphs'][row];h=m.encode(g['features'],g['adj_train_norm'])
                ps=m.decode(h,g['test_pos']).numpy();ns=m.decode(h,g['test_neg']).numpy()
                truth=np.r_[np.ones(20),np.zeros(20)];sc=np.r_[ps,ns]
                tp=int(sum(ps>=.5));fp=int(sum(ns>=.5));tn=20-fp;fn=20-tp
                info=CTX['man'].loc[CTX['man'].row.eq(row)].iloc[0]
                records.append(dict(encoder='GCN',fold=fold,row=row,cohort=info.cohort,site=info.site,roc_auc=roc_auc_score(truth,sc),ap=average_precision_score(truth,sc),sensitivity=tp/20,specificity=tn/20,precision=tp/(tp+fp) if tp+fp else np.nan,f1=2*tp/(2*tp+fp+fn),accuracy=(tp+tn)/40))
                for label,pairs,values in [(1,g['test_pos'].numpy(),ps),(0,g['test_neg'].numpy(),ns)]:
                    for (i,j),value in zip(pairs,values):pair_records.append(dict(fold=fold,row=row,i=int(i),j=int(j),label=label,score=float(value)))
    z=np.stack(allz)
    np.savez_compressed(part/'embeddings.npz',subject_key=CTX['people'].subject_key.to_numpy(str),row=CTX['people'].row.to_numpy(int),fold=CTX['people'].fold.to_numpy(int),Z=z,radii=np.linalg.norm(z,axis=-1),tangent=z.reshape(5,71,180))
    pd.DataFrame(records).sort_values('row').to_csv(part/'aim1_per_graph.csv',index=False)
    pairs=pd.DataFrame(pair_records);keys=['fold','row','i','j','label']
    for family in ['HGCN','FHNN']:
        ref=pd.read_csv(e.BASE/'features'/family/'aim1_per_pair.csv')
        pd.testing.assert_frame_equal(pairs[keys].sort_values(keys).reset_index(drop=True),ref[keys].sort_values(keys).reset_index(drop=True))
    pairs.to_csv(part/'aim1_per_pair.csv',index=False);e.commit(part,out)
    print('SAVED GCN embeddings and identical Aim 1 pairs',flush=True)


def make_features(z,mask):
    selected=z[:,mask]
    return dict(radii=np.linalg.norm(selected,axis=-1),tangent=selected.reshape(len(z),-1),D=np.linalg.norm(selected[:,None]-selected[None,:],axis=-1).sum(-1))


def features():
    p=BASE/'features/GCN';assert e.complete(p)
    with np.load(p/'embeddings.npz') as f:
        return {k:make_features(f['Z'][k-1][CTX['idx']],CTX['mask']) for k in range(1,6)}


def observed():
    F=features();y=CTX['y'];folds=CTX['folds']
    for name in MODELS:
        for k in range(1,6):
            out=BASE/'observed/GCN'/name/f'fold{k}'
            if e.complete(out):continue
            part=e.fresh(out);tr=np.flatnonzero(folds!=k);te=np.flatnonzero(folds==k)
            assert F[k]['tangent'].shape==(52,104) and F[k]['radii'].shape==(52,52)
            assert np.median(F[k]['D'][np.ix_(tr,tr)][np.triu_indices(len(tr),1)])>0
            p,sc=e.classifiers.fit_predict(name,'moca6m',F[k],tr,te,y)
            if name=='M4':
                pp,est,selection=e.fit_m4(F[k]['tangent'],y,tr,te);np.testing.assert_array_equal(p,pp)
                joblib.dump(est,part/'classifier.joblib');e.atomic(part/'selection.json',selection)
            else:e.atomic(part/'roles.json',dict(train=tr.tolist(),test=te.tolist()))
            pd.DataFrame(dict(subject_key=CTX['people'].iloc[CTX['idx'][te]].subject_key.to_numpy(),site=CTX['sites'][te],fold=k,true_score=y[te],true_class=CTX['yc'][te],prediction=p,predicted_class=(p<25.5).astype(int),score=sc)).to_csv(part/'predictions.csv',index=False)
            e.commit(part,out)
    print('SAVED 20 GCN clinical fits',flush=True)


def predictions(name='M4'):
    keys=CTX['people'].iloc[CTX['idx']].subject_key.to_numpy()
    p=pd.concat([pd.read_csv(BASE/'observed/GCN'/name/f'fold{k}/predictions.csv') for k in range(1,6)]).set_index('subject_key').loc[keys].reset_index()
    assert len(p)==52;return p

WORKER=None

def init_worker():
    global WORKER
    setup();WORKER=features();threadpool_limits(limits=1)

def perm_job(i):
    return i,e.classifiers.perm_once(10000+i,MODELS,'moca6m',WORKER,CTX['folds'],CTX['y'],CTX['sites'],CTX['yc'])

def permutations():
    todo=[]
    for i in range(1000):
        p=BASE/'permutations/GCN'/f'round{i:04d}.json'
        if p.exists():
            saved=e.util.signed_read(p);assert saved['index']==i and saved['seed']==10000+i
        else:todo.append(i)
    saved=1000-len(todo);print('GCN PERMUTATIONS',saved,'/1000 saved',flush=True)
    status(state='permutations',saved=saved,total=1000)
    if not todo:return
    with concurrent.futures.ProcessPoolExecutor(max_workers=2,initializer=init_worker) as pool:
        tasks={pool.submit(perm_job,i):i for i in todo}
        for future in concurrent.futures.as_completed(tasks):
            i,values=future.result();e.util.signed_save(BASE/'permutations/GCN'/f'round{i:04d}.json',dict(index=i,seed=10000+i,metrics=values))
            saved+=1
            if saved%20==0:print('GCN PERMUTATIONS',saved,'/1000 saved',flush=True);status(state='permutations',saved=saved,total=1000)


def stats_module():
    spec=importlib.util.spec_from_file_location('gcn_shared_final_metrics',ROOT/'VCI_FHNN/scripts/aim2_final_model.py')
    stats=importlib.util.module_from_spec(spec);spec.loader.exec_module(stats);return stats


def metrics():
    stats=stats_module();null=pd.DataFrame([e.util.signed_read(BASE/'permutations/GCN'/f'round{i:04d}.json')['metrics'] for i in range(1000)])
    null.to_csv(BASE/'gcn_null.csv',index=False);tests=[]
    for name in MODELS:
        g=predictions(name);y=g.true_class.to_numpy(int);p=g.predicted_class.to_numpy(int)
        r=stats.all_metrics(y,p,g.score.to_numpy(),g.prediction.to_numpy(),g.true_score.to_numpy())
        tests.append(dict(encoder='GCN',model=name,ba=r['balanced_accuracy'],mae=r['mae'],permutation_p=(1+sum(null[name]>=r['balanced_accuracy']))/1001,permutation_p_mae=(1+sum(null[name+'_mae']<=r['mae']))/1001))
        if name=='M4':
            table=stats.with_ci(y,p,g.score.to_numpy(),g.prediction.to_numpy(),g.true_score.to_numpy());table.insert(0,'encoder','GCN');table['chance']=table.metric.map(stats.chance(y,p));table.to_csv(BASE/'clinical_metrics.csv',index=False)
            site=[]
            for s in ['JHU','UTH']:
                sg=g[g.site.eq(s)];yy=sg.true_class.to_numpy(int);pp=sg.predicted_class.to_numpy(int)
                site.append(dict(encoder='GCN',site=s,n=len(sg),n_impaired=int(yy.sum()),tn=int(sum((yy==0)&(pp==0))),fp=int(sum((yy==0)&(pp==1))),fn=int(sum((yy==1)&(pp==0))),tp=int(sum((yy==1)&(pp==1))),**stats.class_stats(yy,pp),auc=roc_auc_score(yy,sg.score)))
            pd.DataFrame(site).to_csv(BASE/'clinical_by_site.csv',index=False)
    for row,h in zip(tests,e.classifiers.holm([r['permutation_p'] for r in tests])):row['holm_4']=h
    pd.DataFrame(tests).to_csv(BASE/'permutation_summary.csv',index=False)
    graph=pd.read_csv(BASE/'features/GCN/aim1_per_graph.csv').sort_values('row');assert len(graph)==257
    rows=[]
    for subset in ['all','VCI','MCI']:
        sg=graph if subset=='all' else graph[graph.cohort.eq(subset)]
        idx=np.random.default_rng(0).integers(0,len(sg),(2000,len(sg)))
        for metric in ['roc_auc','ap','sensitivity','specificity','precision','f1','accuracy']:
            values=sg[metric].to_numpy();lo,hi=np.percentile(np.nanmean(values[idx],1),[2.5,97.5])
            rows.append(dict(encoder='GCN',subset=subset,metric=metric,estimate=np.nanmean(values),ci_lo=lo,ci_hi=hi,n_graphs=len(sg)))
    pd.DataFrame(rows).to_csv(BASE/'aim1_metrics.csv',index=False)
    paired=[];a=predictions();y=a.true_class.to_numpy();g0=np.flatnonzero(y==0);g1=np.flatnonzero(y==1);rng=np.random.default_rng(0)
    ix=np.stack([np.r_[rng.choice(g0,len(g0)),rng.choice(g1,len(g1))] for _ in range(2000)])
    for family in ['HGCN','FHNN']:
        b=e.predictions(family);np.testing.assert_array_equal(a.subject_key,b.subject_key);np.testing.assert_array_equal(a.true_score,b.true_score)
        aa=a.predicted_class.to_numpy();bb=b.predicted_class.to_numpy()
        diff=((aa[ix[:,:36]]==0).mean(1)-(bb[ix[:,:36]]==0).mean(1)+(aa[ix[:,36:]]==1).mean(1)-(bb[ix[:,36:]]==1).mean(1))/2
        error=np.abs(a.prediction.to_numpy()-CTX['y'])-np.abs(b.prediction.to_numpy()-CTX['y'])
        paired.append(dict(direction='GCN minus fresh '+family,ba_change=balanced_accuracy_score(y,aa)-balanced_accuracy_score(y,bb),ba_ci=np.percentile(diff,[2.5,97.5]).tolist(),mae_change=float(error.mean()),mae_ci=np.percentile(error[ix].mean(1),[2.5,97.5]).tolist(),scope='Conditional paired patient resampling, not an independent superiority test.'))
    e.atomic(BASE/'paired_comparison.json',paired)
    print('SAVED GCN metrics and inference',flush=True)


def audit():
    F=features();checks=0
    for name in MODELS:
        for k in range(1,6):
            folder=BASE/'observed/GCN'/name/f'fold{k}';assert e.complete(folder)
            p=pd.read_csv(folder/'predictions.csv');tr=np.flatnonzero(CTX['folds']!=k);te=np.flatnonzero(CTX['folds']==k)
            pred,score=e.classifiers.fit_predict(name,'moca6m',F[k],tr,te,CTX['y'])
            np.testing.assert_allclose(pred,p.prediction,atol=1e-8,rtol=1e-7);np.testing.assert_allclose(score,p.score,atol=1e-8,rtol=1e-7);checks+=1
    for k in range(1,6):
        folder=checkpoint(k);assert e.complete(folder);history=pd.read_csv(folder/'history.csv');saved=json.loads((folder/'audit.json').read_text())
        assert int(history.loc[history.selection_score.idxmax(),'epoch'])==saved['best_epoch']
    values=e.classifiers.perm_once(10500,MODELS,'moca6m',F,CTX['folds'],CTX['y'],CTX['sites'],CTX['yc'])
    saved=e.util.signed_read(BASE/'permutations/GCN/round0500.json')['metrics']
    for name,value in values.items():assert np.isclose(value,saved[name],atol=1e-10)
    e.check_graphs();assert setup()==json.loads((BASE/'manifest.json').read_text())
    e.atomic(BASE/'audit.json',dict(status='passed',observed_outer_fits_replayed=checks,checkpoints_verified=5,permutation_rounds=1000,patient_graph_source_and_parent_checks_passed=True,intrinsic_dimensions=2,selected_regions=52,clinical_features=104))
    print('GCN AUDIT PASSED',flush=True)


def run(command):
    with threadpool_limits(limits=1):
        setup(write=True);e.check_graphs()
        if command=='check':
            torch.manual_seed(0);m=model();g=CTX['graphs'][0];z=m.encode(g['features'],g['adj_train_norm'])
            loss=e.ref.make_loss('margin',.25)(m.decode(z,g['train_pos']),m.decode(z,g['neg_pool'][:850]));assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
            print('GCN finite forward/backward; output',tuple(z.shape),'parameters',sum(p.numel() for p in m.parameters()),flush=True)
        elif command=='all':
            for fold in range(1,6):train(fold)
            status(state='features');extract();observed();permutations();metrics();audit();status(state='complete')
            print('MATCHED GCN EXPERIMENT COMPLETE',flush=True)
        elif command=='audit':audit()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['check','all','start','status','audit']);a=parser.parse_args();BASE.mkdir(parents=True,exist_ok=True)
    if a.command=='status':
        print((BASE/'status.json').read_text() if (BASE/'status.json').exists() else 'Not started')
        print('Checkpoints:',len(list((BASE/'encoders/GCN').glob('*/complete.json'))),'/5')
        print('Permutation rounds:',len(list((BASE/'permutations/GCN').glob('round*.json'))),'/1000');print('Log:',BASE/'workflow.log');return
    if a.command=='start':
        cmd=[sys.executable,'-u',str(Path(__file__)),'all']
        if sys.platform=='darwin':cmd=['caffeinate','-i']+cmd
        with (BASE/'launcher.log').open('a') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        e.atomic(BASE/'launcher.json',dict(pid=proc.pid));print('Started matched GCN, PID',proc.pid);return
    with (BASE/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        class Tee:
            def __init__(self,s,f):self.s,self.f=s,f
            def write(self,v):self.s.write(v);self.f.write(v);self.f.flush()
            def flush(self):self.s.flush();self.f.flush()
        with (BASE/'workflow.log').open('a',buffering=1) as log,contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
            try:run(a.command)
            except Exception as exc:
                status(state='failed',error=str(exc));raise

if __name__=='__main__':main()
