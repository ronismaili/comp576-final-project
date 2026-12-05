"""Independently check saved predictions, roles, masks, and prior artifacts."""
from pathlib import Path
import itertools,json,hashlib
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold,StratifiedKFold
from threadpoolctl import threadpool_limits
import A2_E15_18_subnetwork_studies as e

def ba(y,p):return float(((p[y==0]==0).mean()+(p[y==1]==1).mean())/2)

def main():
    with threadpool_limits(limits=1):
        enc,common,people,_=e.prepare(write=False);e.verify_sources()
        assert json.loads((e.BASE/'audit.json').read_text())['status']=='passed'
        a=np.load(e.BASE/'population.npz');assert len(a['keys'])==52 and len(set(a['keys']))==52
        np.testing.assert_array_equal((a['y6']<26).astype(int),e.A['yc'])
        labels=(e.ROOT/'VCI_FHNN/data/interim/roi_labels.txt').read_text().splitlines();byname={}
        for i,label in enumerate(labels):side,name=label.split(' ',1);byname.setdefault(name,[]).append(i)
        pairs=np.array([byname[k] for k in sorted(byname)]);rng=np.random.default_rng(e.CFG['random_mask_seed']);seen={tuple(e.A['masks']['functional'])};generated=[]
        while len(generated)<25:
            candidate=tuple(np.sort(pairs[rng.choice(45,26,replace=False)].ravel()))
            if candidate not in seen:generated.append(list(candidate));seen.add(candidate)
        for j,mask in enumerate(generated):assert mask==e.A['masks'][f'random{j:02d}']
        functional=np.unique(np.concatenate(list(e.old.subnetworks.subnetwork_indices(e.ROOT/'VCI_FHNN/data/interim/roi_labels.txt').values())))
        np.testing.assert_array_equal(functional,e.A['masks']['functional'])
        for mask in [functional]+[np.array(v) for v in generated]:
            assert len(mask)==52 and len(set(mask))==52
            for pair in pairs:assert sum(i in mask for i in pair) in [0,2]
        man=pd.read_csv(e.ROOT/'VCI_FHNN/data/interim/manifest.csv') if (e.ROOT/'VCI_FHNN/data/interim/manifest.csv').exists() else None
        # Use the shared loader to check every recording for all 71 evaluation patients.
        _,man,spl=e.study.hgcn.shared.load_dataset(common,'Alpha');all_encoder_roles=0
        for seed,fold in itertools.product([0,1,2,3],[1,2,3,4,5]):
            folder=e.BASE/'E15/encoders'/f'seed{seed}'/f'fold{fold}';assert e.complete(folder)
            saved=json.loads((folder/'audit.json').read_text());fg=e.study.hgcn.shared.fold_graphs(man,spl,fold)
            test=set(people.loc[people.fold.eq(fold),'subject_key']);train=set(man.loc[man.row.isin(fg.train),'subject_key']);val=set(man.loc[man.row.isin(fg.val),'subject_key'])
            assert not test&train and not test&val and not train&val
            assert saved['training_rows']==fg.train and saved['validation_rows']==fg.val and saved['test_rows']==fg.test
            if seed:
                h=pd.read_csv(folder/'model/history.csv');score=(h.val_roc_auc+h.val_ap)/2;m=json.loads((folder/'model/metrics.json').read_text());assert m['best_epoch']==int(h.loc[score.idxmax(),'epoch']) and not m['test_evaluated']
            all_encoder_roles+=1
        jobs=0;inner=0;warning_jobs=0
        for exp in e.NAMES:
            for s in e.specs(exp):
                gs=[]
                for fold in e.CFG['folds']:
                    folder=e.BASE/exp/'jobs'/e.ident(s)/f'fold{fold}';assert e.complete(folder)
                    g=pd.read_csv(folder/'predictions.csv');te=np.flatnonzero(e.A['folds']==fold);tr=np.flatnonzero(e.A['folds']!=fold);X=e.features(s['seed'],fold,s['mode'])
                    np.testing.assert_array_equal(g.patient_index,te);np.testing.assert_array_equal(g.subject_key,e.A['keys'][te]);np.testing.assert_array_equal(g.moca_6m,e.A['y6'][te]);np.testing.assert_array_equal(g.true_impaired,e.A['yc'][te]);np.testing.assert_array_equal(g.site,e.A['sites'][te])
                    assert np.isfinite(g[['prediction','score']]).all().all()
                    c=json.loads((folder/'selection.json').read_text());roles=json.loads((folder/'roles.json').read_text());assert roles['train']==tr.tolist() and roles['test']==te.tolist()
                    if s['method']=='logistic':
                        np.testing.assert_array_equal(g.target,e.A['yc'][te]);np.testing.assert_array_equal(g.predicted_class,g.prediction.astype(int))
                        candidates=c['candidates'];scores=[]
                        expected=[dict(train=tr[it].tolist(),validation=tr[iv].tolist()) for it,iv in StratifiedKFold(3,shuffle=True,random_state=0).split(tr,e.A['yc'][tr])]
                        for cc in candidates:
                            assert cc['roles']==expected;assert cc['C'] in e.CFG['C']
                            b=ba(e.A['yc'][tr],np.array(cc['predictions']));auc=roc_auc_score(e.A['yc'][tr],cc['scores'])
                            assert np.isclose(b,cc['ba']) and np.isclose(auc,cc['auc']);scores.append((b,auc))
                        selected=max(range(4),key=lambda j:(*scores[j],-j));assert selected==c['best_candidate'] and c['best_params']['C']==candidates[selected]['C'];inner+=12
                    else:
                        np.testing.assert_array_equal(g.target,e.A['y6'][te]);np.testing.assert_array_equal(g.predicted_class,(g.prediction<(26 if s['mode']=='carry' else 25.5)).astype(int));np.testing.assert_allclose(g.score,-g.prediction,rtol=0,atol=1e-12)
                    if s['method']!='reference':
                        model=joblib.load(folder/'classifier.joblib');assert model.n_features_in_==X.shape[1]
                        if s['method']=='ridge':
                            assert model.best_params_==c['best_params'];np.testing.assert_allclose(model.cv_results_['mean_test_score'],c['inner_scores'],atol=1e-12,rtol=0)
                            assert model.best_index_==int(np.argmax(c['inner_scores']))
                            np.testing.assert_allclose([c['target_mean'],c['target_sd']],[e.A['y6'][tr].mean(),e.A['y6'][tr].std()],atol=1e-12,rtol=0)
                            p=model.predict(X[te])*c['target_sd']+c['target_mean'];inner+=12
                        else:p=model.predict(X[te]);np.testing.assert_allclose(model.decision_function(X[te]),g.score,atol=1e-10,rtol=0)
                        np.testing.assert_allclose(p,g.prediction,atol=1e-10,rtol=0)
                    else:
                        if s['mode']=='carry':np.testing.assert_allclose(g.prediction,e.A['y1'][te],atol=1e-12,rtol=0)
                        if s['mode']=='mean':np.testing.assert_allclose(g.prediction,e.A['y6'][tr].mean(),atol=1e-12,rtol=0)
                    warning_jobs+=bool(json.loads((folder/'runtime.json').read_text())['warnings']);jobs+=1;gs.append(g)
                joined=pd.concat(gs).sort_values('patient_index');np.testing.assert_array_equal(joined.patient_index,np.arange(52))
            sm=pd.read_csv(e.BASE/exp/'per_seed_metrics.csv')
            for r in sm.to_dict('records'):
                g=e.pred(r['origin'],r);truth=g.true_impaired.to_numpy();pc=g.predicted_class.to_numpy();assert np.isclose(ba(truth,pc),r['balanced_accuracy'])
                assert np.isclose(roc_auc_score(truth,g.score),r['auc'])
                if r['method']!='logistic':assert np.isclose(np.abs(g.prediction-e.A['y6']).mean(),r['mae'])
                for site in ['JHU','UTH']:
                    mask=g.site.eq(site).to_numpy();assert np.isclose(ba(truth[mask],pc[mask]),r['ba_'+site])
        # Clinical linear predictions must also match the earlier E13 reference.
        s=next(x for x in e.old.specifications('E13') if x['model']=='linear');prior=e.old.load_predictions('E13',s)
        now=e.pred('E18',dict(seed=-1,mode='linear',method='reference'));np.testing.assert_array_equal(prior.subject_key,now.subject_key);np.testing.assert_allclose(prior.prediction,now.prediction,atol=1e-10,rtol=0)
        protected=0
        for guard in [e.HERE/'results/aim2_extended/original_artifact_guard.json',e.BASE/'prior_extended_artifact_guard.json']:
            for rel,expected in json.loads(guard.read_text()).items():assert e.sha(e.ROOT/rel)==expected,rel;protected+=1
        assert jobs==645 and all_encoder_roles==20
        result=dict(status='passed',encoder_roles_checked=20,outer_predictions_independently_checked=645,inner_candidate_split_records_checked=inner,bilateral_masks_checked=26,clinical_reference_reproduced=True,protected_original_and_extended_files_unchanged=protected,jobs_with_warnings=warning_jobs,aggregate_metrics_independently_recomputed=True)
        e.atomic(e.BASE/'independent_validation.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
