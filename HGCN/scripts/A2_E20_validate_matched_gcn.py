"""Independently replay the matched GCN results and verify a real restart."""
from pathlib import Path
import json,subprocess,sys
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score,r2_score
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV,KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import A2_E20_matched_gcn as g


def performance(y,p,score,values,truth):
    tp=int(sum((y==1)&(p==1)));tn=int(sum((y==0)&(p==0)))
    fp=int(sum((y==0)&(p==1)));fn=int(sum((y==1)&(p==0)))
    sens=tp/(tp+fn);spec=tn/(tn+fp)
    f1=2*tp/(2*tp+fp+fn);f0=2*tn/(2*tn+fp+fn)
    return dict(balanced_accuracy=(sens+spec)/2,sensitivity=sens,specificity=spec,ppv=tp/(tp+fp) if tp+fp else np.nan,npv=tn/(tn+fn) if tn+fn else np.nan,accuracy=(tp+tn)/len(y),f1_impaired=f1,macro_f1=(f1+f0)/2,auc=roc_auc_score(y,score),mae=np.abs(values-truth).mean(),r2=r2_score(truth,values),spearman=spearmanr(truth,values).statistic)


def main():
    with threadpool_limits(limits=1):
        manifest=g.setup();base=g.BASE
        assert json.loads((base/'status.json').read_text())['state']=='complete'
        assert json.loads((base/'audit.json').read_text())['status']=='passed'
        records=json.loads((base/'protected_inputs.json').read_text())
        for name,digest in records.items():assert g.e.sha(g.ROOT/name)==digest,name
        for name,digest in manifest['source_sha256'].items():assert g.e.sha(g.ROOT/name)==digest,name
        c=g.CTX;F=g.features();feature=base/'features/GCN';assert g.e.complete(feature)
        pairs=pd.read_csv(feature/'aim1_per_pair.csv');graph=pd.read_csv(feature/'aim1_per_graph.csv').set_index('row')
        keys=['fold','row','i','j','label']
        for family in ['HGCN','FHNN']:
            other=pd.read_csv(g.e.BASE/'features'/family/'aim1_per_pair.csv')
            pd.testing.assert_frame_equal(pairs[keys].sort_values(keys).reset_index(drop=True),other[keys].sort_values(keys).reset_index(drop=True))
        raw=np.load(feature/'embeddings.npz');replayed=0
        from aim2_embed import full_graph_input
        for k in range(1,6):
            folder=g.checkpoint(k);assert g.e.complete(folder)
            audit=json.loads((folder/'audit.json').read_text());old=json.loads((g.e.BASE/'encoders/HGCN'/f'fold{k}/audit.json').read_text())
            for key in ['training_rows','validation_rows','test_rows']:assert audit[key]==old[key]
            train=set(c['man'].loc[c['man'].row.isin(audit['training_rows']),'subject_key'])
            val=set(c['man'].loc[c['man'].row.isin(audit['validation_rows']),'subject_key'])
            test=set(c['man'].loc[c['man'].row.isin(audit['test_rows']),'subject_key'])
            assert not (train&val or train&test or val&test)
            assert set(c['people'].loc[c['people'].fold.eq(k),'subject_key'])<=test
            history=pd.read_csv(folder/'history.csv');assert int(history.loc[history.selection_score.idxmax(),'epoch'])==audit['best_epoch']
            expected_stop=min(500,max(audit['best_epoch']+50,101));assert audit['epochs_run']==expected_stop
            m=g.load_model(k)
            with torch.no_grad():
                z=torch.stack([m.encode(*(v.double() for v in full_graph_input(c['adj'][row]))) for row in c['people'].row]).numpy()
                np.testing.assert_allclose(z,raw['Z'][k-1],rtol=1e-12,atol=1e-12)
                for row in audit['test_rows']:
                    entry=c['graphs'][row];h=m.encode(entry['features'],entry['adj_train_norm'])
                    sub=pairs[(pairs.fold==k)&(pairs.row==row)]
                    score=m.decode(h,torch.tensor(sub[['i','j']].to_numpy())).numpy()
                    np.testing.assert_allclose(score,sub.score,atol=1e-12,rtol=1e-12);replayed+=len(score)
                    truth=sub.label.to_numpy(int);pred=score>=.5
                    tp=int(sum((truth==1)&pred));tn=int(sum((truth==0)&~pred));fp=20-tn;fn=20-tp
                    point=dict(roc_auc=roc_auc_score(truth,score),ap=average_precision_score(truth,score),sensitivity=tp/20,specificity=tn/20,precision=tp/(tp+fp) if tp+fp else np.nan,f1=2*tp/(2*tp+fp+fn),accuracy=(tp+tn)/40)
                    for name,value in point.items():np.testing.assert_allclose(value,graph.loc[row,name],atol=1e-12,equal_nan=True)
            selected=z[c['idx']][:,c['mask']]
            np.testing.assert_array_equal(F[k]['tangent'],selected.reshape(52,104))
            np.testing.assert_allclose(F[k]['radii'],np.sqrt((selected**2).sum(-1)),rtol=1e-12)
            expected=np.sqrt(((selected[:,None]-selected[None,:])**2).sum(-1)).sum(-1)
            np.testing.assert_allclose(F[k]['D'],expected,rtol=1e-12,atol=1e-12)
            tr=np.flatnonzero(c['folds']!=k);te=np.flatnonzero(c['folds']==k);y=c['y'];mu=y[tr].mean();sd=y[tr].std() or 1.
            pipe=GridSearchCV(Pipeline([('s',StandardScaler()),('m',Ridge())]),{'m__alpha':[.1,1.,10.,100.]},cv=KFold(3,shuffle=True,random_state=0),scoring='neg_mean_absolute_error').fit(F[k]['tangent'][tr],(y[tr]-mu)/sd)
            predicted=pipe.predict(F[k]['tangent'][te])*sd+mu
            saved=pd.read_csv(base/'observed/GCN/M4'/f'fold{k}/predictions.csv')
            np.testing.assert_allclose(predicted,saved.prediction,atol=1e-10,rtol=1e-10)
            selection=json.loads((base/'observed/GCN/M4'/f'fold{k}/selection.json').read_text())
            assert pipe.best_params_['m__alpha']==selection['best_alpha']
        clinical=g.predictions();y=clinical.true_class.to_numpy(int);p=clinical.predicted_class.to_numpy(int);score=clinical.score.to_numpy();values=clinical.prediction.to_numpy();truth=clinical.true_score.to_numpy()
        point=performance(y,p,score,values,truth);cm=pd.read_csv(base/'clinical_metrics.csv').set_index('metric')
        for key,value in point.items():np.testing.assert_allclose(value,cm.loc[key,'estimate'],atol=1e-12,equal_nan=True)
        g0=np.flatnonzero(y==0);g1=np.flatnonzero(y==1);rng=np.random.default_rng(0)
        ix=np.stack([np.r_[rng.choice(g0,len(g0)),rng.choice(g1,len(g1))] for _ in range(2000)])
        boot=pd.DataFrame([performance(y[i],p[i],score[i],values[i],truth[i]) for i in ix])
        for key in point:
            np.testing.assert_allclose(np.nanpercentile(boot[key],[2.5,97.5]),cm.loc[key,['ci_lo','ci_hi']].to_numpy(float),atol=1e-10,rtol=1e-10)
        null=pd.DataFrame([g.e.util.signed_read(base/'permutations/GCN'/f'round{i:04d}.json')['metrics'] for i in range(1000)])
        summary=pd.read_csv(base/'permutation_summary.csv').set_index('model');pvalues=[]
        for model in g.MODELS:
            pred=g.predictions(model);stats=performance(pred.true_class.to_numpy(int),pred.predicted_class.to_numpy(int),pred.score.to_numpy(),pred.prediction.to_numpy(),pred.true_score.to_numpy())
            perm=(1+sum(null[model]>=stats['balanced_accuracy']))/1001;pvalues.append(perm)
            np.testing.assert_allclose(perm,summary.loc[model,'permutation_p'],atol=1e-12)
            np.testing.assert_allclose((1+sum(null[model+'_mae']<=stats['mae']))/1001,summary.loc[model,'permutation_p_mae'],atol=1e-12)
        order=np.argsort(pvalues);adjusted=np.empty(4);adjusted[order]=np.minimum(1,np.maximum.accumulate(np.array(pvalues)[order]*np.arange(4,0,-1)))
        np.testing.assert_allclose(adjusted,summary.loc[g.MODELS,'holm_4'].to_numpy(),atol=1e-12)
        a1=pd.read_csv(base/'aim1_metrics.csv')
        for subset in ['all','VCI','MCI']:
            sub=graph if subset=='all' else graph[graph.cohort.eq(subset)]
            indices=np.random.default_rng(0).integers(0,len(sub),(2000,len(sub)))
            for key in ['roc_auc','ap','sensitivity','specificity','precision','f1','accuracy']:
                row=a1[(a1.subset==subset)&(a1.metric==key)].iloc[0];v=sub[key].to_numpy()
                np.testing.assert_allclose([np.nanmean(v),*np.percentile(np.nanmean(v[indices],1),[2.5,97.5])],row[['estimate','ci_lo','ci_hi']].to_numpy(float),atol=1e-12,equal_nan=True)
        for saved in json.loads((base/'paired_comparison.json').read_text()):
            family=saved['direction'].split()[-1];old=g.e.predictions(family);np.testing.assert_array_equal(clinical.subject_key,old.subject_key)
            pp=old.predicted_class.to_numpy(int)
            delta=((p[ix[:,:36]]==0).mean(1)-(pp[ix[:,:36]]==0).mean(1)+(p[ix[:,36:]]==1).mean(1)-(pp[ix[:,36:]]==1).mean(1))/2
            error=np.abs(values-truth)-np.abs(old.prediction.to_numpy()-truth)
            np.testing.assert_allclose(np.percentile(delta,[2.5,97.5]),saved['ba_ci'],atol=1e-12)
            np.testing.assert_allclose(np.percentile(error[ix].mean(1),[2.5,97.5]),saved['mae_ci'],atol=1e-12)
        evidence=dict(status='passed',encoders_reencoded=5,aim1_pair_scores_replayed=replayed,independent_ridge_outer_fits=5,clinical_metrics_and_2000_intervals_recomputed=True,permutation_p_and_holm_independently_recomputed=True,paired_intervals_recomputed=True,identical_test_pairs=True,protected_original_files_unchanged=len(records),source_manifest_verified=True)
        g.e.atomic(base/'independent_validation.json',evidence)
        files=[p for folder in ['encoders','features','observed','permutations'] for p in (base/folder).rglob('*') if p.is_file()]
        before={str(p):(g.e.sha(p),p.stat().st_mtime_ns) for p in files}
        with (base/'resume_validation.log').open('w') as log:subprocess.run([sys.executable,'-u',str(Path(g.__file__)),'all'],cwd=g.ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        assert before=={str(p):(g.e.sha(p),p.stat().st_mtime_ns) for p in files}
        for name,digest in records.items():assert g.e.sha(g.ROOT/name)==digest,name
        g.e.atomic(base/'resume_validation.json',dict(status='passed',completed_file_count=len(files),sha256_and_mtime_unchanged=True))
        print(json.dumps(evidence,indent=2));print('Real GCN restart preserved',len(files),'completed files',flush=True)

if __name__=='__main__':main()
