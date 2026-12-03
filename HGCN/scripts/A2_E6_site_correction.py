"""E6: compare fixed Alpha HGCN classifiers before and after train-only site scaling.

Commands: check, run, start, status. No encoder or shared input is changed.
Patient-level outputs remain under ignored HGCN/results.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits
import yaml

import A2_E1_4_classifier_comparison as base
import A2_E5_6_validation as follow
ROOT, HERE = base.ROOT, base.HERE
DEFAULT_CONFIG = HERE / 'config/A2_E6_site_correction.yaml'


def config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    bc, _ = base.read_config(ROOT / cfg['base_config'])
    out = (ROOT / cfg['output_root']).resolve()
    if not out.is_relative_to(HERE / 'results'):
        raise ValueError('Outputs must stay under ignored HGCN/results')
    if cfg['threads'] != 1 or cfg['seed'] != bc['seed'] or cfg['scale_floor'] <= 0:
        raise ValueError('Keep one thread, the baseline seed, and a positive scale floor')
    if not 1 <= cfg['n_permutations'] <= 1000 or cfg['bootstrap_samples'] < 1:
        raise ValueError('Use a positive bootstrap budget and at most 1000 cached shuffle seeds')
    if cfg['permutation_schemes'] != ['within_site_fold', 'within_site'] or cfg['primary_scheme'] != 'within_site_fold':
        raise ValueError('Keep the previous primary and sensitivity shuffle schemes')
    if cfg['reported_moca_family_size'] != 35 or cfg['permutation_seed'] != 10000:
        raise ValueError('Keep the documented family and existing shuffle seeds')
    return cfg, bc, out


def fit_site_scaler(X, sites, train, floor):
    """Estimate each site's feature mean and population SD from training patients."""
    X, sites, train = np.asarray(X, float), np.asarray(sites, str), np.asarray(train, int)
    if X.ndim != 2 or len(X) != len(sites) or not np.isfinite(X).all():
        raise ValueError('Expected finite patient features and matching sites')
    if train.ndim != 1 or len(train) != len(np.unique(train)) or np.any((train < 0) | (train >= len(X))):
        raise ValueError('Invalid training indices')
    names = np.unique(sites[train])
    means, scales, counts, constants = [], [], [], []
    for name in names:
        idx = train[sites[train] == name]
        if len(idx) < 2:
            raise ValueError('Each training site needs at least two patients')
        mean, sd = X[idx].mean(0), X[idx].std(0, ddof=0)
        constant = sd <= floor
        means.append(mean)
        scales.append(np.where(constant, 1., sd))
        counts.append(len(idx))
        constants.append(int(constant.sum()))
    return dict(sites=names, mean=np.stack(means), scale=np.stack(scales),
                n_train=np.array(counts), constant_features=np.array(constants))


def transform_sites(X, sites, fitted):
    """Use saved parameters. Reject a site absent from the training partition."""
    X, sites = np.asarray(X, float), np.asarray(sites, str)
    if X.ndim != 2 or len(X) != len(sites) or not np.isfinite(X).all():
        raise ValueError('Expected finite patient features and matching sites')
    if X.shape[1] != fitted['mean'].shape[1] or not set(sites) <= set(fitted['sites']):
        raise ValueError('Unknown recording site or feature shape')
    result = X.copy()
    for i, name in enumerate(fitted['sites']):
        mask = sites == name
        result[mask] = (X[mask] - fitted['mean'][i]) / fitted['scale'][i]
    if not np.isfinite(result).all():
        raise ValueError('Non-finite corrected features')
    return result


def fit_predict(X, y, train, test, bc):
    model, _ = base.estimator('hgb', bc)
    model.fit(X[train], y[train])
    score = model.predict_proba(X[test])[:, 1]
    return model, (score > .5).astype(int), score


def paired_bootstrap(y, p0, s0, p1, s1, count, seed):
    """Conditional paired intervals, not a formal test of retrained model superiority."""
    rng = np.random.default_rng(seed)
    i0, i1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    ba, auc = [], []
    for _ in range(count):
        idx = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        ba.append(float(balanced_accuracy_score(y[idx], p1[idx]) - balanced_accuracy_score(y[idx], p0[idx])))
        auc.append(float(roc_auc_score(y[idx], s1[idx]) - roc_auc_score(y[idx], s0[idx])))
    result = dict(delta_ba=float(balanced_accuracy_score(y, p1) - balanced_accuracy_score(y, p0)),
                  delta_auc=float(roc_auc_score(y, s1) - roc_auc_score(y, s0)))
    result.update(zip(('delta_ba_ci_lo','delta_ba_ci_hi'), np.percentile(ba,[2.5,97.5]).tolist()))
    result.update(zip(('delta_auc_ci_lo','delta_auc_ci_hi'), np.percentile(auc,[2.5,97.5]).tolist()))
    return result


def prepare(cfg, bc):
    prior = ROOT / cfg['previous_followup']
    if json.loads((prior / 'status.json').read_text())['state'] != 'complete':
        raise ValueError('Finish the previous follow-up before E6 correction')
    manifest = json.loads((prior / 'manifest.json').read_text())
    for rel, expected in manifest['source_sha256'].items():
        if base.sha(base.recorded_path(rel, expected)) != expected:
            raise ValueError(f'Previous follow-up provenance mismatch: {rel}')
    report = json.loads((prior / 'report_provenance.json').read_text())
    for name in ('permutation_null.csv','permutation_summary.csv'):
        rel = str((prior / name).relative_to(ROOT))
        if base.sha(prior / name) != report['source_files'][rel]:
            raise ValueError('The cached reference null no longer matches its saved provenance')
    people, features, files = base.load_inputs(bc)
    null = pd.read_csv(prior / 'permutation_null.csv')
    if len(null) != 2000 or null.duplicated(['scheme','permutation']).any():
        raise ValueError('Expected the complete previous null distribution')
    null = null.set_index(['scheme','permutation'])
    folds, sites = people.fold.to_numpy(), people.site.to_numpy()
    if set(sites) != {'JHU','UTH'}:
        raise ValueError('This experiment requires the two existing VCI sites')
    arrays, params = {}, {}
    for k in range(1,6):
        X = features[k]['radii_alpha']
        train = np.flatnonzero(folds != k)
        fitted = fit_site_scaler(X, sites, train, cfg['scale_floor'])
        arrays[k] = dict(uncorrected=X, site_zscore=transform_sites(X, sites, fitted))
        params[k] = fitted
    files += [base.recorded_path(rel, expected) for rel, expected in manifest['source_sha256'].items()]
    files += [prior / name for name in ('manifest.json','permutation_null.csv','permutation_summary.csv','report_provenance.json')]
    return people, arrays, params, null, files


def manifest_for(cfg, bc, files, path):
    files = sorted(set(files + [Path(__file__).resolve(), path.resolve(), Path(base.__file__).resolve(),
                               Path(follow.__file__).resolve(), ROOT / cfg['base_config']] + base.provenance_paths()))
    return dict(schema=1, config=cfg, base_config=bc,
                source_sha256={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):base.sha(p) for p in files},
                versions={p:importlib.metadata.version(p) for p in ('numpy','scipy','pandas','scikit-learn','joblib','pyyaml')},
                correction='Per-site feature means and SD (ddof=0), fitted on outer-training patients only. SD <= floor uses scale 1.',
                scope='One new cognitive procedure. Same Alpha radii, classifier, threshold, patients, and folds.',
                diagnostic='Residual site prediction assumes known site for correction. It is not blind unknown-site inference.',
                inference='Corrected cognitive BA versus grouped label shuffles. Bonferroni over 35 reported MoCA procedures.',
                delta_interval='Paired patient bootstrap conditional on saved predictions. Not a paired label-permutation test of model equality.')


def observed(cfg, bc, out, people, arrays, params):
    y_moca = people.true_impaired.to_numpy()
    y_site = people.site.eq('UTH').to_numpy(dtype=int)
    folds, sites = people.fold.to_numpy(), people.site.to_numpy()
    predictions, summaries, fold_rows = people.copy(), [], []
    for k in range(1,6):
        folder = out / 'features' / f'fold{k}'
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / 'site_parameters.npz', **params[k])
        np.savez_compressed(folder / 'features.npz', **arrays[k])
    for target, y in (('moca',y_moca),('site',y_site)):
        for correction in ('uncorrected','site_zscore'):
            name = f'{target}_{correction}_hgb'
            pred, score = np.full(len(y),-1), np.full(len(y),np.nan)
            for k in range(1,6):
                train, test = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
                folder = out / 'fits' / name / f'fold{k}'
                folder.mkdir(parents=True, exist_ok=True)
                if base.completion(folder) is None:
                    model,p,s = fit_predict(arrays[k][correction],y,train,test,bc)
                    joblib.dump(model,folder/'classifier.joblib')
                    np.savez_compressed(folder/'predictions.npz',train=train,test=test,prediction=p,score=s)
                    base.atomic_json(folder/'complete.json',dict(procedure=name,fold=k,
                                     sha256={n:base.sha(folder/n) for n in ('classifier.joblib','predictions.npz')}))
                with np.load(folder/'predictions.npz') as z:
                    if not np.array_equal(z['test'],test) or not np.array_equal(z['train'],train):
                        raise ValueError('Saved patient assignments differ')
                    pred[test],score[test] = z['prediction'],z['score']
                fold_rows.append(dict(id=name,fold=k,n_test=len(test),target=target,
                                      balanced_accuracy=float(balanced_accuracy_score(y[test],pred[test]))))
            metric_sites = sites if target=='moca' else np.full(len(y),'pooled')
            result = base.metrics(y,pred,score,folds,metric_sites,cfg['bootstrap_samples'],cfg['seed'])
            if target=='site':
                result['n_JHU'],result['n_UTH'] = result.pop('n_normal'),result.pop('n_impaired')
                result.pop('ba_pooled',None)
            summaries.append(dict(id=name,target=target,correction=correction,**result))
            predictions[name+'_prediction'],predictions[name+'_score'] = pred,score
            print(f"Observed {name}: BA {result['balanced_accuracy']:.3f}, AUC {result['auc']:.3f}",flush=True)
            pd.DataFrame(summaries).to_csv(out/'observed_summary.csv',index=False)
    previous = pd.read_csv(ROOT/bc['output_root']/'predictions.csv').set_index('subject_key').loc[people.subject_key]
    np.testing.assert_array_equal(predictions.moca_uncorrected_hgb_prediction,previous.E4_radii_alpha_hgb_prediction)
    np.testing.assert_allclose(predictions.moca_uncorrected_hgb_score,previous.E4_radii_alpha_hgb_score,atol=1e-12,rtol=0)
    predictions['site_UTH'] = y_site
    predictions.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(fold_rows).to_csv(out/'fold_metrics.csv',index=False)
    deltas = []
    for target,y in (('moca',y_moca),('site',y_site)):
        name0,name1 = f'{target}_uncorrected_hgb',f'{target}_site_zscore_hgb'
        deltas.append(dict(target=target,**paired_bootstrap(y,predictions[name0+'_prediction'].to_numpy(),
                          predictions[name0+'_score'].to_numpy(),predictions[name1+'_prediction'].to_numpy(),
                          predictions[name1+'_score'].to_numpy(),cfg['bootstrap_samples'],cfg['seed'])))
    pd.DataFrame(deltas).to_csv(out/'paired_differences.csv',index=False)
    return pd.DataFrame(summaries),pd.DataFrame(deltas)


def corrected_cv(arrays,y,folds,bc):
    pred = np.full(len(y),-1)
    for k in range(1,6):
        train,test = np.flatnonzero(folds != k),np.flatnonzero(folds == k)
        _,p,_ = fit_predict(arrays[k]['site_zscore'],y,train,test,bc)
        pred[test] = p
    return pred


def report(cfg,out,summary,deltas,inference):
    lines=['# E6: training-only site correction','',
           'Date: 2026-12-02. Status: completed exploratory comparison.','',
           'We compared the same Alpha radii and fixed gradient-boosting classifier before and after within-site standardization.',
           'The patient folds and original frozen encoders stayed unchanged. No MoCA label entered the correction parameters.','',
           '## Method','',
           'For each feature, we computed a separate training mean and population standard deviation for JHU and UTH.',
           'We transformed each patient using the saved parameters for that patient\'s known recording site.',
           'A training standard deviation at or below 1e-12 uses scale 1. Unknown sites cause an error.',
           'This changes numeric classifier features. It does not move the original embeddings or change hyperbolic distances.',
           'The classifier uses 200 iterations, depth 2, learning rate 0.05, minimum leaf size 5, and L2 penalty 1.',
           'It uses balanced class weights, seed 0, no early stopping, and an impairment probability threshold above 0.5.',
           'We selected no hyperparameters in this comparison. Any later tuning must refit correction inside each inner training split.','',
           '## Observed scores','',
           '| Target | Features | Balanced accuracy | 95% interval | ROC-AUC |',
           '|---|---|---:|---|---:|']
    for r in summary.to_dict('records'):
        lines.append(f"| {r['target']} | {r['correction']} | {r['balanced_accuracy']:.1%} | {r['ba_ci_lo']:.1%}-{r['ba_ci_hi']:.1%} | {r['auc']:.3f} |")
    lines += ['', '## Paired differences: corrected minus uncorrected','',
              '| Target | BA difference | 95% paired interval | ROC-AUC difference |',
              '|---|---:|---|---:|']
    for r in deltas.to_dict('records'):
        lines.append(f"| {r['target']} | {r['delta_ba']*100:+.1f} points | {r['delta_ba_ci_lo']*100:+.1f} to {r['delta_ba_ci_hi']*100:+.1f} points | {r['delta_auc']:+.3f} |")
    lines += ['', 'These paired intervals resample the same patients for both arms. They do not include all training or selection uncertainty.',
              'They are not a formal paired label-permutation test of equal model performance.','',
              '## Cognitive permutation validation','',
              f"Each scheme used {cfg['n_permutations']:,} shuffles. Every new shuffle refitted the corrected classifier.",
              'The reference null comes from the previous identical classifier, patients, seeds, and shuffle schemes.',
              'We checked its provenance and the shuffled-label fingerprints. We did not rerun all previous candidates.',
              'The primary scheme preserves site and outer-fold category counts. The sensitivity scheme preserves site counts only.',
              'We adjust p-values across 35 reported MoCA procedures: the previous 34 plus this new corrected procedure.','',
              '| Arm | Scheme | Observed BA | Extreme shuffles | Raw p | Bonferroni p (35) |',
              '|---|---|---:|---:|---:|---:|']
    for r in inference.to_dict('records'):
        lines.append(f"| {r['arm']} | {r['scheme']} | {r['observed_ba']:.1%} | {r['extreme_count']}/{r['n_permutations']} | {r['perm_p']:.4f} | {r['bonferroni_p']:.4f} |")
    lines += ['', 'These tests assess cognitive association beyond the preserved groups. They do not test superiority over the uncorrected classifier.',
              'ROC-AUC remains descriptive. The correction covers the reported family, not every adaptive decision in the broader project.','',
              '## Scope and limits','',
              'Residual site prediction uses the known site during preprocessing. It is not blind prediction of an unknown site.',
              'Reduced site prediction does not prove removal of all site effects. Correction can also remove useful biological variation.',
              'This comparison uses the same 71 patients. Independent replication remains necessary.',
              'We did not run ComBat, unseen-site testing, new encoder training, or E7-E10.','',
              '## Saved evidence','',
              '- `manifest.json` fixes the source hashes, configuration, packages, and method.',
              '- `features/` stores training-only correction parameters and derived features.',
              '- `fits/` stores classifier checkpoints, patient assignments, and completion checksums.',
              '- `observed_summary.csv`, `paired_differences.csv`, and `permutation_summary.csv` contain aggregate results.',
              '- `predictions.csv` contains private patient-level outputs. All derived files remain ignored by Git.','']
    formatted=[]
    sentences=0
    for line in lines:
        if not line or line.startswith(('#','|','- ')):
            sentences=0
        else:
            count=len(re.findall(r'[.!?](?:\s|$)',line))
            if sentences and sentences+count>4:
                formatted.append('')
                sentences=0
            sentences+=count
        formatted.append(line)
    (out/'report.md').write_text('\n'.join(formatted))


def run(cfg,bc,out,path):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('The E6 runner is already active') from None
        try:os.nice(10)
        except OSError:pass
        start=time.time()
        state=dict(state='preparing',pid=os.getpid(),started_at=start,updated_at=start,
                   completed_permutations=0,total_permutations=cfg['n_permutations']*2,current=None)
        def update(**changes):
            state.update(changes,updated_at=time.time());base.atomic_json(out/'status.json',state)
        update()
        try:
            with threadpool_limits(limits=1):
                people,arrays,params,prior_null,files=prepare(cfg,bc)
                manifest=manifest_for(cfg,bc,files,path)
                mp=out/'manifest.json'
                if mp.exists() and not base.path_only_manifest_match(json.loads(mp.read_text()),manifest):
                    raise ValueError('Frozen inputs, source or settings changed. Use a new output folder.')
                if not mp.exists():base.atomic_json(mp,manifest)
                people.to_csv(out/'population.csv',index=False)
                update(state='observed',current='fixed clinical and residual-site classifiers')
                summary,deltas=observed(cfg,bc,out,people,arrays,params)
                y,sites,folds=people.true_impaired.to_numpy(),people.site.to_numpy(),people.fold.to_numpy()
                null_rows=[];completed=0
                for scheme in cfg['permutation_schemes']:
                    folder=out/'permutations'/scheme;folder.mkdir(parents=True,exist_ok=True)
                    for i in range(cfg['n_permutations']):
                        seed=cfg['permutation_seed']+i
                        yp=follow.shuffled_labels(y,sites,folds,seed,scheme)
                        fingerprint=hashlib.sha256(yp.tobytes()).hexdigest()
                        prior=prior_null.loc[(scheme,i)]
                        if prior.labels_sha256!=fingerprint or int(prior.seed)!=seed:
                            raise ValueError('Cached reference shuffle differs')
                        rp=folder/f'perm{i:04d}.json';record=follow.round_record(rp)
                        if record is None:
                            pred=corrected_cv(arrays,yp,folds,bc)
                            record=dict(scheme=scheme,permutation=i,seed=seed,labels_sha256=fingerprint,
                                        uncorrected=float(prior.E4_radii_alpha_hgb),
                                        site_zscore=float(balanced_accuracy_score(yp,pred)))
                            follow.save_round(rp,record)
                        if record['labels_sha256']!=fingerprint or record['seed']!=seed or record['scheme']!=scheme:
                            raise ValueError('Saved permutation assignment differs')
                        null_rows.append(record);completed+=1
                        update(state='permutations',completed_permutations=completed,
                               current=f'{scheme} {i+1}/{cfg["n_permutations"]}')
                        if i==0 or (i+1)%50==0:
                            pd.DataFrame(null_rows).to_csv(out/'permutation_null.csv',index=False)
                            print(f"Saved {completed}/{state['total_permutations']} rounds: {scheme} {i+1}",flush=True)
                if manifest_for(cfg,bc,files,path)!=manifest:
                    raise ValueError('Frozen inputs changed during E6')
                null=pd.DataFrame(null_rows);null.to_csv(out/'permutation_null.csv',index=False)
                stats=[]
                for scheme in cfg['permutation_schemes']:
                    for arm in ('uncorrected','site_zscore'):
                        value=float(summary.set_index('id').loc[f'moca_{arm}_hgb','balanced_accuracy'])
                        stats.append(dict(arm=arm,scheme=scheme,primary=scheme==cfg['primary_scheme'],observed_ba=value,
                                          **follow.permutation_summary(value,null.loc[null.scheme.eq(scheme),arm],
                                                                       cfg['reported_moca_family_size'])))
                inference=pd.DataFrame(stats);inference.to_csv(out/'permutation_summary.csv',index=False)
                report(cfg,out,summary,deltas,inference)
                update(state='complete',current=None,runtime_seconds=time.time()-start)
                print(f'Complete. Report: {out.relative_to(ROOT)}/report.md',flush=True)
        except BaseException as error:
            update(state='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
                   error=f'{type(error).__name__}: {error}')
            raise


def status(out):
    if not (out/'status.json').exists():print('No E6 status exists yet.');return
    obj=json.loads((out/'status.json').read_text());active=False
    with (out/'.lock').open('r') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:active=True
    print('HGCN E6 SITE CORRECTION')
    print(f"State: {obj['state']} | process active: {'yes' if active else 'no'}")
    print(f"Saved corrected-model permutation rounds: {obj['completed_permutations']}/{obj['total_permutations']}")
    print(f"Current: {obj['current'] or '-'} | status age: {time.time()-obj['updated_at']:.0f}s")
    print(f"Report: {out.relative_to(ROOT)}/report.md")
    if obj.get('error'):print('Error:',obj['error'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','run','start','status'])
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    args=parser.parse_args();cfg,bc,out=config(args.config)
    if args.command=='status':status(out)
    elif args.command=='check':
        with threadpool_limits(limits=1):
            people,_,_,_,_=prepare(cfg,bc)
            print(f'Checked {len(people)} patients, training-only site parameters, cached reference nulls and frozen sources.')
    elif args.command=='start':
        out.mkdir(parents=True,exist_ok=True)
        with (out/'.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError('The E6 runner is already active') from None
        env=os.environ.copy();env.update({k:'1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                                                        'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')})
        with (out/'run.log').open('a') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'run','--config',str(args.config.resolve())],
                                  cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        print(f'Started independent E6 runner, PID {proc.pid}. Log: {out.relative_to(ROOT)}/run.log')
    else:run(cfg,bc,out,args.config)


if __name__=='__main__':main()
