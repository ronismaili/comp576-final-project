"""Repeat the fixed Theta 5%-versus-20% comparison with new encoder seeds.

Seed 0 is historical. Seeds 1 and 2 form the primary replication analysis.
A fixed probability ensemble and known-site summaries are secondary analyses.
"""
from __future__ import annotations
import argparse
import contextlib
import copy
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault('LOKY_MAX_CPU_COUNT','1')
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
import yaml

import A2_E7_10_encoder_studies as study
hgcn,ROOT,HERE=study.hgcn,study.ROOT,study.HERE
STEM='A2_E11_theta_density_stability'
DEFAULT=HERE/'config'/f'{STEM}.yaml'
VARIANTS={'binary05':200,'binary20':801}


def read_config(path):
    cfg=yaml.safe_load(Path(path).read_text())
    if cfg['experiment']!='E11' or cfg['bands']!=['Theta'] or cfg['folds']!=[1,2,3,4,5]:
        raise ValueError('Keep E11, Theta, and the five original patient folds')
    if cfg['encoder_seeds']!=[0,1,2] or cfg['replication_seeds']!=[1,2] or cfg['classifier_seed']!=0:
        raise ValueError('Keep historical seed zero, replication seeds one/two, and classifier seed zero')
    if cfg['threads']!=1 or cfg['bootstrap_samples']!=2000 or cfg['n_permutations']!=0:
        raise ValueError('Keep one thread and 2000 descriptive bootstrap draws; no permutation inference')
    out=(ROOT/cfg['output_root']).resolve()
    if not out.is_relative_to(HERE/'results'):raise ValueError('Outputs must stay under ignored HGCN/results')
    enc,common=hgcn.read_config(ROOT/cfg['encoder_config'])
    pc,_,_=study.pilot.read_config(ROOT/cfg['population_config'])
    return cfg,enc,common,pc,out


def verify_e7(cfg):
    folder=ROOT/cfg['source_e7']
    manifest=json.loads((folder/'manifest.json').read_text())
    for name,sha in manifest['sha256'].items():
        if study.digest(ROOT/name)!=sha:raise ValueError(f'E7 source fingerprint changed: {name}')
    if json.loads((folder/'status.json').read_text())['state']!='complete':raise ValueError('E7 must be complete')
    files=[folder/'manifest.json']
    for variant in VARIANTS:
        for fold in cfg['folds']:
            job=folder/'theta'/variant/f'fold{fold}'
            if not study.complete(job):raise ValueError('E7 reference job is incomplete')
            files += [p for p in job.rglob('*') if p.is_file()]
    return files


def prepare(cfg,common,pc,path):
    people,man,splits,arrays,files=study.prepare(cfg,common,pc)
    files += verify_e7(cfg)+[Path(__file__).resolve(),Path(path).resolve()]
    return people,man,splits,arrays['Theta'],sorted(set(files))


def make_manifest(cfg,files):
    return {'schema':1,'config':cfg,'densities':VARIANTS,
            'sha256':{str(p.relative_to(ROOT)):study.digest(p) for p in files},
            'versions':{k:importlib.metadata.version(k) for k in ('torch','numpy','scipy','pandas','scikit-learn','pyyaml','joblib')},
            'primary':'Mean paired balanced-accuracy difference across new seeds 1 and 2, density 20% minus density 5%.',
            'secondary':['All-three-seed mean','Equal-weight probability ensemble across all three seeds','JHU/UTH summaries'],
            'inference':'Exploratory stability analysis. Previously inspected patients. Seeds do not create independent patients.'}


def run_job(cfg,enc,common,people,man,splits,full,graphs,seed,variant,fold,out):
    folder=out/f'seed{seed}'/variant/f'fold{fold}'
    if study.complete(folder):print(f'SKIP seed{seed}/{variant}/fold{fold}',flush=True);return
    partial=folder.with_name(folder.name+'.partial')
    if partial.exists():shutil.rmtree(partial)
    partial.mkdir(parents=True)
    fg,train,test=study.subject_partitions(man,splits,people,fold)
    start=time.perf_counter();print(f'START seed{seed}/{variant}/fold{fold}',flush=True)
    current=copy.deepcopy(enc);current['study'].update(bands=['Theta'],folds=[fold],seeds=[seed])
    hgcn.initialize(current,seed)
    if seed==0:
        source=ROOT/cfg['source_e7']/'theta'/variant/f'fold{fold}'
        if not study.complete(source):raise ValueError('Historical fold failed integrity check')
        (partial/'model').mkdir()
        shutil.copy2(source/'model/checkpoint.pt',partial/'model/checkpoint.pt')
        with np.load(source/'features.npz') as z:
            embeddings=z['Z'].copy();features,error=study.geometry(embeddings)
        original=json.loads((source/'audit.json').read_text())
        if original['encoder_outer_overlap']!=0 or original['classifier_train_indices']!=train.tolist() or original['outer_test_indices']!=test.tolist():
            raise ValueError('Historical fold patient roles differ')
        audit={'reused_historical':True,'source_job':str(source.relative_to(ROOT)),
               'source_marker_sha256':study.digest(source/'complete.json'),'best_epoch':original.get('best_epoch'),
               'training_rows':fg.train,'validation_rows':fg.val,'constraint_max_error':error}
    else:
        audit=hgcn.train_fold(current,common,graphs,man,splits,'Theta',fold,seed,partial/'model')
        model=hgcn.HGCNModel(current,90)
        model.load_state_dict(torch.load(partial/'model/checkpoint.pt',map_location='cpu',weights_only=True))
        embeddings=study.encode_people(model,[study.normalized_input(full[row]) for row in people.row])
        features,error=study.geometry(embeddings)
        audit.update(training_rows=fg.train,validation_rows=fg.val,reused_historical=False,constraint_max_error=error)
    fitted,score=study.classifier_fit(features['radii'],people.impaired.to_numpy(),train,test,'hgb',cfg['classifier_seed'])
    prediction=(score>.5).astype(int)
    if seed==0:
        old=pd.read_csv(source/'predictions.csv');old=old[old.classifier.eq('hgb')].sort_values('patient_index')
        np.testing.assert_allclose(score,old.score.to_numpy(),rtol=0,atol=1e-12)
        np.testing.assert_array_equal(prediction,old.prediction)
    joblib.dump(fitted,partial/'classifier.joblib')
    np.savez_compressed(partial/'features.npz',Z=embeddings,**features)
    rows=people.iloc[test][['subject_key','site','fold','impaired']].copy()
    rows=rows.rename(columns={'impaired':'true_impaired'});rows['patient_index']=test
    rows['encoder_seed']=seed;rows['variant']=variant;rows['score']=score;rows['prediction']=prediction
    rows.to_csv(partial/'predictions.csv',index=False)
    (partial/'encoder_config.yaml').write_text(yaml.safe_dump(current,sort_keys=False))
    train_keys=set(man.loc[man.row.isin(fg.train+fg.val),'subject_key'])
    overlap=set(people.iloc[test].subject_key)&train_keys
    if overlap:raise ValueError('Outer patient entered encoder fitting or selection')
    audit.update(experiment='E11',encoder_seed=seed,classifier_seed=cfg['classifier_seed'],variant=variant,fold=fold,
                 classifier_train_indices=train.tolist(),outer_test_indices=test.tolist(),encoder_outer_overlap=0,
                 elapsed_seconds=time.perf_counter()-start)
    study.atomic_json(partial/'audit.json',audit);study.commit(partial,folder)
    print(f"DONE seed{seed}/{variant}/fold{fold} ({audit['elapsed_seconds']:.1f}s)",flush=True)


def paired_seed_analysis(y,p05,p20,B,seed):
    """One patient resample shared by every seed and both densities. No seed pooling."""
    y=np.asarray(y);p05=np.asarray(p05);p20=np.asarray(p20)
    if p05.ndim!=2 or p05.shape!=p20.shape or p05.shape[1]!=len(y) or not len(p05):
        raise ValueError('Expected seed by patient prediction arrays')
    groups=[np.flatnonzero(y==c) for c in (0,1)]
    if any(not len(i) for i in groups):raise ValueError('Both target classes are required')
    correct={}
    for name,p in [('binary05',p05),('binary20',p20)]:
        correct[name]=[(p[:,idx]==c).astype(float) for c,idx in enumerate(groups)]
    mean={k:float(sum(a.mean() for a in v)/2) for k,v in correct.items()}
    rng=np.random.default_rng(seed);boot=[]
    for _ in range(B):
        indices=[rng.integers(0,len(idx),len(idx)) for idx in groups]
        boot.append(sum((correct['binary20'][c][:,i]-correct['binary05'][c][:,i]).mean() for c,i in enumerate(indices))/2)
    lo,hi=np.percentile(boot,[2.5,97.5])
    return {'ba_binary05':mean['binary05'],'ba_binary20':mean['binary20'],
            'delta_balanced_accuracy':mean['binary20']-mean['binary05'],'ci_lo':float(lo),'ci_hi':float(hi),
            'n_patients':len(y),'n_seeds':len(p05)}


def assemble(out,cfg,people):
    expected=len(cfg['encoder_seeds'])*2*5
    markers=list(out.glob('seed*/*/fold*/complete.json'));assert len(markers)==expected
    frames=[]
    for marker in markers:
        assert study.complete(marker.parent)
        frames.append(pd.read_csv(marker.parent/'predictions.csv'))
    pred=pd.concat(frames,ignore_index=True);rows=[];scores={};decisions={}
    for seed in cfg['encoder_seeds']:
        for variant in VARIANTS:
            g=pred[(pred.encoder_seed==seed)&(pred.variant==variant)].sort_values('patient_index')
            assert len(g)==len(people) and np.array_equal(g.patient_index,np.arange(len(people)))
            assert np.array_equal(g.subject_key,people.subject_key) and np.array_equal(g.true_impaired,people.impaired)
            assert np.array_equal(g.fold,people.fold)
            y=g.true_impaired.to_numpy();p=g.prediction.to_numpy();score=g.score.to_numpy()
            scores[seed,variant]=score;decisions[seed,variant]=p
            rows.append({'encoder_seed':seed,'variant':variant,'historical':seed==0,
                         **study.prior.metrics(y,p,score,people.fold.to_numpy(),people.site.to_numpy(),cfg['bootstrap_samples'],0)})
    per_seed=pd.DataFrame(rows);per_seed.to_csv(out/'per_seed_metrics.csv',index=False)
    pred.to_csv(out/'predictions.csv',index=False)
    changes=[];y=people.impaired.to_numpy()
    for seed in cfg['encoder_seeds']:
        d=paired_seed_analysis(y,decisions[seed,'binary05'][None,:],decisions[seed,'binary20'][None,:],cfg['bootstrap_samples'],0)
        changes.append({'analysis':f'seed{seed}',**d})
    for label,seeds in [('new_seed_mean',cfg['replication_seeds']),('all_seed_mean',cfg['encoder_seeds'])]:
        d=paired_seed_analysis(y,np.stack([decisions[q,'binary05'] for q in seeds]),
                              np.stack([decisions[q,'binary20'] for q in seeds]),cfg['bootstrap_samples'],0)
        changes.append({'analysis':label,**d})
    ensembles=[];ep={}
    for variant in VARIANTS:
        score=np.mean([scores[q,variant] for q in cfg['encoder_seeds']],axis=0)
        ep[variant]=(score>.5).astype(int)
        ensembles.append({'variant':variant,**study.prior.metrics(y,ep[variant],score,people.fold.to_numpy(),
                                           people.site.to_numpy(),cfg['bootstrap_samples'],0)})
        table=people[['subject_key','site','fold']].copy();table['true_impaired']=y
        table['score']=score;table['prediction']=ep[variant];table.to_csv(out/f'ensemble_{variant}_predictions.csv',index=False)
    ensemble=pd.DataFrame(ensembles);ensemble.to_csv(out/'ensemble_metrics.csv',index=False)
    d=paired_seed_analysis(y,ep['binary05'][None,:],ep['binary20'][None,:],cfg['bootstrap_samples'],0)
    d['n_seeds']=len(cfg['encoder_seeds'])
    changes.append({'analysis':'fixed_probability_ensemble',**d})
    changes=pd.DataFrame(changes);changes.to_csv(out/'paired_changes.csv',index=False)
    return per_seed,ensemble,changes


def write_report(cfg,out,per_seed,ensemble,changes):
    primary=changes.set_index('analysis').loc['new_seed_mean']
    new=changes[changes.analysis.isin(['seed1','seed2'])]
    positive=int(new.delta_balanced_accuracy.gt(0).sum())
    finding=('The density gain persisted in both new training seeds.' if positive==2 else
             'The density gain did not persist in both new training seeds.')
    lines=['# E11: Theta graph-density stability','', '[Wiki home](index.md) | [Fixed protocol](A2_E11_theta_density_stability_protocol.md)','',
           'Status: completed exploratory stability analysis.',f"Date: {datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M %Z')}.",'',
           '## Main finding','',finding,
           f"Across new seeds 1 and 2, mean balanced accuracy was **{primary.ba_binary05:.1%} at 5% density** and **{primary.ba_binary20:.1%} at 20% density**.",
           f"The paired mean change was **{100*primary.delta_balanced_accuracy:+.1f} percentage points**, with a 95% patient-bootstrap interval of [{100*primary.ci_lo:+.1f}, {100*primary.ci_hi:+.1f}].",'',
           'This analysis checks initialization sensitivity on the same patients. It does not provide independent clinical replication.','',
           '## Fixed comparison','',
           'We compared Theta graphs with 200 and 801 unique edges. All other encoder settings stayed at the original baseline.',
           'Encoder seeds were 0, 1, and 2. Seed 0 was historical, and seeds 1 and 2 supplied the primary stability check.',
           'The fixed classifier was shallow gradient boosting on 90 regional radii. Its random seed stayed at zero.',
           'Training retained the original 500-epoch maximum, 100-epoch minimum, and 50-epoch validation patience.','',
           'The 71 patients, one-month MoCA categories, five patient folds, and checkpoint-selection rule stayed unchanged.',
           'Every outer evaluation patient stayed outside encoder training, encoder validation, and classifier fitting.',
           'MCI supplied allowed pretraining graphs. It supplied no cognitive training labels.','',
           '## Results by training seed','',f'![Density stability and paired changes]({STEM}_results.png)','',
           '| Encoder seed | Source | Density | Balanced accuracy | ROC-AUC | Macro-F1 | Sensitivity | Specificity | JHU BA | UTH BA |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in per_seed.to_dict('records'):
        lines.append(f"| {r['encoder_seed']} | {'Historical' if r['historical'] else 'New'} | {r['variant']} | {r['balanced_accuracy']:.1%} | {r['auc']:.3f} | {r['macro_f1']:.3f} | {r['sensitivity']:.1%} | {r['specificity']:.1%} | {r['ba_JHU']:.1%} | {r['ba_UTH']:.1%} |")
    lines+=['','## Paired density changes','',
            'Changes are 20% minus 5% density. All procedures use the same evaluation patients.',
            'The bootstrap resamples patients within target class. It uses the same resampled patients for all seeds and both densities.',
            'Three seeds remain 71 patients. We do not treat the seed predictions as 213 independent patients.','',
            '| Analysis | BA at 5% | BA at 20% | Change, percentage points | 95% interval |','|---|---:|---:|---:|---|']
    for r in changes.to_dict('records'):
        lines.append(f"| {r['analysis']} | {r['ba_binary05']:.1%} | {r['ba_binary20']:.1%} | {100*r['delta_balanced_accuracy']:+.1f} | [{100*r['ci_lo']:+.1f}, {100*r['ci_hi']:+.1f}] |")
    lines+=['','## Fixed probability ensemble','',
            'The secondary ensemble averages the three seed probabilities, then applies the fixed threshold of 0.5.',
            'It keeps every declared seed. It does not select the highest-scoring seed.','',
            '| Density | Balanced accuracy | ROC-AUC | Macro-F1 | JHU BA | UTH BA |','|---|---:|---:|---:|---:|---:|']
    for r in ensemble.to_dict('records'):
        lines.append(f"| {r['variant']} | {r['balanced_accuracy']:.1%} | {r['auc']:.3f} | {r['macro_f1']:.3f} | {r['ba_JHU']:.1%} | {r['ba_UTH']:.1%} |")
    lines+=['','## Limits','',
            'We selected the Theta density lead after inspecting earlier results on these patients. This follow-up remains exploratory.',
            'No new permutation inference ran for the expanded experiment family. The bootstrap does not correct for the earlier density selection.','',
            'Additional seeds test optimization stability. They do not add patients or prove generalization to another hospital.',
            'The site results concern known-site patient folds. They are not leave-one-site-out evaluations.','',
            'Density changes both the encoder input and the link-prediction targets. These results cannot isolate weaker connections as the cause.',
            'This experiment did not tune hyperparameters, search additional densities, or use the global Aim 1 sweep winner.','',
            '## Checks and saved evidence','',
            '- All 30 fold jobs passed saved-file integrity and patient-role checks.',
            '- Seed-0 features and predictions matched the audited E7 reference.',
            '- Each new fold saved its checkpoint, training history, features, and predictions.',
            '- The manifest records input, source, configuration, and dependency fingerprints.',
            '- The report contains aggregate results. Patient-level outputs remain outside Git.','',
            f"Local output folder: `{cfg['output_root']}/`.",
            f"[Per-seed metrics](../results/encoder_studies/E11/per_seed_metrics.csv), [paired changes](../results/encoder_studies/E11/paired_changes.csv), and [ensemble metrics](../results/encoder_studies/E11/ensemble_metrics.csv) support this report.",'']
    text='\n'.join(lines);(out/'report.md').write_text(text);(HERE/'wiki'/f'{STEM}_results.md').write_text(text)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for variant,color in [('binary05','#808b9e'),('binary20','#3269a8')]:
        a=per_seed[per_seed.variant.eq(variant)].set_index('encoder_seed').loc[cfg['encoder_seeds']]
        axes[0].plot(cfg['encoder_seeds'],a.balanced_accuracy*100,'o-',label=variant,color=color)
    axes[0].set(xticks=cfg['encoder_seeds'],xlabel='Encoder seed (0 historical)',ylabel='Balanced accuracy (%)',ylim=(0,100))
    axes[0].axhline(50,ls='--',color='gray');axes[0].legend()
    a=changes[changes.analysis.isin(['seed0','seed1','seed2','new_seed_mean'])].set_index('analysis').loc[['seed0','seed1','seed2','new_seed_mean']]
    y=a.delta_balanced_accuracy.to_numpy()*100;lo=a.ci_lo.to_numpy()*100;hi=a.ci_hi.to_numpy()*100
    axes[1].errorbar(np.arange(4),y,yerr=[y-lo,hi-y],fmt='o',capsize=4,color='#3269a8')
    axes[1].set(xticks=np.arange(4),xticklabels=['seed0','seed1','seed2','new-seed mean'],ylabel='20% minus 5% density (percentage points)')
    axes[1].axhline(0,ls='--',color='gray');axes[1].tick_params(axis='x',rotation=15)
    fig.suptitle('E11: Theta density stability — exploratory, same 71 patients');fig.tight_layout()
    fig.savefig(HERE/'wiki'/f'{STEM}_results.png',dpi=160);fig.savefig(out/'results.png',dpi=160);plt.close(fig)


def run(path,check=False):
    cfg,enc,common,pc,out=read_config(path)
    people,man,splits,raw,files=prepare(cfg,common,pc,path);frozen=make_manifest(cfg,files)
    if check:
        print('CHECK: E7 source verified; 71 patients; five disjoint folds; fixed seeds, classifier, and ensemble',flush=True);return
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock,threadpool_limits(limits=1):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:os.nice(10)
        except OSError:pass
        if (out/'manifest.json').exists():
            if json.loads((out/'manifest.json').read_text())!=frozen:raise ValueError('Frozen E11 inputs changed; use a new output folder')
        else:study.atomic_json(out/'manifest.json',frozen)
        (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
        try:
            for seed in cfg['encoder_seeds']:
                for variant,k in VARIANTS.items():
                    full=np.asarray([study.top_graph(a,k) for a in raw]);graphs=study.graph_inputs(full,common)
                    for fold in cfg['folds']:
                        study.atomic_json(out/'status.json',{'state':'running','encoder_seed':seed,'variant':variant,'fold':fold,
                                          'completed_jobs':len(list(out.glob('seed*/*/fold*/complete.json'))),'updated_at':time.time()})
                        run_job(cfg,enc,common,people,man,splits,full,graphs,seed,variant,fold,out)
            if make_manifest(cfg,files)!=frozen:raise ValueError('Source or inputs changed during E11')
            a,b,c=assemble(out,cfg,people);write_report(cfg,out,a,b,c)
            study.atomic_json(out/'status.json',{'state':'complete','completed_jobs':30,'updated_at':time.time(),'permutations':0})
            print(a[['encoder_seed','variant','balanced_accuracy','auc']].to_string(index=False),flush=True)
            print(c.to_string(index=False),flush=True);print(f'REPORT SAVED HGCN/wiki/{STEM}_results.md',flush=True)
        except BaseException as exc:
            study.atomic_json(out/'status.json',{'state':'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                              'error':str(exc),'completed_jobs':len(list(out.glob('seed*/*/fold*/complete.json'))),'updated_at':time.time()})
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['run','check','status'])
    p.add_argument('--config',type=Path,default=DEFAULT);args=p.parse_args()
    cfg,_,_,_,out=read_config(args.config)
    if args.command=='status':
        f=out/'status.json';print(f.read_text() if f.exists() else 'Not started.');return
    if args.command=='check':run(args.config,True);return
    out.mkdir(parents=True,exist_ok=True)
    class Tee:
        def __init__(self,stream,log):self.stream,self.log=stream,log
        def write(self,x):self.stream.write(x);self.log.write(x);self.log.flush()
        def flush(self):self.stream.flush();self.log.flush()
    with (out/'run.log').open('a',buffering=1) as log:
        with contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):run(args.config)


if __name__=='__main__':main()
