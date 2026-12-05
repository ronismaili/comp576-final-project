"""Evaluate frozen HGCN sweep selections without modifying training artifacts."""
from __future__ import annotations
import argparse,copy,fcntl,hashlib,importlib.metadata,json,math,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits
import A1_01_link_prediction as h
import A1_03_hyperparameter_sweep as sweep
import A2_E7_10_encoder_studies as files
ROOT,HERE=h.ROOT,h.HGCN_ROOT
STEM='A1_04_final_evaluation'
DEFAULT=HERE/'config'/f'{STEM}.yaml'


def frozen_selection(folder,manifest,band):
    selection=sweep.read_json(folder/band.lower()/'selection.json')
    if selection['smoke'] or selection['test_evaluated']:raise ValueError('Expected untouched validation-only selection')
    rows=[]
    for cid in selection['shortlist']:
        candidate=next(c for c in manifest['candidates'] if c['id']==cid)
        results=[sweep.completed(sweep.job_dir(folder,band,'full',cid,k)) for k in manifest['sweep']['folds']]
        if all(r is not None for r in results):rows.append(sweep.metrics_row(candidate,results))
    ranked=sorted(rows,key=lambda r:sweep.ranking(r,manifest['sweep']['auc_bin_width']))
    if ranked!=selection['ranking'] or ranked[0]!=selection['winner']:raise ValueError('Selection differs from validation ranking')
    candidate=next(c for c in manifest['candidates'] if c['id']==ranked[0]['candidate'])
    expected=sweep.job_config(manifest,candidate,band,'full',manifest['sweep']['folds'][0]);expected['study']['folds']=manifest['sweep']['folds']
    if yaml.safe_load((folder/band.lower()/'selected_config.yaml').read_text())!=expected:raise ValueError('Selected configuration differs from frozen training settings')
    paths=[str((sweep.job_dir(folder,band,'full',candidate['id'],k)/'checkpoint.pt').relative_to(folder)) for k in manifest['sweep']['folds']]
    if paths!=selection['checkpoint_paths']:raise ValueError('Selected checkpoint paths differ')
    return selection


def summarize(table,man,nparams,B,seed):
    summary=[];differences=[]
    for band,t in table.groupby('band'):
        base=man.set_index('row').loc[sorted(t.row.unique())]
        subsets={'all':np.ones(len(base),bool),'VCI':base.cohort.eq('VCI').to_numpy(),'MCI':base.cohort.eq('MCI').to_numpy()}
        for cohort,site in base.groupby(['cohort','site']).groups:
            subsets[f'{cohort}_{site}']=(base.cohort.eq(cohort)&base.site.eq(site)).to_numpy()
        for subset,mask in subsets.items():
            rows=base.index[mask]
            if not len(rows):continue
            subjects=base.loc[rows,'subject_key'].to_numpy();idx,W=h.reference.make_resamples(subjects,B,np.random.default_rng(seed))
            values={};boots={}
            for method in t.method.unique():
                x=t[t.method.eq(method)].set_index('row').loc[rows]
                row=dict(band=band,method=method,subset=subset,n_graphs=len(rows),n_subjects=len(set(subjects)),n_parameters=nparams.get((band,method)))
                for metric in ['roc_auc','ap']:
                    a=x[metric].to_numpy();values[method,metric]=a
                    bg=h.reference.boot_means(a,idx,None);bs=h.reference.boot_means(a,None,W)
                    row[metric]=float(a.mean());row[f'{metric}_ci_lo'],row[f'{metric}_ci_hi']=h.reference.ci(bg)
                    row[f'{metric}_subjectboot_ci_lo'],row[f'{metric}_subjectboot_ci_hi']=h.reference.ci(bs)
                    boots[method,metric]=(bg,bs)
                summary.append(row)
            for comparator in ['hgcn_baseline','template','CN','AA']:
                row=dict(band=band,A='hgcn_tuned',B=comparator,subset=subset)
                for metric in ['roc_auc','ap']:
                    row[f'diff_{metric}']=float((values['hgcn_tuned',metric]-values[comparator,metric]).mean())
                    for label,j in [('graph',0),('subject',1)]:
                        row[f'{metric}_{label}_ci_lo'],row[f'{metric}_{label}_ci_hi']=h.reference.ci(boots['hgcn_tuned',metric][j]-boots[comparator,metric][j])
                differences.append(row)
    return pd.DataFrame(summary),pd.DataFrame(differences)


def report(cfg,out,summary,differences,comparison,checks):
    lines=['# Aim 1: final HGCN link-prediction evaluation','', '[Wiki home](index.md)','',
           'Status: completed selected-checkpoint test evaluation.',f"Date: {datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M %Z')}.",'',
           '## What we evaluated','',
           'We evaluated the saved common-baseline and validation-selected HGCN checkpoints. We did not retrain or select models using these test results.',
           'The official sweep selected cfg051 for Alpha and cfg032 for Theta. Both selections used all five validation folds.',
           'The sweep tested 150 screening settings per band, then nine settings across five folds.',
           'The search and its training artifacts remain unchanged. This report stores test results in a separate output folder.','',
           'The graphs, patient folds, hidden edges, and negative pairs match the shared pipeline.',
           'Each test patient stayed outside that fold encoder\'s fitting and checkpoint selection.',
           'The template used training patients only. Common neighbors and Adamic-Adar used each test graph\'s visible training edges.','',
           'The test partitions had been inspected during earlier development. Treat these scores as a follow-up comparison, not a new independent test set.',
           'Global selection across folds also prevents direct reuse of these selected encoders for a fully independent Aim 2 evaluation.','',
           '## Test results','',f'![Test results by cohort and band]({STEM}_results.png)','',
           'Scores average per-recording ROC-AUC and average precision. They do not pool all region pairs into one score.',
           'The primary cohort is VCI. Combined and MCI rows support comparison with the shared team reports.','',
           '| Band | Population | Method | Graphs | ROC-AUC | AP | Parameters |','|---|---|---|---:|---:|---:|---:|']
    for r in comparison[comparison.subset.isin(['VCI','all','MCI'])].to_dict('records'):
        p='' if pd.isna(r.get('n_parameters')) else str(int(r['n_parameters']))
        lines.append(f"| {r['band']} | {r['subset']} | {r['method']} | {int(r['n_graphs'])} | {r['roc_auc']:.4f} | {r['ap']:.4f} | {p} |")
    lines+=['','## Paired improvements over the common HGCN baseline','',
            'Intervals resample patients and retain all of each patient\'s recordings. Positive changes favor the tuned model.',
            'The saved CSV files also contain graph-bootstrap intervals and comparisons with every simple reference.','',
            '| Band | Population | ROC-AUC change | 95% patient interval | AP change | 95% patient interval |','|---|---|---:|---|---:|---|']
    for r in differences[differences.B.eq('hgcn_baseline')&differences.subset.isin(['VCI','all','MCI'])].to_dict('records'):
        lines.append(f"| {r['band']} | {r['subset']} | {r['diff_roc_auc']:+.4f} | [{r['roc_auc_subject_ci_lo']:+.4f}, {r['roc_auc_subject_ci_hi']:+.4f}] | {r['diff_ap']:+.4f} | [{r['ap_subject_ci_lo']:+.4f}, {r['ap_subject_ci_hi']:+.4f}] |")
    lines+=['','## VCI site results','', '| Band | Site | Method | ROC-AUC | AP |','|---|---|---|---:|---:|']
    for r in summary[summary.subset.isin(['VCI_JHU','VCI_UTH'])].to_dict('records'):
        lines.append(f"| {r['band']} | {r['subset']} | {r['method']} | {r['roc_auc']:.4f} | {r['ap']:.4f} |")
    lines+=['','## Interpretation and limits','',
            'Compare HGCN with the group template before attributing high edge scores to patient-specific information.',
            'A strong edge predictor need not preserve the information needed to classify cognition.',
            'These results use one training seed and previously viewed test cases. The tuned model also has more parameters than the common baseline.','',
            'The archived FHNN rows come from Yash\'s saved reports. We did not retrain FHNN.',
            'We included those rows only after verifying that our regenerated reference scores matched his reports.','',
            '## Checks and saved evidence','',
            '- The evaluator verified the completed sweep, source fingerprints, selection ranking, job configuration, and checkpoint checksums.',
            '- Recomputed validation metrics matched each selected checkpoint record before test scoring.',
            '- Patient partitions were disjoint. Hidden test edges remained absent from encoder input.',
            '- Every method scored the same positive and negative pairs for a recording.',
            '- Training checkpoints, metrics, histories, and selection records stayed unchanged.','',
            f"Local output folder: `{cfg['output_root']}/`.",
            '[Aggregate test metrics](../results/final_evaluation/aim1/summary.csv), [paired differences](../results/final_evaluation/aim1/paired_differences.csv), and [team comparison](../results/final_evaluation/aim1/comparison.csv) support this report.','']
    text='\n'.join(lines);(out/'report.md').write_text(text);(HERE/'wiki'/f'{STEM}_results.md').write_text(text)
    fig,axs=plt.subplots(2,2,figsize=(11,7),sharex=False)
    methods=['hgcn_baseline','hgcn_tuned','fhnn_cfg00','fhnn_tuned','template']
    for j,band in enumerate(cfg['bands']):
        x=comparison[(comparison.band==band)&comparison.subset.eq('VCI')].set_index('method')
        ms=[m for m in methods if m in x.index]
        for i,metric in enumerate(['roc_auc','ap']):
            y=x.loc[ms,metric].to_numpy();axs[i,j].bar(range(len(ms)),y,color=['#7f8c9e' if 'baseline' in m or 'cfg00' in m else '#3269a8' for m in ms])
            axs[i,j].set_xticks(range(len(ms)),ms,rotation=23,ha='right');axs[i,j].set_ylim(.85,1.)
            axs[i,j].set_title(f'{band}: VCI test {metric}');axs[i,j].set_ylabel('Mean over recordings')
    fig.suptitle('Aim 1: saved-checkpoint test comparison — previously viewed partitions');fig.tight_layout()
    fig.savefig(HERE/'wiki'/f'{STEM}_results.png',dpi=160);fig.savefig(out/'results.png',dpi=160);plt.close(fig)


def run(path):
    cfg=yaml.safe_load(Path(path).read_text());folder=ROOT/cfg['sweep_run'];out=(ROOT/cfg['output_root']).resolve()
    if not out.is_relative_to(HERE/'results'):raise ValueError('Outputs must remain ignored')
    manifest=sweep.read_json(folder/'manifest.json');sweep.verify_sources(manifest)
    state=sweep.read_json(folder/'status.json')
    if state['phase']!='completed' or manifest['sweep']['smoke']:raise ValueError('Complete non-smoke sweep required')
    if manifest['sweep']['bands']!=cfg['bands']:raise ValueError('Band scope differs')
    selected={b:frozen_selection(folder,manifest,b) for b in cfg['bands']}
    protected={str(p.relative_to(ROOT)):h.sha256(p) for p in folder.rglob('*') if p.is_file() and (p.name in ['manifest.json','selection.json','selected_config.yaml','checkpoint.pt','history.csv','metrics.json','completed.json'] or p.suffix=='.yaml')}
    sources={Path(__file__).resolve(),Path(path).resolve(),ROOT/cfg['original_baseline']/'comparison.csv'}
    for b in cfg['bands']:
        sources.add(folder/b.lower()/'selection.json');sources.add(folder/b.lower()/'selected_config.yaml')
        sources.add(h.shared.band_path(h.SHARED_ROOT/'results/aim1',manifest['shared_config'],b)/'aim1_fhnn_summary.csv')
    inputs={'config':cfg,'sweep_manifest_sha256':h.sha256(folder/'manifest.json'),'protected_training_sha256':protected,
            'source_sha256':{str(p.relative_to(ROOT)):h.sha256(p) for p in sources},'selected':selected,
            'scope':'Follow-up on previously viewed partitions. Test scores do not alter model selection.'}
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock,threadpool_limits(limits=1):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'manifest.json').exists():
            if json.loads((out/'manifest.json').read_text())!=inputs:raise ValueError('Final evaluation inputs changed')
        else:files.atomic_json(out/'manifest.json',inputs)
        (out/'selection_frozen_before_test.json').write_text(json.dumps(selected,indent=2)+'\n')
        all_graph=[];all_pair=[];checks=[];nparams={}
        for band in cfg['bands']:
            base=copy.deepcopy(manifest['base_config']);h.initialize(base,0)
            adj,man,spl,graphs=h.load_graphs(base,manifest['shared_config'],band)
            for fold in manifest['sweep']['folds']:
                final=out/band.lower()/f'fold{fold}'
                if files.complete(final):
                    all_graph+=pd.read_csv(final/'per_graph.csv').to_dict('records')
                    all_pair+=pd.read_csv(final/'per_pair.csv').to_dict('records')
                    record=json.loads((final/'checks.json').read_text());checks+=record['checks']
                    for m,v in record['n_parameters'].items():nparams[band,m]=v
                    print(f'SKIP {band} fold {fold}',flush=True);continue
                partial=final.with_name(final.name+'.partial')
                if partial.exists():__import__('shutil').rmtree(partial)
                partial.mkdir(parents=True)
                fg=h.shared.fold_graphs(man,spl,fold);refs=h.reference.score_references(adj,man,fg,manifest['shared_config']['edges'])
                scored={row:dict(refs[row]) for row in fg.test};records=[];params={}
                for role,cid in [('hgcn_baseline','cfg000'),('hgcn_tuned',selected[band]['winner']['candidate'])]:
                    job=sweep.job_dir(folder,band,'full',cid,fold);saved=sweep.completed(job)
                    current=yaml.safe_load(job.with_suffix('.yaml').read_text())
                    h.initialize(current,current['study']['seeds'][0]);model=h.HGCNModel(current,90)
                    model.load_state_dict(torch.load(job/'checkpoint.pt',map_location='cpu',weights_only=True));model.eval()
                    val,_=h.evaluate(model,h.make_loss(current['training']['loss'],current['training']['margin']),[graphs[i] for i in fg.val],'val_pos','val_neg')
                    for m in ['roc_auc','ap','loss']:np.testing.assert_allclose(val[m],saved['validation'][m],rtol=0,atol=1e-10)
                    params[role]=sum(p.numel() for p in model.parameters() if p.requires_grad);nparams[band,role]=params[role]
                    records.append(dict(band=band,fold=fold,method=role,candidate=cid,validation_reproduced=True,checkpoint_sha256=h.sha256(job/'checkpoint.pt')))
                    for row in fg.test:
                        g=graphs[row]
                        with torch.no_grad():z=model.encode(g['features'],g['adj_train_norm']);pos=model.decode(z,g['test_pos']).numpy();neg=model.decode(z,g['test_neg']).numpy()
                        scored[row][role]=(pos,neg)
                local_graph=[];local_pair=[]
                for row,methods in scored.items():
                    g=graphs[row]
                    for method,(positive,negative) in methods.items():
                        auc,ap=h.reference.graph_metrics(positive,negative)
                        local_graph.append(dict(band=band,seed=0,fold=fold,row=row,method=method,subject_key=man.loc[row,'subject_key'],cohort=man.loc[row,'cohort'],site=man.loc[row,'site'],roc_auc=auc,ap=ap))
                        for truth,pairs,scores in [(1,g['test_pos'].numpy(),positive),(0,g['test_neg'].numpy(),negative)]:
                            local_pair += [dict(band=band,fold=fold,row=row,method=method,i=int(i),j=int(j),label=truth,score=float(score)) for (i,j),score in zip(pairs,scores)]
                pd.DataFrame(local_graph).to_csv(partial/'per_graph.csv',index=False);pd.DataFrame(local_pair).to_csv(partial/'per_pair.csv',index=False)
                files.atomic_json(partial/'checks.json',{'checks':records,'n_parameters':params});files.commit(partial,final)
                all_graph+=local_graph;all_pair+=local_pair;checks+=records;print(f'DONE {band} test fold {fold}',flush=True)
        table=pd.DataFrame(all_graph);pairs=pd.DataFrame(all_pair)
        table.to_csv(out/'per_graph.csv',index=False);pairs.to_csv(out/'per_pair.csv',index=False)
        for (band,row),g in pairs.groupby(['band','row']):
            target=None
            for method,p in g.groupby('method'):
                q=p[['i','j','label']].sort_values(['label','i','j']).to_numpy()
                if target is None:target=q
                else:np.testing.assert_array_equal(q,target)
        summary,differences=summarize(table,man,nparams,cfg['bootstrap_samples'],cfg['bootstrap_seed'])
        summary.to_csv(out/'summary.csv',index=False);differences.to_csv(out/'paired_differences.csv',index=False)
        table.groupby(['band','method','fold'])[['roc_auc','ap']].mean().reset_index().to_csv(out/'per_fold.csv',index=False)
        comp=[summary.assign(source='current_selected_checkpoint_evaluation')];alignment=[]
        for band in cfg['bands']:
            old=pd.read_csv(h.shared.band_path(h.SHARED_ROOT/'results/aim1',manifest['shared_config'],band)/'aim1_fhnn_summary.csv')
            now=summary[summary.band.eq(band)&summary.method.isin(['template','CN','AA'])]
            merged=now.merge(old,on=['method','subset'],suffixes=('_new','_old'),validate='one_to_one')
            match=len(merged)==21 and all(np.allclose(merged[f'{m}_new'],merged[f'{m}_old'],rtol=0,atol=1e-10) for m in ['roc_auc','ap'])
            if not match:raise ValueError('FHNN archive reference scores differ; do not combine incomparable results')
            comp.append(old[old.method.isin(['fhnn_cfg00','fhnn_tuned'])].assign(band=band,source='Yash archived FHNN report'))
            original=pd.read_csv(ROOT/cfg['original_baseline']/'comparison.csv')
            original=original[original.band.eq(band)&original.method.eq('hgcn')]
            matched=summary[summary.band.eq(band)&summary.method.eq('hgcn_baseline')].merge(original,on='subset',suffixes=('_now','_original'))
            exact=len(matched)==7 and all(np.allclose(matched[f'{m}_now'],matched[f'{m}_original'],rtol=0,atol=1e-10) for m in ['roc_auc','ap'])
            alignment.append(dict(band=band,shared_reference_scores_match=True,original_hgcn_baseline_matches=exact))
        comparison=pd.concat(comp,ignore_index=True);comparison.to_csv(out/'comparison.csv',index=False)
        for p,sha in protected.items():
            if h.sha256(ROOT/p)!=sha:raise ValueError('A protected training artifact changed')
        sweep.verify_sources(manifest);files.atomic_json(out/'checks.json',{'models':checks,'alignment':alignment,'protected_training_files':len(protected),'training_unchanged':True,'same_test_pairs':True,'n_graph_rows':len(table),'test_evaluated':True})
        report(cfg,out,summary,differences,comparison,checks)
        files.atomic_json(out/'status.json',{'state':'complete','test_evaluated':True,'updated_at':time.time(),'n_scored_models':20})
        print(summary[summary.subset.eq('VCI')][['band','method','roc_auc','ap']].to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['run','status']);p.add_argument('--config',type=Path,default=DEFAULT)
    args=p.parse_args();cfg=yaml.safe_load(args.config.read_text());out=ROOT/cfg['output_root']
    if args.command=='status':
        f=out/'status.json';print(f.read_text() if f.exists() else 'Not started.');return
    run(args.config)


if __name__=='__main__':main()
