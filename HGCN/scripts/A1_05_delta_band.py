"""Run the fixed Delta-band Aim 1 baseline with isolated inputs and saved folds."""
from __future__ import annotations
import argparse, contextlib, fcntl, hashlib, json, os, shutil, sys, time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits
import A1_01_link_prediction as core
import step0_build_dataset as prep

ROOT, HERE = core.ROOT, core.HGCN_ROOT
DEFAULT = HERE/'config/A1_05_delta_band.yaml'
STEM = 'A1_05_delta_band'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    with temp.open('w') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def sealed(folder):
    marker=folder/'complete.json'
    if not marker.exists():return False
    for name,expected in json.loads(marker.read_text()).items():
        if not (folder/name).is_file() or sha(folder/name)!=expected:raise ValueError(f'Damaged saved artifact: {folder.name}/{name}')
    return True


def seal(partial, final):
    atomic(partial/'complete.json',{p.name:sha(p) for p in partial.iterdir() if p.is_file()})
    final.parent.mkdir(parents=True,exist_ok=True);os.replace(partial,final)


def settings(path):
    cfg,common=core.read_config(path)
    base,_=core.read_config()
    expected=json.loads(json.dumps(base));expected['study']['bands']=['Delta'];expected['runtime']['output_root']=cfg['runtime']['output_root'];expected['delta']=cfg['delta']
    if cfg!=expected:raise ValueError('This experiment changes only the band and output/input locations from the common baseline')
    out=(ROOT/cfg['runtime']['output_root']).resolve()
    if not out.is_relative_to(HERE/'results'):raise ValueError('Keep outputs under ignored HGCN/results')
    return cfg,common,out


def prepare_inputs(cfg,common,out):
    source=ROOT/'VCI_FHNN/data/interim';raw=(ROOT/cfg['delta']['raw_root']).resolve();target=out/'inputs'
    meta=[source/x for x in ['manifest.csv','splits.csv','roi_labels.txt']]
    man=pd.read_csv(meta[0]);spl=pd.read_csv(meta[1]);labels=meta[2].read_text().splitlines()
    if len(man)!=257 or len(spl)!=185 or not np.array_equal(man.row,np.arange(257)):raise ValueError('Unexpected shared cohort')
    sources=meta+[raw/f for f in man.file]
    if not all(p.is_file() for p in sources):raise FileNotFoundError('Some intended recordings are unavailable')
    fingerprints={str(p.relative_to(ROOT)):sha(p) for p in sources}
    metadata={'band':'Delta','source_sha256':fingerprints,'top_k_edges':common['data']['top_k_edges']}
    if sealed(target):
        if json.loads((target/'sources.json').read_text())!=metadata:raise ValueError('Prepared Delta sources changed')
        return json.loads((target/'summary.json').read_text())
    partial=target.with_name('inputs.partial')
    if partial.exists():shutil.rmtree(partial)
    partial.mkdir(parents=True)
    P=[];A=[];thresholds=[];ranges=[];asym=[]
    for i,row in man.iterrows():
        x,names,edges=prep.load_band(raw/row.file,'Delta',prep.BAND_INDEX['Delta'])
        if names!=labels:raise ValueError('Delta region order differs from the shared atlas')
        x,err=prep.clean_matrix(x,90)
        if x.min()<0 or x.max()>1+1e-12:raise ValueError('Delta PLV lies outside [0,1]')
        P.append(x);A.append(prep.top_k_adjacency(x,common['data']['top_k_edges']));ranges.append(edges);asym.append(err)
        thresholds.append(float(np.sort(x[np.triu_indices(90,1)])[::-1][199]))
        if (i+1)%50==0 or i+1==len(man):print(f'PREPARE Delta {i+1}/{len(man)} recordings',flush=True)
    if any(v!=ranges[0] for v in ranges):raise ValueError('Delta frequency limits differ across recordings')
    np.save(partial/'plv_delta.npy',np.stack(P));np.save(partial/'adj_top5_delta.npy',np.stack(A))
    for p in meta:shutil.copy2(p,partial/p.name)
    pd.DataFrame({'row':man.row,'kth_weight':thresholds}).to_csv(partial/'thresholds_delta.csv',index=False)
    summary={'band':'Delta','band_edges_hz':ranges[0],'recordings':len(man),'patients':len(spl),'vci_recordings':int(man.cohort.eq('VCI').sum()),'vci_patients':int(spl.cohort.eq('VCI').sum()),'mci_recordings':int(man.cohort.eq('MCI').sum()),'retained_edges':200,'max_asymmetry_before_cleaning':max(asym),'metadata_copied_exactly':True}
    atomic(partial/'summary.json',summary);atomic(partial/'sources.json',metadata);seal(partial,target)
    return summary


def source_manifest(path,cfg,common,out):
    sources=[Path(__file__).resolve(),Path(path).resolve(),Path(core.__file__).resolve(),Path(prep.__file__).resolve(),HERE/'config/A1_01_link_prediction.yaml',ROOT/cfg['study']['shared_config'],ROOT/'uv.lock']
    sources += list(core.UPSTREAM_ROOT.rglob('*.py'))
    sources += [core.SHARED_ROOT/'src/fhnn_data.py',core.SHARED_ROOT/'scripts/aim1_train_fold.py',core.SHARED_ROOT/'scripts/aim1_eval.py']
    sources += [p for p in (out/'inputs').iterdir() if p.is_file()]
    return {'config':cfg,'shared_config':json.loads(json.dumps(common,default=str)),'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(sources))},'scope':'Fixed common baseline on Delta. No Delta hyperparameter selection or cognitive classification.'}


def evaluate(cfg,common,out,adj,man,spl,graphs):
    chosen=[json.loads((out/f'fold{k}'/'metrics.json').read_text()) for k in cfg['study']['folds']]
    atomic(out/'selected_checkpoints_before_test.json',chosen)
    table=[];pairs=[]
    for fold in cfg['study']['folds']:
        core.initialize(cfg,0);model=core.HGCNModel(cfg,90)
        model.load_state_dict(torch.load(out/f'fold{fold}'/'checkpoint.pt',map_location='cpu',weights_only=True));model.eval()
        fg=core.shared.fold_graphs(man,spl,fold)
        val,_=core.evaluate(model,core.make_loss(cfg['training']['loss'],cfg['training']['margin']),[graphs[i] for i in fg.val],'val_pos','val_neg')
        saved=chosen[fold-1]['validation']
        for m in ['roc_auc','ap','loss']:np.testing.assert_allclose(val[m],saved[m],rtol=0,atol=1e-10)
        refs=core.reference.score_references(adj,man,fg,common['edges']);emb=[]
        for row in fg.test:
            g=graphs[row]
            with torch.no_grad():
                z=model.encode(g['features'],g['adj_train_norm']);pos=model.decode(z,g['test_pos']).numpy();neg=model.decode(z,g['test_neg']).numpy()
            emb.append(z.numpy())
            for method,(positive,negative) in {'hgcn':(pos,neg),**refs[row]}.items():
                auc,ap=core.reference.graph_metrics(positive,negative)
                table.append(dict(band='Delta',seed=0,fold=fold,row=row,method=method,subject_key=man.loc[row,'subject_key'],cohort=man.loc[row,'cohort'],site=man.loc[row,'site'],roc_auc=auc,ap=ap))
                for y,edges,scores in [(1,g['test_pos'].numpy(),positive),(0,g['test_neg'].numpy(),negative)]:
                    pairs += [dict(band='Delta',seed=0,fold=fold,row=row,method=method,i=int(i),j=int(j),label=y,score=float(s)) for (i,j),s in zip(edges,scores)]
        np.savez_compressed(out/f'fold{fold}'/'test_embeddings.npz',rows=np.array(fg.test),embeddings=np.stack(emb))
        print(f'EVALUATED Delta fold {fold}',flush=True)
    df=pd.DataFrame(table);df.to_csv(out/'per_graph.csv',index=False);pd.DataFrame(pairs).to_csv(out/'per_pair.csv',index=False)
    summary,difference=core.summarize(df,man,cfg,chosen[0]['n_parameters'])
    summary.to_csv(out/'summary.csv',index=False);difference.to_csv(out/'paired_differences.csv',index=False)
    df.groupby(['band','method','fold'])[['roc_auc','ap']].mean().reset_index().to_csv(out/'per_fold.csv',index=False)
    return summary,difference


def report(cfg,out,summary,info):
    earlier=pd.read_csv(ROOT/cfg['delta']['baseline_results']/'summary.csv');old=earlier[earlier.method.eq('hgcn')&earlier.subset.eq('VCI')]
    comparison=pd.concat([old.assign(source='Earlier common baseline'),summary[summary.method.eq('hgcn')&summary.subset.eq('VCI')].assign(source='New Delta common baseline')],ignore_index=True)
    comparison.to_csv(out/'band_comparison.csv',index=False)
    lines=['# Aim 1: Delta-band baseline','', '[Wiki home](index.md)','', 'Status: completed five-fold Delta baseline test.',f"Date: {datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M %Z')}.",'',
      '## Question and fixed setup','', 'Can the same HGCN baseline predict hidden connections in Delta graphs?',f"The source files define Delta as {info['band_edges_hz'][0]:g}–{info['band_edges_hz'][1]:g} Hz.",
      'We reused the shared 257 recordings, 185 patients, region order, and five patient folds.', 'Each graph retained 200 binary connections. The edge-split rule reserved 10 validation and 20 test connections.',
      'Every method scored the same 20 test connections and 20 sampled non-edges for each Delta test recording.','',
      'The encoder used two intrinsic dimensions, three stored coordinates, hidden width 24, and seed zero.', 'Training used the original common-baseline settings, with at most 500 epochs and validation-based checkpoint selection.',
      'We selected all five checkpoints before test scoring. Delta did not receive a hyperparameter sweep.','',
      'Delta preparation used isolated local outputs. The shared Alpha and Theta inputs and patient assignments stayed unchanged.','',
      '## Delta test results','', '| Population | Method | Recordings | Patients | ROC-AUC | AP |','|---|---|---:|---:|---:|---:|']
    for r in summary[summary.subset.isin(['all','VCI','MCI'])].itertuples():lines.append(f'| {r.subset} | {r.method} | {r.n_graphs} | {r.n_subjects} | {r.roc_auc:.4f} | {r.ap:.4f} |')
    lines += ['', 'Scores average per-recording metrics. VCI is the primary evaluation population.', 'Template, common neighbors (CN), and Adamic-Adar (AA) provide simple reference methods.','',
      '## Common HGCN baseline across bands','', '| Band | VCI ROC-AUC | 95% patient interval | VCI AP |','|---|---:|---|---:|']
    for r in comparison.itertuples():lines.append(f'| {r.band} | {r.roc_auc:.4f} | [{r.roc_auc_subjectboot_ci_lo:.4f}, {r.roc_auc_subjectboot_ci_hi:.4f}] | {r.ap:.4f} |')
    lines += ['', 'This table compares the same common settings. Tuned Alpha and Theta scores belong to a separate comparison.', 'Patient assignments and edge-split rules match across bands. Retained connections and evaluated pairs depend on each band.',
      'A higher score across bands can reflect a different prediction task. It does not establish better cognitive information.','',
      '## Limits and evidence','', 'This is an exploratory one-seed frequency-band extension. Previously inspected patient partitions remain in use.',
      'Patient-bootstrap intervals condition on the saved fits. They do not include training-seed variability.', 'This experiment predicts graph edges. It does not test Delta cognitive classification.','',
      f"Local outputs: `{cfg['runtime']['output_root']}/`.", '[Aggregate metrics](../results/delta_band/summary.csv), [paired reference differences](../results/delta_band/paired_differences.csv), and [band comparison](../results/delta_band/band_comparison.csv) support this report.',
      'Patient-level inputs, predictions, and embeddings remain ignored by Git.','', '## Run or inspect','', '```bash','uv run python HGCN/scripts/A1_05_delta_band.py status','uv run python HGCN/scripts/A1_05_delta_band.py run','```','']
    text='\n'.join(lines);(out/'report.md').write_text(text);(HERE/'wiki'/f'{STEM}_results.md').write_text(text)


def run(path,check=False):
    cfg,common,out=settings(path);out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock,threadpool_limits(limits=1):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            info=prepare_inputs(cfg,common,out);core.shared.INTERIM=out/'inputs'
            frozen=source_manifest(path,cfg,common,out)
            marker=out/'manifest.json'
            if marker.exists() and json.loads(marker.read_text())!=frozen:raise ValueError('Frozen Delta experiment inputs changed')
            if not marker.exists():atomic(marker,frozen)
            core.initialize(cfg,0);core.check(cfg,common)
            if check:
                atomic(out/'status.json',{'state':'preflight_complete','completed_folds':0,'total_folds':5})
                print('Delta inputs, graph masks, geometry, and gradient check passed.',flush=True);return
            atomic(out/'status.json',{'state':'running','phase':'training','completed_folds':0,'total_folds':5})
            core.initialize(cfg,0);adj,man,spl,graphs=core.load_graphs(cfg,common,'Delta')
            for fold in cfg['study']['folds']:
                final=out/f'fold{fold}'
                if sealed(final):print(f'SKIP Delta fold {fold}',flush=True)
                else:
                    partial=out/f'fold{fold}.partial'
                    if partial.exists():shutil.rmtree(partial)
                    core.train_fold(cfg,common,graphs,man,spl,'Delta',fold,0,partial);seal(partial,final)
                atomic(out/'status.json',{'state':'running','phase':'training','completed_folds':fold,'total_folds':5})
            atomic(out/'status.json',{'state':'running','phase':'test_evaluation','completed_folds':5,'total_folds':5})
            summary,_=evaluate(cfg,common,out,adj,man,spl,graphs)
            if source_manifest(path,cfg,common,out)!=frozen:raise ValueError('Delta inputs changed during training')
            report(cfg,out,summary,info)
            atomic(out/'status.json',{'state':'complete','completed_folds':5,'total_folds':5,'test_evaluated':True,'updated_at':time.time()})
            print(summary[summary.subset.eq('VCI')][['method','roc_auc','ap']].to_string(index=False),flush=True)
        except BaseException as exc:
            atomic(out/'status.json',{'state':'failed','error':str(exc),'updated_at':time.time()});raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['run','check','status']);p.add_argument('--config',type=Path,default=DEFAULT);a=p.parse_args();_,_,out=settings(a.config)
    if a.command=='status':print((out/'status.json').read_text() if (out/'status.json').exists() else 'Not started.');return
    out.mkdir(parents=True,exist_ok=True)
    try:os.nice(10)
    except OSError:pass
    class Tee:
        def __init__(self,s,f):self.s,self.f=s,f
        def write(self,t):self.s.write(t);self.f.write(t);self.f.flush()
        def flush(self):self.s.flush();self.f.flush()
    with (out/'run.log').open('a',buffering=1) as log:
        with contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):run(a.config,a.command=='check')


if __name__=='__main__':main()
