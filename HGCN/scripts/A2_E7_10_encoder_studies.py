"""Sequential, restartable Aim 2 encoder studies E7-E10.

Keep all original runners, shared inputs, and Aim 1 sweep artifacts unchanged.
Each outer test patient is excluded from encoder training and model selection.
"""
from __future__ import annotations
import argparse
import copy
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import yaml

import A1_01_link_prediction as hgcn
import A2_00_moca_baseline as pilot
import A2_E1_4_classifier_comparison as prior
from utils.data_utils import process

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent
NAMES = {'E7': 'A2_E7_graph_construction', 'E8': 'A2_E8_embedding_dimensions',
         'E9': 'A2_E9_supervised_fine_tuning', 'E10': 'A2_E10_contrastive_pretraining'}


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def complete(folder):
    marker = folder / 'complete.json'
    if not marker.exists():
        return False
    record = json.loads(marker.read_text())
    for rel, expected in record['sha256'].items():
        if digest(folder / rel) != expected:
            raise ValueError(f'Damaged completed artifact: {folder.name}/{rel}')
    return True


def commit(partial, final):
    files = {str(p.relative_to(partial)): digest(p) for p in sorted(partial.rglob('*')) if p.is_file()}
    atomic_json(partial / 'complete.json', {'sha256': files})
    if final.exists():
        raise ValueError('Refusing to replace a completed job')
    partial.rename(final)


def top_graph(P, k, weighted=False):
    P = np.asarray(P, dtype=float)
    if P.shape != (90, 90) or not np.isfinite(P).all() or not np.allclose(P, P.T):
        raise ValueError('Expected finite, symmetric 90-region PLV matrix')
    if np.any(P < 0) or not 1 <= k <= 4005:
        raise ValueError('Invalid PLV values or retained edge count')
    iu = np.triu_indices(90, 1)
    keep = np.argsort(-P[iu], kind='stable')[:k]
    a = np.zeros_like(P)
    a[iu[0][keep], iu[1][keep]] = P[iu][keep] if weighted else 1
    a += a.T
    if np.count_nonzero(np.triu(a, 1)) != k:
        raise ValueError('Retained weights must be positive')
    return a


def normalized_input(a):
    adj, x = process(sp.csr_matrix(a), np.eye(90), 1, 1)
    return x.to(torch.float64), adj.to(torch.float64).coalesce()


def graph_inputs(full, common):
    graphs = []
    for row, a in enumerate(full):
        support = (a > 0).astype(np.uint8)
        es = hgcn.shared.split_edges(support, row, **{k:common['edges'][k] for k in ('val_prop','test_prop','split_seed')})
        visible = np.zeros_like(a)
        i, j = es.train_pos.T
        visible[i, j] = a[i, j]
        visible += visible.T
        hidden = np.vstack([es.val_pos, es.test_pos])
        assert not visible[hidden[:, 0], hidden[:, 1]].any()
        features, norm = normalized_input(visible)
        g = {'row': row, 'features': features, 'adj_train_norm': norm}
        for key in ('train_pos','val_pos','val_neg','test_pos','test_neg','train_eval_neg','neg_pool'):
            g[key] = torch.as_tensor(getattr(es, key), dtype=torch.long)
        graphs.append(g)
    return graphs


def block_input(inputs):
    """Disconnected graph batch. Node features preserve the same 90 AAL identities."""
    if not inputs:
        raise ValueError('Empty graph batch')
    indices, values = [], []
    for i, (_, a) in enumerate(inputs):
        a = a.coalesce()
        indices.append(a.indices() + 90 * i)
        values.append(a.values())
    size = 90 * len(inputs)
    a = torch.sparse_coo_tensor(torch.cat(indices, dim=1), torch.cat(values), (size, size)).coalesce()
    return torch.cat([x for x, _ in inputs]), a


def batch_encode(model, inputs):
    x, a = block_input(inputs)
    return model.encode(x, a).reshape(len(inputs), 90, -1)


def geometry(z):
    """Curvature -1 geometry for any positive intrinsic dimension."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 3 or z.shape[1] != 90 or z.shape[-1] < 2 or not np.isfinite(z).all():
        raise ValueError('Invalid embedding shape or coordinates')
    error = float(np.max(np.abs(-z[..., 0] ** 2 + (z[..., 1:] ** 2).sum(-1) + 1)))
    if error > 1e-3 or np.any(z[..., 0] <= 0):
        raise ValueError('Invalid upper-sheet hyperboloid coordinates')
    r = np.arccosh(np.maximum(z[..., 0], 1))
    norm = np.linalg.norm(z[..., 1:], axis=-1)
    scale = np.divide(r, norm, out=np.zeros_like(r), where=norm > 0)
    tangent = (z[..., 1:] * scale[..., None]).reshape(len(z), -1)
    assert np.allclose(np.linalg.norm(tangent.reshape(z.shape[0], 90, -1), axis=-1), r)
    return {'radii': r, 'tangent': tangent}, error


def subject_partitions(man, splits, people, fold):
    fg = hgcn.shared.fold_graphs(man, splits, fold)
    keys = lambda rows: set(man.loc[man.row.isin(rows), 'subject_key'])
    outer = set(people.loc[people.fold.eq(fold), 'subject_key'])
    if outer & (keys(fg.train) | keys(fg.val)):
        raise ValueError('Outer evaluation patient entered encoder fitting or selection')
    train = np.flatnonzero(people.fold.to_numpy() != fold)
    test = np.flatnonzero(people.fold.to_numpy() == fold)
    assert not set(people.iloc[train].subject_key) & outer
    return fg, train, test


def variants(experiment):
    if experiment == 'E7':
        return [dict(id='binary05', k=200, weighted=False, dim=2, reuse=True),
                dict(id='weighted05', k=200, weighted=True, dim=2),
                dict(id='binary10', k=400, weighted=False, dim=2),
                dict(id='binary20', k=801, weighted=False, dim=2)]
    if experiment == 'E8':
        return [dict(id=f'dim{d}', k=200, weighted=False, dim=d, reuse=d == 2) for d in (2,4,8)]
    if experiment == 'E9':
        return [dict(id=s, k=200, weighted=False, dim=2) for s in ('frozen','fine_tuned_last','scratch')]
    if experiment == 'E10':
        return [dict(id=s, k=200, weighted=False, dim=2, reuse=s == 'link_prediction')
                for s in ('link_prediction','contrastive','random_frozen')]
    raise ValueError('Unknown experiment')


def read_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg['experiment'] not in NAMES or cfg['seed'] != 0 or cfg['threads'] != 1:
        raise ValueError('Use a declared experiment, seed zero, and one thread')
    if cfg['bands'] != ['Alpha','Theta'] or cfg['folds'] != [1,2,3,4,5]:
        raise ValueError('Keep both bands and all five patient folds')
    if cfg['n_permutations'] != 0 or cfg['bootstrap_samples'] != 2000:
        raise ValueError('This runner provides exploratory observed comparisons with 2000 bootstrap draws')
    out = (ROOT / cfg['output_root']).resolve()
    if not out.is_relative_to(HERE / 'results'):
        raise ValueError('Outputs must remain under ignored HGCN/results')
    enc, common = hgcn.read_config(ROOT / cfg['encoder_config'])
    pc, _, _ = pilot.read_config(ROOT / cfg['population_config'])
    return cfg, enc, common, pc, out


def prepare(cfg, common, pc):
    # Reuse the earlier audited population and verify its complete provenance chain.
    old_cfg, _ = prior.read_config(ROOT / cfg['audited_features_config'])
    people, _, files = prior.load_inputs(old_cfg)
    people = people.rename(columns={'true_impaired': 'impaired'})
    _, man, splits = hgcn.shared.load_dataset(common, 'Alpha')
    independent = pilot.population(pc, man, splits)
    pd.testing.assert_frame_equal(people[['subject_key','site','fold','row','impaired']],
                                  independent[['subject_key','site','fold','row','impaired']])
    arrays = {}
    for band in cfg['bands']:
        p = ROOT / f'VCI_FHNN/data/interim/plv_{band.lower()}.npy'
        raw = np.load(p)
        baseline, _, _ = hgcn.shared.load_dataset(common, band)
        rebuilt = np.asarray([top_graph(x,200) for x in raw])
        if not np.array_equal(rebuilt, baseline):
            raise ValueError('Rebuilt 5% graph differs from shared baseline')
        arrays[band] = raw
        files += [p, hgcn.shared.INTERIM / f'adj_top5_{band.lower()}.npy']
    for fold in cfg['folds']:
        subject_partitions(man, splits, people, fold)
    files += [Path(hgcn.__file__),Path(pilot.__file__),Path(prior.__file__),Path(__file__),
              ROOT/cfg['encoder_config'],ROOT/cfg['population_config'],ROOT/cfg['audited_features_config']]
    files += list(hgcn.UPSTREAM_ROOT.rglob('*.py'))
    files += [ROOT/'VCI_FHNN/src/fhnn_data.py', ROOT/'VCI_FHNN/scripts/aim1_train_fold.py',
              ROOT/'VCI_FHNN/scripts/aim2_embed.py',ROOT/'VCI_FHNN/scripts/aim2_classify.py',ROOT/'uv.lock']
    files += list((HERE/'scripts').glob('A2_E[789]_*.py')) + list((HERE/'scripts').glob('A2_E10_*.py'))
    files += [HERE/'config'/f'{v}.yaml' for v in NAMES.values()]
    return people, man, splits, arrays, sorted(set(files))


def manifest(cfg, files):
    return {'schema':1,'config':cfg,'variants':variants(cfg['experiment']),
            'sha256':{str(p.relative_to(ROOT)):digest(p) for p in files},
            'versions':{p:importlib.metadata.version(p) for p in ('torch','numpy','pandas','scipy','scikit-learn','pyyaml','joblib')},
            'scope':'Exploratory outer-fold patient predictions. No permutation significance test.',
            'selection':'All variants and fixed classifier settings declared before new outer results. No outer-score winner promotion.'}


def base_checkpoint(cfg, band, fold):
    return ROOT / cfg['source_run'] / band.lower() / 'seed0' / f'fold{fold}' / 'checkpoint.pt'


def optimizer(model, lr, weight_decay):
    return hgcn.RiemannianAdam([p for p in model.parameters() if p.requires_grad],
                              lr=lr, weight_decay=weight_decay, stabilize=10)


def encode_people(model, inputs):
    model.eval()
    with torch.no_grad():
        return np.concatenate([batch_encode(model,inputs[i:i+32]).numpy() for i in range(0,len(inputs),32)])


def perturb(a, rng, rate):
    iu = np.triu_indices(90, 1)
    edges = np.flatnonzero(a[iu] > 0)
    drop = rng.choice(edges, int(len(edges)*rate), replace=False)
    result = a.copy()
    result[iu[0][drop],iu[1][drop]] = 0
    result[iu[1][drop],iu[0][drop]] = 0
    return result


def contrastive_loss(a, b, temperature):
    if len(a) < 2 or a.shape != b.shape or temperature <= 0:
        raise ValueError('Contrastive loss needs matching batches and at least two patients')
    z = F.normalize(torch.cat([a,b]), dim=1)
    logits = z @ z.T / temperature
    logits = logits.masked_fill(torch.eye(len(z),dtype=torch.bool), -torch.inf)
    targets = (torch.arange(len(z)) + len(a)) % len(z)
    return F.cross_entropy(logits,targets)


def contrastive_train(cfg, enc, full, graphs, man, fg, out):
    hgcn.initialize(enc,cfg['seed'])
    model=hgcn.HGCNModel(enc,90)
    dim=90*enc['model']['intrinsic_dim']
    projection=torch.nn.Sequential(torch.nn.Linear(dim,64),torch.nn.ReLU(),torch.nn.Linear(64,32))
    both=torch.nn.ModuleList([model,projection])
    opt=optimizer(both,cfg['contrastive']['learning_rate'],cfg['contrastive']['weight_decay'])
    lookup=man.set_index('row',drop=False).loc[fg.train].groupby('subject_key',sort=True).row.apply(list)
    rows_by_patient=lookup.tolist()
    history=[]
    for epoch in range(1,cfg['contrastive']['epochs']+1):
        rng=np.random.default_rng([cfg['seed'],epoch])
        selected=[int(rng.choice(rows)) for rows in rows_by_patient]
        rng.shuffle(selected)
        batches=np.array_split(selected,max(1,int(np.ceil(len(selected)/cfg['contrastive']['batch_size']))))
        losses=[]
        model.train(); projection.train()
        for batch in batches:
            if len(batch)<2: raise ValueError('Contrastive singleton batch')
            # Same visible training support as LP. Hidden LP edges never enter these views.
            views=[[],[]]
            for row in batch:
                visible=np.zeros_like(full[row]); i,j=graphs[row]['train_pos'].numpy().T
                visible[i,j]=full[row,i,j]; visible+=visible.T
                for v in views: v.append(normalized_input(perturb(visible,rng,cfg['contrastive']['edge_drop'])))
            opt.zero_grad()
            zs=[]
            for v in views:
                z=batch_encode(model,v)
                tangent=model.encoder.manifold.logmap0(z.reshape(-1,z.shape[-1]),model.c)
                zs.append(projection(tangent[:,1:].reshape(len(batch),-1)))
            loss=contrastive_loss(*zs,cfg['contrastive']['temperature'])
            if not torch.isfinite(loss): raise FloatingPointError('Non-finite contrastive loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(both.parameters(),1.0,error_if_nonfinite=True); opt.step()
            losses.append(float(loss.detach()))
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses))})
        if epoch==1 or epoch%25==0: print(f"contrastive epoch {epoch}/{cfg['contrastive']['epochs']} loss {history[-1]['train_loss']:.4f}",flush=True)
    out.mkdir(parents=True)
    torch.save(model.state_dict(),out/'checkpoint.pt'); torch.save(projection.state_dict(),out/'projection.pt')
    pd.DataFrame(history).to_csv(out/'history.csv',index=False)
    return model,{'epochs_run':epoch,'selection':'Fixed epoch budget, no label or outer-test selection',
                  'unique_training_patients':len(rows_by_patient),'training_rows':fg.train,'validation_rows':[]}


def classifier_fit(X,y,train,test,kind,seed):
    if kind=='hgb':
        model=HistGradientBoostingClassifier(max_depth=2,learning_rate=0.05,max_iter=200,
                min_samples_leaf=5,l2_regularization=1.0,early_stopping=False,class_weight='balanced',random_state=seed)
    else:
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,class_weight='balanced',max_iter=5000,random_state=seed))
    model.fit(X[train],y[train])
    score=model.predict_proba(X[test])[:,1]
    return model,score


def neural_fit(cfg,enc,pretrained,inputs,y,train,test,kind,out):
    """Fixed epochs. Only the outer-training labels enter optimization or scaling."""
    hgcn.initialize(enc,cfg['seed'])
    model=hgcn.HGCNModel(enc,90)
    if kind!='scratch': model.load_state_dict(pretrained)
    for p in model.parameters(): p.requires_grad=False
    if kind=='fine_tuned_last':
        for p in model.encoder.layers[-1].parameters(): p.requires_grad=True
    elif kind=='scratch':
        for p in model.encoder.parameters(): p.requires_grad=True
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.eval() # Fixed dropout-free supervised comparison for all three arms.
    with torch.no_grad():
        initial=batch_encode(model,[inputs[i] for i in train])
        initial=torch.acosh(initial[...,0].clamp_min(1+1e-7))
        mean=initial.mean(0); sd=initial.std(0,unbiased=False).clamp_min(1e-6)
    torch.manual_seed(cfg['seed']+100)
    head=torch.nn.Linear(90,1)
    groups=[{'params':head.parameters(),'lr':cfg['supervised']['head_lr']}]
    params=[p for p in model.parameters() if p.requires_grad]
    if params: groups.append({'params':params,'lr':cfg['supervised']['encoder_lr']})
    opt=hgcn.RiemannianAdam(groups,weight_decay=cfg['supervised']['weight_decay'],stabilize=10)
    target=torch.as_tensor(y[train],dtype=torch.float64)
    counts=np.bincount(y[train],minlength=2)
    weights=torch.as_tensor(len(train)/(2*counts[y[train]]),dtype=torch.float64)
    history=[]
    for epoch in range(1,cfg['supervised']['epochs']+1):
        opt.zero_grad()
        r=initial if kind=='frozen' else torch.acosh(batch_encode(model,[inputs[i] for i in train])[...,0].clamp_min(1+1e-7))
        logits=head((r-mean)/sd).ravel()
        loss=(F.binary_cross_entropy_with_logits(logits,target,reduction='none')*weights).mean()
        if not torch.isfinite(loss): raise FloatingPointError('Non-finite supervised loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(head.parameters())+params,1.,error_if_nonfinite=True)
        opt.step(); history.append({'epoch':epoch,'train_loss':float(loss.detach())})
    model.eval()
    with torch.no_grad():
        z=batch_encode(model,[inputs[i] for i in test])
        radii=torch.acosh(z[...,0].clamp_min(1+1e-7))
        score=torch.sigmoid(head((radii-mean)/sd).ravel()).numpy()
    changed=[k for k,v in model.state_dict().items() if not torch.equal(v,before[k])]
    if kind=='frozen' and changed: raise ValueError('Frozen encoder changed')
    if kind=='fine_tuned_last' and any(not k.startswith(f'encoder.layers.{len(model.encoder.layers)-1}.') for k in changed):
        raise ValueError('Fine-tuning changed an earlier layer')
    if kind!='frozen' and not changed: raise ValueError('No encoder parameters changed')
    geometry(z.numpy())
    out.mkdir(parents=True)
    torch.save({'encoder':model.state_dict(),'head':head.state_dict(),'mean':mean,'sd':sd},out/'checkpoint.pt')
    pd.DataFrame(history).to_csv(out/'history.csv',index=False)
    return score,{'epochs_run':epoch,'updated_encoder_parameters':changed,'classification_training_indices':train.tolist(),
                  'readout':'90 ordered regional radii, standardized on outer-training patients before supervised updates',
                  'selection':'Fixed epochs, no outer or inner label-based tuning'}


def run_job(cfg,enc,common,people,man,splits,full,graphs,variant,band,fold,out):
    name=f"{band.lower()}/{variant['id']}/fold{fold}"
    final=out/name
    if complete(final):
        print('SKIP '+name,flush=True); return
    partial=final.with_name(final.name+'.partial')
    if partial.exists(): shutil.rmtree(partial)
    partial.mkdir(parents=True)
    fg,train,test=subject_partitions(man,splits,people,fold)
    current=copy.deepcopy(enc); current['model']['intrinsic_dim']=variant['dim']
    hgcn.initialize(current,cfg['seed'])
    inputs=[normalized_input(full[row]) for row in people.row]
    start=time.perf_counter(); print('START '+name,flush=True)
    experiment=cfg['experiment']; results=[]
    if experiment=='E9':
        checkpoint=torch.load(base_checkpoint(cfg,band,fold),map_location='cpu',weights_only=True)
        score,meta=neural_fit(cfg,current,checkpoint,inputs,people.impaired.to_numpy(),train,test,variant['id'],partial/'model')
        meta.update(training_rows=fg.train if variant['id']!='scratch' else [],
                    validation_rows=fg.val if variant['id']!='scratch' else [])
        results.append(('neural_radii',score))
    else:
        model=hgcn.HGCNModel(current,90)
        if variant.get('reuse'):
            original=base_checkpoint(cfg,band,fold)
            model.load_state_dict(torch.load(original,map_location='cpu',weights_only=True))
            (partial/'model').mkdir(); shutil.copy2(original,partial/'model/checkpoint.pt')
            meta={'source_checkpoint':str(original.relative_to(ROOT)),'source_sha256':digest(original),
                  'training_rows':fg.train,'validation_rows':fg.val,'reused_baseline':True}
        elif experiment=='E10' and variant['id']=='contrastive':
            model,meta=contrastive_train(cfg,current,full,graphs,man,fg,partial/'model')
        elif experiment=='E10' and variant['id']=='random_frozen':
            # Same seed/model creation count as pretraining initialization.
            hgcn.initialize(current,cfg['seed']); model=hgcn.HGCNModel(current,90)
            (partial/'model').mkdir(); torch.save(model.state_dict(),partial/'model/checkpoint.pt')
            meta={'training_rows':[],'validation_rows':[],'selection':'Seed-zero random encoder, no pretraining'}
        else:
            meta=hgcn.train_fold(current,common,graphs,man,splits,band,fold,cfg['seed'],partial/'model')
            model.load_state_dict(torch.load(partial/'model/checkpoint.pt',map_location='cpu',weights_only=True))
            meta.update(training_rows=fg.train,validation_rows=fg.val)
        z=encode_people(model,inputs); features,error=geometry(z)
        # Independent inverse-map check for generalized embedding dimensions.
        with torch.no_grad():
            direct=model.encoder.manifold.logmap0(torch.from_numpy(z.reshape(-1,z.shape[-1])),model.c).numpy()
        np.testing.assert_allclose(features['tangent'],direct[:,1:].reshape(len(people),-1),rtol=1e-7,atol=1e-8)
        if variant.get('reuse'):
            with np.load(ROOT/cfg['feature_run']/band.lower()/'features.npz') as cached:
                np.testing.assert_allclose(z,cached['Z'][fold-1],rtol=0,atol=1e-10)
        np.savez_compressed(partial/'features.npz',Z=z,**features)
        meta['constraint_max_error']=error
        meta['representation_std_mean']=float(np.std(features['tangent'],axis=0).mean())
        for kind in cfg['classifiers']:
            fitted,score=classifier_fit(features['radii'],people.impaired.to_numpy(),train,test,kind,cfg['seed'])
            joblib.dump(fitted,partial/f'classifier_{kind}.joblib')
            results.append((kind,score))
    records=[]
    for kind,score in results:
        for i,s in zip(test,score):
            records.append({'patient_index':int(i),'subject_key':people.iloc[i].subject_key,'site':people.iloc[i].site,
                            'fold':fold,'true_impaired':int(people.iloc[i].impaired),'band':band,
                            'variant':variant['id'],'classifier':kind,'score':float(s),'prediction':int(s>0.5)})
    pd.DataFrame(records).to_csv(partial/'predictions.csv',index=False)
    (partial/'encoder_config.yaml').write_text(yaml.safe_dump(current,sort_keys=False))
    excluded=set(people.iloc[test].subject_key)
    seen=set(man.loc[man.row.isin(meta.get('training_rows',[])+meta.get('validation_rows',[])),'subject_key'])
    assert not excluded & seen
    meta.update(experiment=experiment,band=band,variant=variant,fold=fold,outer_test_indices=test.tolist(),
                classifier_train_indices=train.tolist(),encoder_outer_overlap=0,
                elapsed_seconds=time.perf_counter()-start,test_label_use='Scoring only; no fitting or selection',
                encoder_train_rows=meta.get('training_rows',fg.train if experiment=='E9' and variant['id']!='scratch' else []))
    atomic_json(partial/'audit.json',meta)
    commit(partial,final)
    print(f"DONE {name} ({meta['elapsed_seconds']:.1f}s)",flush=True)


def aggregate(cfg,people,out):
    expected=len(cfg['bands'])*len(variants(cfg['experiment']))*5
    jobs=list(out.glob('*/*/fold*/complete.json'))
    assert len(jobs)==expected,(len(jobs),expected)
    frames=[]
    for marker in jobs:
        assert complete(marker.parent)
        audit=json.loads((marker.parent/'audit.json').read_text())
        assert audit['encoder_outer_overlap']==0
        frames.append(pd.read_csv(marker.parent/'predictions.csv'))
    pred=pd.concat(frames,ignore_index=True)
    summaries=[]
    for (band,variant,kind),g in pred.groupby(['band','variant','classifier'],sort=True):
        g=g.sort_values('patient_index'); assert np.array_equal(g.patient_index.to_numpy(),np.arange(len(people)))
        assert np.array_equal(g.true_impaired,people.impaired) and np.array_equal(g.fold,people.fold)
        row={'experiment':cfg['experiment'],'band':band,'variant':variant,'classifier':kind,
             'primary_classifier':kind==('neural_radii' if cfg['experiment']=='E9' else 'hgb'),
             **prior.metrics(g.true_impaired.to_numpy(),g.prediction.to_numpy(),g.score.to_numpy(),g.fold.to_numpy(),
                             g.site.to_numpy(),cfg['bootstrap_samples'],cfg['seed'])}
        summaries.append(row)
    pred.to_csv(out/'predictions.csv',index=False)
    summary=pd.DataFrame(summaries); summary.to_csv(out/'summary.csv',index=False)
    # Paired, class-stratified patient bootstrap versus the predeclared within-experiment reference.
    reference=variants(cfg['experiment'])[0]['id']; deltas=[]
    for (band,kind),g in pred.groupby(['band','classifier']):
        ref=g[g.variant.eq(reference)].sort_values('patient_index')
        y=ref.true_impaired.to_numpy(); p0=ref.prediction.to_numpy()
        for variant in g.variant.unique():
            row=g[g.variant.eq(variant)].sort_values('patient_index'); p=row.prediction.to_numpy()
            d=[(p[y==c]==c).astype(float)-(p0[y==c]==c).astype(float) for c in (0,1)]
            rng=np.random.default_rng(cfg['seed']); boots=[]
            for _ in range(cfg['bootstrap_samples']): boots.append(sum(rng.choice(a,len(a)).mean() for a in d)/2)
            lo,hi=np.percentile(boots,[2.5,97.5]); deltas.append(dict(band=band,classifier=kind,variant=variant,reference=reference,
                              delta_balanced_accuracy=float(sum(a.mean() for a in d)/2),ci_lo=float(lo),ci_hi=float(hi)))
    pd.DataFrame(deltas).to_csv(out/'paired_differences.csv',index=False)
    return summary,pd.DataFrame(deltas)


def report(cfg,summary,deltas,out):
    experiment=cfg['experiment']; stem=NAMES[experiment]
    title={'E7':'Graph weights and density','E8':'Embedding dimensions','E9':'Supervised fine-tuning','E10':'Contrastive pretraining'}[experiment]
    explanation={
      'E7':['We compared binary 5% graphs, weighted 5% graphs, binary 10% graphs, and binary 20% graphs.',
            'The retained edge counts were 200, 200, 400, and 801. Weighted and binary 5% graphs used identical edge support.',
            'PLV weights changed message aggregation. Link-prediction targets remained binary edge presence.',
            'Each density defined its own link-prediction targets. Their validation scores are not a shared-pair Aim 1 comparison.'],
      'E8':['We compared 2, 4, and 8 intrinsic dimensions at fixed curvature -1.',
            'These models store 3, 5, and 9 coordinates per region. Every radii classifier still receives 90 features.',
            'Learned curvature and 16 dimensions remain untested.'],
      'E9':['We compared a frozen pretrained encoder, final-layer fine-tuning, and a small encoder trained from scratch.',
            'All arms used the same linear head on 90 ordered regional radii.',
            'Each arm fitted its initial feature scaler on outer-training patients. Dropout stayed disabled for this supervised comparison.',
            'Training used 100 fixed epochs. No outer labels selected settings or checkpoints.',
            'Only the final encoder layer could change in the fine-tuning arm. The scratch arm trained both encoder layers.',
            'We did not test an auxiliary link-prediction loss or supervised learning-rate search.'],
      'E10':['We compared link-prediction pretraining, contrastive pretraining, and a random frozen encoder.',
             'The downstream classifiers and graph inputs were identical across these three arms.',
             'Two views each removed 10% of visible training edges. Region identities and all 90 nodes remained unchanged.',
             'The contrastive head used ordered tangent coordinates, a 64-unit hidden layer, and 32 output coordinates.',
             'A symmetric contrastive loss matched views of the same graph. Its temperature was 0.2.',
             'Each epoch sampled one recording per training patient. Different visits of one patient never acted as negative pairs.',
             'Contrastive pretraining used 100 fixed epochs and no clinical labels. The projection head was discarded before classification.',
             'This adapts GraphCL ideas to HGCN. It is not a reproduction of GraphCL or PTGB.',
             'The no-pretraining control kept random features frozen. E9 separately tested supervised training from scratch.']}
    lines=[f'# {experiment}: {title}', '', '[Wiki home](index.md) | [Experiment plan](A2_E1_10_experiment_plan.md)', '',
           'Status: completed exploratory comparison.', f"Date: {datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M %Z')}.",'',
           '## What we tested','',*explanation[experiment],'',
           '## Evaluation','',
           'Both bands used the same 71 first-visit VCI patients: 42 normal and 29 impaired.',
           'The target was a one-month MoCA score below 26. The five outer patient folds stayed unchanged.',
           'Every outer evaluation patient stayed outside encoder training, encoder checkpoint selection, and classifier fitting.',
           'Link-prediction pretraining used the original baseline settings, including a 500-epoch maximum and validation-based early stopping.',
           'VCI and MCI training graphs followed the existing fold assignments. MCI supplied no cognitive labels.',
           'We reused the original two-dimensional baseline checkpoints where the comparison called for identical settings.',
           'Each classifier used a fixed threshold of 0.5. No classifier search used outer evaluation results.','']
    if experiment!='E9':
        lines+=['The primary classifier was the earlier shallow gradient-boosting model on 90 radii.',
                'A standardized logistic classifier with C = 1 provided a secondary comparison.',
                'The classifiers used fixed settings. They did not select an encoder variant.','']
    lines+=['## Results','',f'![Balanced accuracy by band]({stem}_results.png)','',
            '| Band | Variant | Classifier | Balanced accuracy | 95% interval | ROC-AUC | Macro-F1 | Sensitivity | Specificity |',
            '|---|---|---|---:|---|---:|---:|---:|---:|']
    for r in summary.to_dict('records'):
        lines.append(f"| {r['band']} | {r['variant']} | {r['classifier']} | {r['balanced_accuracy']:.1%} | {r['ba_ci_lo']:.1%}–{r['ba_ci_hi']:.1%} | {r['auc']:.3f} | {r['macro_f1']:.3f} | {r['sensitivity']:.1%} | {r['specificity']:.1%} |")
    lines+=['','## Paired changes','',
            'Differences use the first declared variant as the reference. Intervals resample the same patients in both arms.',
            'These intervals condition on saved predictions. They do not include all model-training uncertainty.','',
            '| Band | Variant | Classifier | BA change, percentage points | 95% interval |',
            '|---|---|---|---:|---|']
    for r in deltas.to_dict('records'):
        if r['variant']==r['reference']: continue
        lines.append(f"| {r['band']} | {r['variant']} | {r['classifier']} | {100*r['delta_balanced_accuracy']:+.1f} | [{100*r['ci_lo']:+.1f}, {100*r['ci_hi']:+.1f}] |")
    lines+=['','## Site results','', '| Band | Variant | Classifier | JHU BA | UTH BA |','|---|---|---|---:|---:|']
    for r in summary.to_dict('records'):
        lines.append(f"| {r['band']} | {r['variant']} | {r['classifier']} | {r['ba_JHU']:.1%} | {r['ba_UTH']:.1%} |")
    lines+=['','## Limits','',
            'All variants used one training seed. These comparisons do not establish reliable cognitive prediction or an optimal configuration.',
            'We previously inspected this population. New results remain exploratory and need independent replication.',
            'No permutation test ran for this expanded family. The largest observed score must not become a claim of confirmed improvement.',
            'Link-prediction pretraining stayed label-free. Inner classifier analysis, if added later, must account for the frozen encoder training scope.',
            'This experiment did not use the global Aim 1 sweep winner. Its settings could reflect the outer evaluation population.',
            'The active Aim 1 sweep and shared prepared inputs remained unchanged.','',
            '## Saved evidence','',f"Local outputs: `{cfg['output_root']}/`.",
            f"[Aggregate metrics](../results/encoder_studies/{experiment}/summary.csv), [paired differences](../results/encoder_studies/{experiment}/paired_differences.csv), and per-fold integrity records support this report.",
            'The manifest records code, input, configuration, dependency versions, and baseline-checkpoint fingerprints.',
            'Private patient features, labels, predictions, and model files remain outside Git.','']
    if experiment=='E10': lines+=['## Research references','',
       '[GraphCL](https://papers.neurips.cc/paper_files/paper/2020/hash/3fe230348e9a12c13120749e3f9fa4cd-Abstract.html) motivates augmented views and graph-level contrastive learning.',
       '[PTGB](https://proceedings.mlr.press/v209/yang23a.html) motivates label-free pretraining for brain-network tasks.','']
    text='\n'.join(lines)
    (out/'report.md').write_text(text)
    (HERE/'wiki'/f'{stem}_results.md').write_text(text)
    primary=summary[summary.primary_classifier]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,band in zip(axes,cfg['bands']):
        s=primary[primary.band.eq(band)].set_index('variant').loc[[v['id'] for v in variants(experiment)]]
        y=s.balanced_accuracy.to_numpy()*100; lo=s.ba_ci_lo.to_numpy()*100; hi=s.ba_ci_hi.to_numpy()*100
        ax.bar(np.arange(len(s)),y,color='#416ba8')
        ax.errorbar(np.arange(len(s)),y,yerr=np.array([y-lo,hi-y]),fmt='none',ecolor='black',capsize=4)
        ax.axhline(50,color='gray',ls='--',lw=1); ax.set_xticks(np.arange(len(s)),s.index,rotation=18,ha='right')
        ax.set_title(band); ax.set_ylim(0,100); ax.set_ylabel('Balanced accuracy (%)')
    fig.suptitle(f'{experiment}: {title} — exploratory, one seed')
    fig.tight_layout(); fig.savefig(HERE/'wiki'/f'{stem}_results.png',dpi=160); fig.savefig(out/'results.png',dpi=160); plt.close(fig)


def run(path,check=False):
    cfg,enc,common,pc,out=read_config(path)
    people,man,splits,arrays,files=prepare(cfg,common,pc)
    files.append(Path(path).resolve())
    current=manifest(cfg,files)
    if check:
        for band in cfg['bands']:
            full=np.asarray([top_graph(a,200,True) for a in arrays[band]])
            graphs=graph_inputs(full,common)
            print(f"CHECK {band}: {len(graphs)} weighted graphs, hidden-edge exclusion, 71 patients, five disjoint outer folds",flush=True)
        return
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as handle, threadpool_limits(limits=1):
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: os.nice(10)
        except OSError: pass
        if (out/'manifest.json').exists():
            if json.loads((out/'manifest.json').read_text()) != current: raise ValueError('Frozen experiment inputs changed; use a new output folder')
        else: atomic_json(out/'manifest.json',current)
        (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
        atomic_json(out/'status.json',{'state':'running','experiment':cfg['experiment'],'updated_at':time.time()})
        try:
            for band in cfg['bands']:
                for variant in variants(cfg['experiment']):
                    full=np.asarray([top_graph(a,variant['k'],variant['weighted']) for a in arrays[band]])
                    graphs=graph_inputs(full,common)
                    for fold in cfg['folds']:
                        atomic_json(out/'status.json',{'state':'running','experiment':cfg['experiment'],'band':band,'variant':variant['id'],
                                    'fold':fold,'completed_jobs':len(list(out.glob('*/*/fold*/complete.json'))),'updated_at':time.time()})
                        run_job(cfg,enc,common,people,man,splits,full,graphs,variant,band,fold,out)
            if manifest(cfg,files)!=current: raise ValueError('Inputs changed during the experiment')
            summary,deltas=aggregate(cfg,people,out)
            report(cfg,summary,deltas,out)
            atomic_json(out/'status.json',{'state':'complete','experiment':cfg['experiment'],
                        'completed_jobs':len(list(out.glob('*/*/fold*/complete.json'))),'updated_at':time.time(),
                        'report':f"HGCN/wiki/{NAMES[cfg['experiment']]}_results.md",'permutations':0})
            print(summary[['band','variant','classifier','balanced_accuracy','auc']].to_string(index=False),flush=True)
            print('REPORT SAVED '+str(HERE/'wiki'/f"{NAMES[cfg['experiment']]}_results.md"),flush=True)
        except BaseException as exc:
            atomic_json(out/'status.json',{'state':'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                        'error':str(exc),'experiment':cfg['experiment'],'updated_at':time.time()})
            raise


def main(experiment=None):
    parser=argparse.ArgumentParser(description=__doc__)
    if experiment is None: parser.add_argument('--experiment',choices=list(NAMES),required=True)
    parser.add_argument('command',choices=['run','check','status'])
    parser.add_argument('--config',type=Path)
    args=parser.parse_args(); experiment=experiment or args.experiment
    path=args.config or HERE/'config'/f'{NAMES[experiment]}.yaml'
    cfg=yaml.safe_load(path.read_text())
    if cfg['experiment']!=experiment: parser.error('Config experiment does not match runner')
    if args.command=='status':
        out=ROOT/cfg['output_root']; p=out/'status.json'
        print(p.read_text() if p.exists() else 'Not started.'); return
    if args.command=='run':
        out=(ROOT/cfg['output_root']).resolve()
        if not out.is_relative_to(HERE/'results'): parser.error('Outputs must stay under HGCN/results')
        out.mkdir(parents=True,exist_ok=True)
        class Tee:
            def __init__(self,stream,log): self.stream,self.log=stream,log
            def write(self,s): self.stream.write(s);self.log.write(s);self.log.flush()
            def flush(self): self.stream.flush();self.log.flush()
        with (out/'run.log').open('a',buffering=1) as log:
            with contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
                run(path)
    else: run(path,True)


if __name__=='__main__': main()
