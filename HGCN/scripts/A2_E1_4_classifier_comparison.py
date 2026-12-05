"""Explore Aim 2 experiments E1-E4 using frozen, fold-specific HGCN features.

Run from the repository root. Commands: check, run, start, status.
Keep patient-level outputs under ignored HGCN/results. No encoder is trained here.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score)
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import yaml

from _paths import recorded_path, provenance_paths, path_only_manifest_match

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent
DEFAULT_CONFIG = HERE / 'config/A2_E1_4_classifier_comparison.yaml'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def read_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    out = (ROOT / cfg['output_root']).resolve()
    if not out.is_relative_to(HERE / 'results'):
        raise ValueError('Outputs must stay under ignored HGCN/results')
    if cfg['threads'] != 1 or cfg['inner_folds'] != 3 or cfg['bootstrap_samples'] < 1:
        raise ValueError('Use one thread, three inner folds, and a positive bootstrap budget')
    if cfg['n_permutations'] != 0:
        raise ValueError('This exploratory runner does not implement permutation inference')
    return cfg, out


def specifications(cfg):
    """Freeze 24 procedures before examining new outer-test results."""
    specs = []
    for band in ('alpha', 'theta'):
        for family, model, features, tune in [
            ('reference', 'rf_reference', f'radii_{band}', False),
            ('E1', 'lr', f'radii_{band}', False),
            ('E1', 'slda', f'radii_{band}', False),
            ('E1', 'rf_small', f'radii_{band}', False),
            ('E2', 'rf_reference', f'radii_{band}', True),
            ('E4', 'lr', f'graph_{band}', False),
            ('E4', 'hgb', f'graph_{band}', False),
            ('E4', 'hgb', f'radii_{band}', False),
            ('E4', 'lr', f'hybrid_{band}', False),
            ('E4', 'hgb', f'hybrid_{band}', False),
            ('E4', 'pca_lr', f'edges_{band}', False),
        ]:
            specs.append(dict(id=f'{family}_{features}_{model}' + ('_threshold' if tune else ''),
                              family=family, model=model, features=features, tune_threshold=tune))
    for model in ('lr', 'slda'):
        specs.append(dict(id=f'E3_radii_ab_{model}', family='E3', model=model,
                          features='radii_ab', tune_threshold=False))
    assert len(specs) == 24 and len({s['id'] for s in specs}) == 24
    return specs


def estimator(model, cfg):
    seed = cfg['seed']
    if model in ('lr', 'pca_lr'):
        steps = [('scale', StandardScaler())]
        grid = {'model__C': cfg['logistic_C']}
        if model == 'pca_lr':
            steps.append(('pca', PCA(svd_solver='full')))
            grid['pca__n_components'] = cfg['pca_components']
        steps.append(('model', LogisticRegression(class_weight='balanced', max_iter=5000,
                                                  random_state=seed)))
        return Pipeline(steps), list(ParameterGrid(grid))
    if model == 'slda':
        return Pipeline([('scale', StandardScaler()),
                         ('model', LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto',
                                                              priors=[0.5, 0.5]))]), [{}]
    if model in ('rf_reference', 'rf_small'):
        est = RandomForestClassifier(n_estimators=cfg['forest_trees'], class_weight='balanced',
                                     random_state=seed, n_jobs=1)
        grid = (list(ParameterGrid({'max_depth': cfg['forest_depth'],
                                    'min_samples_leaf': cfg['forest_leaf']}))
                if model == 'rf_small' else [{}])
        return est, grid
    if model == 'hgb':
        return HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=200,
                    min_samples_leaf=5, l2_regularization=1.0, early_stopping=False,
                    class_weight='balanced', random_state=seed), [{}]
    raise ValueError(f'Unknown model: {model}')


def graph_features(P):
    """Match Yash's 184-feature construction, using each recording independently."""
    P = np.asarray(P, dtype=float)
    if P.ndim != 3 or P.shape[1:] != (90, 90):
        raise ValueError('Expected patient x 90 x 90 PLV matrices')
    if not np.isfinite(P).all() or P.min() < 0 or P.max() > 1 + 1e-6:
        raise ValueError('PLV values must be finite and between zero and one')
    if not np.allclose(P, P.transpose(0, 2, 1), atol=1e-6) or np.any(np.diagonal(P, axis1=1, axis2=2)):
        raise ValueError('PLV matrices must be symmetric with zero diagonal')
    iu = np.triu_indices(90, 1)
    rows = []
    for W in P:
        maximum = W.max()
        C = np.cbrt(W / maximum) if maximum > 0 else np.zeros_like(W)
        clustering = np.diag(C @ C @ C) / (89 * 88)
        length = np.divide(1., W, out=np.zeros_like(W), where=W > 0)
        distance = shortest_path(length, directed=False)
        efficiency = np.divide(1., distance[iu], out=np.zeros(4005), where=distance[iu] > 0).mean()
        edges = W[iu]
        rows.append(np.r_[W.sum(1) / 89, clustering, edges.mean(), edges.std(),
                          clustering.mean(), efficiency])
    result = np.stack(rows)
    if not np.isfinite(result).all() or result.shape[1] != 184:
        raise ValueError('Invalid weighted graph features')
    return result, P[:, iu[0], iu[1]]


def load_inputs(cfg):
    """Verify cached provenance, population order, encoder masks and raw data."""
    source = ROOT / cfg['feature_run']
    prov = json.loads((source / 'provenance.json').read_text())
    if prov['status'] != 'complete':
        raise ValueError('Cached feature run is incomplete')
    for rel, expected in prov['source_hashes'].items():
        if sha(recorded_path(rel, expected)) != expected:
            raise ValueError(f'Cached feature provenance mismatch: {rel}')
    spl = pd.read_csv(ROOT / 'VCI_FHNN/data/interim/splits.csv').set_index('subject_key')
    man = pd.read_csv(ROOT / 'VCI_FHNN/data/interim/manifest.csv').set_index('row')
    labels = pd.read_csv(ROOT / cfg['labels']).set_index('subject_key')
    if not spl.index.is_unique or not labels.index.is_unique:
        raise ValueError('Subject assignments and label rows must be unique')
    cache, people, all_features = {}, None, {k: {} for k in range(1, 6)}
    files = [source / 'provenance.json', ROOT / cfg['labels']]
    files += [recorded_path(rel, expected) for rel, expected in prov['source_hashes'].items()]
    for band in ('alpha', 'theta'):
        feature_path = source / band / 'features.npz'
        files.append(feature_path)
        with np.load(feature_path, allow_pickle=False) as z:
            cache[band] = {k: z[k] for k in z.files}
        z = cache[band]
        keys = z['subject_key']
        current = pd.DataFrame({k: z[k] for k in ('subject_key', 'row', 'site', 'fold')})
        current['true_impaired'] = labels.loc[keys, 'moca_1m'].lt(26).to_numpy(dtype=int)
        if people is not None and not current.equals(people):
            raise ValueError('Band populations, order or labels differ')
        people = current
        if len(keys) != cfg['expected_subjects'] or len(set(keys)) != len(keys):
            raise ValueError('Unexpected or duplicate patients')
        if np.bincount(current.true_impaired, minlength=2).tolist() != cfg['expected_class_counts']:
            raise ValueError('Unexpected class counts')
        if not labels.loc[keys, 'moca_1m'].between(0, 30).all():
            raise ValueError('Missing or invalid one-month MoCA score')
        eligible = set(spl.index[spl.in_aim2.eq(1)])
        if set(keys) != eligible or not np.array_equal(spl.loc[keys, 'fold'], z['fold']):
            raise ValueError('Cached folds do not match the eligible population')
        first = man.loc[z['row']]
        if (not np.array_equal(first.subject_key, keys) or not first.session.eq(1).all()
                or not first.cohort.eq('VCI').all() or not np.array_equal(first.site, z['site'])):
            raise ValueError('Cached features do not match first-visit VCI graphs')
        if not np.array_equal(spl.loc[keys, 'site'], z['site']):
            raise ValueError('Cached sites differ from split assignments')
        for k in range(1, 6):
            test = z['fold'] == k
            val = ~test & spl.loc[keys, f'val_for_fold_{k}'].to_numpy(dtype=bool)
            train = ~test & ~val
            if (not np.array_equal(train, z['in_encoder_train'][k-1])
                    or not np.array_equal(val, z['in_encoder_validation'][k-1])):
                raise ValueError('Encoder roles do not match shared patient assignments')
            if not np.isfinite(z['radii'][k-1]).all() or z['radii'][k-1].shape != (len(keys), 90):
                raise ValueError('Invalid cached radii')
            # Check cached radii independently against the saved upper-sheet coordinates.
            points = z['Z'][k-1]
            if not np.allclose(np.arccosh(np.maximum(points[..., 0], 1)), z['radii'][k-1]):
                raise ValueError('Cached radii do not match embeddings')
            all_features[k][f'radii_{band}'] = z['radii'][k-1]
        path = ROOT / f'VCI_FHNN/data/interim/plv_{band}.npy'
        files.append(path)
        P = np.load(path)[z['row']]
        graph, edges = graph_features(P)
        for k in range(1, 6):
            all_features[k][f'graph_{band}'] = graph
            all_features[k][f'edges_{band}'] = edges
            all_features[k][f'hybrid_{band}'] = np.c_[graph, all_features[k][f'radii_{band}']]
    for k in range(1, 6):
        all_features[k]['radii_ab'] = np.c_[all_features[k]['radii_alpha'], all_features[k]['radii_theta']]
    return people, all_features, sorted(set(files))


def fit_outer(spec, X, y, train, test, cfg):
    """Only training labels enter selection. Refit all transforms in every inner split."""
    base, grid = estimator(spec['model'], cfg)
    ytrain = y[train]
    inner = list(StratifiedKFold(cfg['inner_folds'], shuffle=True,
                               random_state=cfg['seed']).split(X[train], ytrain))
    assignment = np.full(len(train), -1, int)
    for i, (_, valid) in enumerate(inner):
        assignment[valid] = i
    thresholds = cfg['thresholds'] if spec['tune_threshold'] else [0.5]
    candidates, best = [], None
    for params in grid:
        inner_score = np.full(len(train), np.nan)
        for fit, valid in inner:
            model = clone(base).set_params(**params).fit(X[train[fit]], ytrain[fit])
            inner_score[valid] = model.predict_proba(X[train[valid]])[:, 1]
        if not np.isfinite(inner_score).all():
            raise ValueError('Incomplete inner out-of-fold probabilities')
        for threshold in thresholds:
            values = [balanced_accuracy_score(ytrain[v], inner_score[v] > threshold) for _, v in inner]
            row = dict(params=params, threshold=threshold, mean_inner_ba=float(np.mean(values)),
                       inner_fold_ba=values)
            candidates.append(row)
            # Deterministic ties prefer a threshold near 0.5, then the first grid entry.
            rank = (row['mean_inner_ba'], -abs(threshold - 0.5))
            if best is None or rank > best[0]:
                best = rank, row, inner_score.copy()
    _, selected, inner_score = best
    model = clone(base).set_params(**selected['params']).fit(X[train], ytrain)
    score = model.predict_proba(X[test])[:, 1]
    prediction = (score > selected['threshold']).astype(int)
    return model, prediction, score, dict(selected=selected, candidates=candidates,
                                          inner_assignment=assignment.tolist(),
                                          inner_probabilities=inner_score.tolist())


def metrics(y, pred, score, folds, sites, B, seed):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result = dict(n=len(y), n_normal=int((y == 0).sum()), n_impaired=int(y.sum()),
                  balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                  macro_f1=float(f1_score(y, pred, average='macro')),
                  auc=float(roc_auc_score(y, score)), sensitivity=float(tp / (tp + fn)),
                  specificity=float(tn / (tn + fp)), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    rng = np.random.default_rng(seed)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    # BA has a direct class-stratified bootstrap expression. AUC keeps the same sampled patients.
    ba, auc = [], []
    for _ in range(B):
        idx = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        ba.append(float(((pred[idx[:len(i0)]] == 0).mean() + (pred[idx[len(i0):]] == 1).mean()) / 2))
        auc.append(float(roc_auc_score(y[idx], score[idx])))
    result.update(zip(('ba_ci_lo', 'ba_ci_hi'), np.percentile(ba, [2.5, 97.5]).tolist()))
    result.update(zip(('auc_ci_lo', 'auc_ci_hi'), np.percentile(auc, [2.5, 97.5]).tolist()))
    for site in np.unique(sites):
        mask = sites == site
        result[f'ba_{site}'] = float(balanced_accuracy_score(y[mask], pred[mask]))
    result['ba_fold_sd'] = float(np.std([balanced_accuracy_score(y[folds == k], pred[folds == k])
                                       for k in np.unique(folds)], ddof=1))
    return result


def completion(folder):
    marker = folder / 'complete.json'
    if not marker.exists():
        return None
    obj = json.loads(marker.read_text())
    for name, expected in obj['sha256'].items():
        if not (folder / name).is_file() or sha(folder / name) != expected:
            raise ValueError(f'Completed fit is damaged: {folder.name}/{name}')
    return obj


def write_report(out, summary):
    lines = ['# Aim 2 experiments 1-4', '', 'Status: exploratory comparisons. No permutation inference.', '',
             'The run uses 71 patients, five outer patient folds, and three inner folds.',
             'All settings and thresholds use training patients only. Encoders remain frozen.',
             'Confidence intervals describe the saved patient predictions. They do not include all training uncertainty.', '',
             '| Procedure | Balanced accuracy | ROC-AUC | Sensitivity | Specificity |',
             '|---|---:|---:|---:|---:|']
    for row in summary.to_dict('records'):
        lines.append(f"| {row['id']} | {row['balanced_accuracy']:.1%} | {row['auc']:.3f} | "
                     f"{row['sensitivity']:.1%} | {row['specificity']:.1%} |")
    lines += ['', '## Interpretation', '',
              'The training-selected row chooses among the planned procedures inside each outer training partition.',
              'The highest standalone outer score is exploratory. It does not provide an unbiased estimate of a selected winner.',
              'The study population already informed earlier development. Independent replication remains necessary.',
              'A connectivity-only improvement does not establish an HGCN improvement.',
              'More permutations would test the full selection procedure. They would not change these predictions.', '',
              '## Saved evidence', '',
              '- `manifest.json` fixes candidates, configuration, versions, and source hashes.',
              '- `fits/` stores classifier checkpoints, selection records, predictions, and integrity markers.',
              '- `summary.csv` stores aggregate metrics. `predictions.csv` contains private patient-level outputs.',
              '- `status.json` and `run.log` show progress. Rerunning skips valid completed fits.', '']
    (out / 'report.md').write_text('\n'.join(lines))


def manifest_for(cfg, specs, files, config_path):
    files = sorted(set(files + [Path(__file__).resolve(), config_path.resolve(), ROOT / 'uv.lock'] + provenance_paths()))
    return dict(schema=1, config=cfg, specifications=specs,
                source_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
                versions={p: importlib.metadata.version(p) for p in
                          ('numpy', 'scipy', 'pandas', 'scikit-learn', 'joblib', 'pyyaml')},
                status='exploratory; no permutation inference',
                encoder_scope='Frozen outer-fold encoders. Inner CV selects classifiers conditional on these representations.')


def execute(cfg, out, config_path):
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This experiment runner is already active') from None
        run_locked(cfg, out, config_path)


def run_locked(cfg, out, config_path):
    try:
        os.nice(10)
    except OSError:
        pass
    start = time.time()
    state = dict(state='preparing', pid=os.getpid(), completed_fits=0, total_fits=120,
                 started_at=start, updated_at=start, current=None)
    def update(**changes):
        state.update(changes, updated_at=time.time())
        atomic_json(out / 'status.json', state)
    update()
    try:
        with threadpool_limits(limits=1):
            people, features, files = load_inputs(cfg)
            specs = specifications(cfg)
            manifest = manifest_for(cfg, specs, files, config_path)
            path = out / 'manifest.json'
            if path.exists() and not path_only_manifest_match(json.loads(path.read_text()), manifest):
                raise ValueError('Source, input, environment or configuration changed. Use a new output folder.')
            if not path.exists():
                atomic_json(path, manifest)
            people.to_csv(out / 'population.csv', index=False)
            y = people.true_impaired.to_numpy()
            folds, sites = people.fold.to_numpy(), people.site.to_numpy()
            np.savez_compressed(out / 'prepared_features.npz',
                                **{f'fold{k}_{name}': value for k, group in features.items() for name, value in group.items()})
            print(f'Frozen plan: {len(specs)} procedures x 5 folds = 120 fits; 71 patients; one thread', flush=True)
            update(state='running')
            completed = 0
            # Complete folds first so the live log shows all experiment families early.
            for k in range(1, 6):
                train, test = np.where(folds != k)[0], np.where(folds == k)[0]
                for spec in specs:
                    folder = out / 'fits' / spec['id'] / f'fold{k}'
                    folder.mkdir(parents=True, exist_ok=True)
                    update(current=f"{spec['id']} fold {k}")
                    done = completion(folder)
                    if done is None:
                        t = time.time()
                        model, pred, score, selection = fit_outer(spec, features[k][spec['features']],
                                                                  y, train, test, cfg)
                        joblib.dump(model, folder / 'classifier.joblib')
                        np.savez_compressed(folder / 'predictions.npz', train=train, test=test,
                                            prediction=pred, score=score)
                        atomic_json(folder / 'selection.json', selection)
                        record = dict(procedure=spec['id'], fold=k, seconds=time.time()-t,
                                      mean_inner_ba=selection['selected']['mean_inner_ba'],
                                      sha256={name: sha(folder / name) for name in
                                              ('classifier.joblib', 'predictions.npz', 'selection.json')})
                        atomic_json(folder / 'complete.json', record)
                        print(f"Saved {completed+1}/120: {spec['id']} fold {k} ({record['seconds']:.1f}s)", flush=True)
                    else:
                        print(f"Reused {completed+1}/120: {spec['id']} fold {k}", flush=True)
                    completed += 1
                    update(completed_fits=completed)
            # Check frozen sources again before computing or reporting any outer scores.
            if manifest_for(cfg, specs, files, config_path) != manifest:
                raise ValueError('Frozen inputs changed during the run')
            update(state='summarizing', current='aggregate metrics and baseline replay')
            predictions, summaries, best = people.copy(), [], {}
            for spec in specs:
                pred, score = np.full(len(y), -1), np.full(len(y), np.nan)
                for k in range(1, 6):
                    folder = out / 'fits' / spec['id'] / f'fold{k}'
                    done = completion(folder)
                    with np.load(folder / 'predictions.npz') as z:
                        if not np.array_equal(z['test'], np.where(folds == k)[0]):
                            raise ValueError('Saved test patients do not match the outer fold')
                        pred[z['test']], score[z['test']] = z['prediction'], z['score']
                    # Only inner validation scores determine the combined procedure.
                    if k not in best or done['mean_inner_ba'] > best[k][0]:
                        best[k] = done['mean_inner_ba'], spec['id']
                if (pred < 0).any() or not np.isfinite(score).all():
                    raise ValueError('Incomplete outer predictions')
                predictions[spec['id'] + '_prediction'] = pred
                predictions[spec['id'] + '_score'] = score
                row = dict(id=spec['id'], family=spec['family'], features=spec['features'], model=spec['model'],
                           **metrics(y, pred, score, folds, sites, cfg['bootstrap_samples'], cfg['seed']))
                summaries.append(row)
                # Verify original forest outputs independently against the saved baseline.
                if spec['family'] == 'reference':
                    band = spec['features'].split('_')[1]
                    original = pd.read_csv(ROOT / cfg['feature_run'] / band / 'predictions.csv').set_index('subject_key')
                    original = original.loc[people.subject_key]
                    if (not np.array_equal(pred, original.prediction_M1)
                            or not np.allclose(score, original.score_M1, rtol=0, atol=1e-12)):
                        raise ValueError('Reference forest does not reproduce the saved baseline')
                pd.DataFrame(summaries).to_csv(out / 'summary.csv', index=False)
                print(f"Observed {spec['id']}: BA {row['balanced_accuracy']:.3f}, AUC {row['auc']:.3f}", flush=True)
            pred, score = np.full(len(y), -1), np.full(len(y), np.nan)
            selected = []
            for k, (inner_score, chosen) in best.items():
                mask = folds == k
                pred[mask] = predictions.loc[mask, chosen + '_prediction']
                score[mask] = predictions.loc[mask, chosen + '_score']
                selected.append(dict(fold=k, procedure=chosen, mean_inner_ba=inner_score))
            predictions['training_selected_prediction'], predictions['training_selected_score'] = pred, score
            summaries.append(dict(id='training_selected', family='nested_selection', features='selected_inside_training',
                                  model='selected_inside_training',
                                  **metrics(y, pred, score, folds, sites, cfg['bootstrap_samples'], cfg['seed'])))
            predictions.to_csv(out / 'predictions.csv', index=False)
            atomic_json(out / 'training_selected.json', selected)
            summary = pd.DataFrame(summaries)
            summary['n_permutations'] = 0
            summary['inference_stage'] = 'exploratory_no_permutation_inference'
            summary.to_csv(out / 'summary.csv', index=False)
            write_report(out, summary)
            update(state='complete', current=None, runtime_seconds=time.time()-start)
            print(f'Complete: 120 saved fits and 25 aggregate rows. Report: {out.relative_to(ROOT)}/report.md', flush=True)
    except BaseException as error:
        update(state='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
               error=f'{type(error).__name__}: {error}')
        raise


def status(out):
    path = out / 'status.json'
    if not path.exists():
        print('No run status exists yet.')
        return
    obj = json.loads(path.read_text())
    active = False
    if (out / '.lock').exists():
        with (out / '.lock').open('a') as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                active = True
    print('HGCN AIM 2 EXPERIMENTS 1-4')
    print(f"State: {obj['state']} | process active: {'yes' if active else 'no'}")
    print(f"Saved fits: {obj['completed_fits']}/{obj['total_fits']}")
    print(f"Current: {obj.get('current') or '-'}")
    print(f"Status updated {time.time()-obj['updated_at']:.0f}s ago")
    print(f"Report: {out.relative_to(ROOT)}/report.md")
    if obj.get('error'):
        print('Error:', obj['error'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check', 'run', 'start', 'status'])
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg, out = read_config(args.config)
    if args.command == 'status':
        status(out)
    elif args.command == 'check':
        with threadpool_limits(limits=1):
            people, features, files = load_inputs(cfg)
            specs = specifications(cfg)
            for spec in specs:
                estimator(spec['model'], cfg)
            print(f'Checked {len(people)} patients, five encoder exclusions, both bands and {len(specs)} procedures.')
            print('No classifier fits or output files created.')
    elif args.command == 'start':
        out.mkdir(parents=True, exist_ok=True)
        with (out / '.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('This experiment runner is already active') from None
        env = os.environ.copy()
        env.update({k: '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                                    'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')})
        with (out / 'run.log').open('a') as log:
            proc = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), 'run',
                                     '--config', str(args.config.resolve())], cwd=ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True)
        print(f'Started independent runner, PID {proc.pid}. Log: {out.relative_to(ROOT)}/run.log')
    else:
        execute(cfg, out, args.config)


if __name__ == '__main__':
    main()
