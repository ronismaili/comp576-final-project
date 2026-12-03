"""Validate selected Aim 2 models, test pairwise geometry, and diagnose site effects.

Commands: check, run, start, status. Preserve the earlier runners and saved results.
All private outputs stay under ignored HGCN/results. Use one CPU thread.
"""
from __future__ import annotations

import argparse
import fcntl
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
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits
import yaml

import A2_E1_4_classifier_comparison as base
HERE, ROOT = base.HERE, base.ROOT
DEFAULT_CONFIG = HERE / 'config/A2_E5_6_validation.yaml'


def config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    bc, _ = base.read_config(ROOT / cfg['base_config'])
    out = (ROOT / cfg['output_root']).resolve()
    if not out.is_relative_to(HERE / 'results'):
        raise ValueError('Outputs must stay under ignored HGCN/results')
    if cfg['threads'] != 1 or cfg['n_permutations'] < 1 or cfg['bootstrap_samples'] < 1:
        raise ValueError('Use one thread and positive statistical budgets')
    if cfg['permutation_schemes'] != ['within_site_fold', 'within_site']:
        raise ValueError('Use the declared primary and sensitivity shuffle schemes')
    if cfg['primary_scheme'] != 'within_site_fold' or cfg['reported_moca_family_size'] != 34:
        raise ValueError('Keep the primary scheme and documented comparison family fixed')
    if cfg['validation_targets'] != ['E4_radii_alpha_hgb', 'E4_graph_alpha_hgb']:
        raise ValueError('Keep both selected Alpha validation targets')
    return cfg, bc, out


def pair_distances(Z):
    """Within-patient hyperbolic distances. Output: folds x patients x region pairs."""
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 4 or Z.shape[-2:] != (90, 3) or not np.isfinite(Z).all():
        raise ValueError('Expected finite fold x patient x 90 x 3 embeddings')
    q = -Z[..., 0]**2 + np.sum(Z[..., 1:]**2, axis=-1)
    if not np.allclose(q, -1, rtol=0, atol=1e-3) or np.any(Z[..., 0] <= 0):
        raise ValueError('Points must lie on the upper hyperboloid at curvature -1')
    temporal = Z[..., 0, None] * Z[..., None, :, 0]
    spatial = np.einsum('...id,...jd->...ij', Z[..., 1:], Z[..., 1:])
    distance = np.arccosh(np.maximum(temporal - spatial, 1.0))
    iu = np.triu_indices(90, 1)
    result = distance[..., iu[0], iu[1]]
    if not np.isfinite(result).all():
        raise ValueError('Non-finite hyperbolic pair distances')
    return result


def shuffled_labels(y, sites, folds, seed, scheme):
    """Shuffle labels inside the declared exchangeability blocks."""
    if scheme not in ('within_site', 'within_site_fold'):
        raise ValueError('Unknown permutation scheme')
    blocks = np.asarray(sites, dtype=str)
    if scheme == 'within_site_fold':
        blocks = np.array([f'{s}:{k}' for s, k in zip(sites, folds)])
    result = np.asarray(y).copy()
    rng = np.random.default_rng(seed)
    for block in np.unique(blocks):
        idx = np.where(blocks == block)[0]
        result[idx] = y[rng.permutation(idx)]
    return result


def fixed_hgb(features, feature_name, y, folds, bc):
    """The selected HGB procedures have no tunable settings or threshold."""
    pred, score = np.full(len(y), -1), np.full(len(y), np.nan)
    for k in sorted(np.unique(folds)):
        train, test = np.where(folds != k)[0], np.where(folds == k)[0]
        model, _ = base.estimator('hgb', bc)
        X = features[int(k)][feature_name]
        model.fit(X[train], y[train])
        score[test] = model.predict_proba(X[test])[:, 1]
        pred[test] = score[test] > 0.5
    return pred, score


def permutation_summary(observed, null, family_size):
    null = np.asarray(null, dtype=float)
    if null.ndim != 1 or not len(null) or not np.isfinite(null).all():
        raise ValueError('Expected a nonempty finite null distribution')
    extreme = int(np.sum(null >= observed - 1e-12))
    p = (extreme + 1) / (len(null) + 1)
    return dict(n_permutations=len(null), extreme_count=extreme, perm_p=p,
                bonferroni_p=min(1.0, family_size * p), family_size=family_size,
                null_mean=float(np.mean(null)), null_sd=float(np.std(null, ddof=1)),
                null_q95=float(np.quantile(null, .95)))


def prepare(cfg, bc):
    previous = ROOT / cfg['previous_run']
    manifest = json.loads((previous / 'manifest.json').read_text())
    if json.loads((previous / 'status.json').read_text())['state'] != 'complete':
        raise ValueError('Experiments E1-E4 must finish before this follow-up')
    for rel, expected in manifest['source_sha256'].items():
        if base.sha(base.recorded_path(rel, expected)) != expected:
            raise ValueError(f'E1-E4 provenance mismatch: {rel}')
    people, features, files = base.load_inputs(bc)
    saved = pd.read_csv(previous / 'predictions.csv')
    for field in ('subject_key', 'site', 'fold', 'true_impaired'):
        if not np.array_equal(people[field], saved[field]):
            raise ValueError('Saved evaluation population differs')
    for band in ('alpha', 'theta'):
        path = ROOT / bc['feature_run'] / band / 'features.npz'
        with np.load(path, allow_pickle=False) as z:
            pairs = pair_distances(z['Z'])
        for k in range(1, 6):
            features[k][f'pairs_{band}'] = pairs[k-1]
    site = people.site.eq('UTH').to_numpy(dtype=int)
    if set(people.site) != {'JHU', 'UTH'}:
        raise ValueError('Expected the two VCI recording sites')
    for k in range(1, 6):
        features[k]['site_only'] = site[:, None].astype(float)
    files += [previous / f for f in ('manifest.json', 'summary.csv', 'predictions.csv')]
    return people, features, files


def specs():
    rows = [dict(id=f'E5_pairs_{b}_pca_lr', family='E5', model='pca_lr',
                 features=f'pairs_{b}', tune_threshold=False, target='moca') for b in ('alpha', 'theta')]
    for b in ('alpha', 'theta'):
        for f in ('radii', 'graph'):
            rows.append(dict(id=f'site_prediction_{f}_{b}_lr', family='site_diagnostic', model='lr',
                             features=f'{f}_{b}', tune_threshold=False, target='site'))
    rows.append(dict(id='site_only_moca_lr', family='site_diagnostic', model='lr',
                     features='site_only', tune_threshold=False, target='moca'))
    return rows


def make_manifest(cfg, bc, files, path):
    files = sorted(set(files + [Path(__file__).resolve(), path.resolve(),
                               Path(base.__file__).resolve(), ROOT / cfg['base_config']] + base.provenance_paths()))
    return dict(schema=1, config=cfg, base_config=bc, procedures=specs(),
                source_sha256={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): base.sha(p) for p in files},
                versions={p: importlib.metadata.version(p) for p in
                          ('numpy', 'scipy', 'pandas', 'scikit-learn', 'joblib', 'pyyaml')},
                inference_scope='Two individual fixed HGB procedures, BA endpoint, Bonferroni over 34 reported MoCA procedures.',
                primary_null='Exchangeable labels within site and original outer fold.',
                sensitivity_null='Exchangeable labels within site, matching the earlier shared protocol.',
                limitations=['Not a permutation rerun of the complete 24-procedure selector.',
                             'Correction does not cover every adaptive analysis in the broader project.',
                             'Frozen label-free encoders are not retrained. New clinical fits see training labels only.'])


def round_record(path):
    if not path.exists():
        return None
    obj = json.loads(path.read_text())
    signature = obj.pop('payload_sha256')
    import hashlib
    current = hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
    if signature != current:
        raise ValueError('Saved permutation record is damaged')
    return obj


def save_round(path, obj):
    import hashlib
    obj = dict(obj)
    obj['payload_sha256'] = hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
    base.atomic_json(path, obj)


def observed(cfg, bc, out, people, features):
    y_moca = people.true_impaired.to_numpy()
    y_site = people.site.eq('UTH').to_numpy(dtype=int)
    folds, sites = people.fold.to_numpy(), people.site.to_numpy()
    predictions, summaries, fold_rows = people.copy(), [], []
    for spec in specs():
        y = y_moca if spec['target'] == 'moca' else y_site
        pred, score = np.full(len(y), -1), np.full(len(y), np.nan)
        for k in range(1, 6):
            folder = out / 'observed_fits' / spec['id'] / f'fold{k}'
            folder.mkdir(parents=True, exist_ok=True)
            done = base.completion(folder)
            test, train = np.where(folds == k)[0], np.where(folds != k)[0]
            if done is None:
                model, p, s, selection = base.fit_outer(spec, features[k][spec['features']], y, train, test, bc)
                joblib.dump(model, folder / 'classifier.joblib')
                np.savez_compressed(folder / 'predictions.npz', train=train, test=test, prediction=p, score=s)
                base.atomic_json(folder / 'selection.json', selection)
                base.atomic_json(folder / 'complete.json', dict(procedure=spec['id'], fold=k,
                                 sha256={f: base.sha(folder / f) for f in
                                         ('classifier.joblib', 'predictions.npz', 'selection.json')}))
            with np.load(folder / 'predictions.npz') as z:
                if not np.array_equal(z['test'], test) or not np.array_equal(z['train'], train):
                    raise ValueError('Saved patient assignments differ')
                pred[test], score[test] = z['prediction'], z['score']
            fold_rows.append(dict(id=spec['id'], fold=k, target=spec['target'], n_test=len(test),
                                  balanced_accuracy=float(balanced_accuracy_score(y[test], pred[test]))))
        # Within-site BA is undefined when site itself is the target. Use the pooled group only.
        metric_sites = sites if spec['target'] == 'moca' else np.full(len(y), 'pooled')
        result = base.metrics(y, pred, score, folds, metric_sites, cfg['bootstrap_samples'], cfg['seed'])
        if spec['target'] == 'site':
            result['n_JHU'], result['n_UTH'] = result.pop('n_normal'), result.pop('n_impaired')
            result.pop('ba_pooled', None)
        summaries.append(dict(id=spec['id'], target=spec['target'], **result))
        predictions[spec['id']+'_prediction'], predictions[spec['id']+'_score'] = pred, score
        print(f"Observed {spec['id']}: BA {result['balanced_accuracy']:.3f}, AUC {result['auc']:.3f}", flush=True)
        pd.DataFrame(summaries).to_csv(out / 'observed_summary.csv', index=False)
    predictions['site_UTH'] = y_site
    predictions.to_csv(out / 'observed_predictions.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(out / 'observed_fold_metrics.csv', index=False)
    return pd.DataFrame(summaries)


def write_report(cfg, out, observed_summary, inference):
    lines = ['# Aim 2 follow-up report', '', 'Date: 2026-12-02. Status: completed follow-up, with exploratory limits.', '',
             '## Scope', '',
             'We tested two selected Alpha classifiers with label permutations. We also tested pairwise geometry and diagnosed recording-site effects.',
             'All analyses used the same 71 patients and five outer folds. We preserved the original encoders and earlier results.',
             'Clinical impairment remained a one-month MoCA score below 26.', '',
             '## Statistical validation', '',
             'Each shuffle refitted both fixed gradient-boosting classifiers on training labels. Their settings and threshold did not change.',
             'These models have no inner hyperparameter selection. Skipping redundant inner fits reproduces their original outer predictions exactly.',
             'The primary shuffle preserves label counts within each site and outer fold.',
             'This conditions on the existing stratified outer partitions. A second shuffle preserves site counts only, matching the earlier shared protocol.',
             f"Each scheme contains {cfg['n_permutations']:,} shuffles. We pool patient predictions to calculate balanced accuracy.",
             'The p-value is (extreme shuffles + 1) / (shuffles + 1). A Bonferroni adjustment multiplies it by 34, capped at one.',
             'The family includes eight original baseline procedures, 24 E1-E4 rows, two E5 procedures, one site-only procedure, and the training-selected procedure.',
             'Two duplicate forest references count only once. This gives 34 distinct reported MoCA procedures.',
             'This correction concerns the reported family. It does not erase the broader project\'s adaptive history.',
             'We did not rerun the complete 24-procedure selector in every shuffle.',
             'These tests assess a cognitive association beyond the preserved blocks. They do not test superiority over the original forest.', '',
             '| Model | Scheme | Observed BA | Extreme shuffles | Raw p | Adjusted p |',
             '|---|---|---:|---:|---:|---:|']
    for row in inference.to_dict('records'):
        lines.append(f"| {row['id']} | {row['scheme']} | {row['observed_ba']:.1%} | {row['extreme_count']}/{row['n_permutations']} | {row['perm_p']:.4f} | {row['bonferroni_p']:.4f} |")
    lines += ['', '## Pairwise geometry and site diagnostics', '',
              'E5 uses 4,005 within-patient hyperbolic distances. Scaling, PCA with 5 or 10 components, and logistic settings use inner training splits.',
              'The site classifiers predict UTH versus JHU from brain features. Their scores describe site information, not cognitive prediction.',
              'The site-only classifier predicts cognitive category from recording site alone.', '',
              '| Procedure | Target | BA | 95% BA interval | ROC-AUC |',
              '|---|---|---:|---|---:|']
    for row in observed_summary.to_dict('records'):
        lines.append(f"| {row['id']} | {row['target']} | {row['balanced_accuracy']:.1%} | {row['ba_ci_lo']:.1%}-{row['ba_ci_hi']:.1%} | {row['auc']:.3f} |")
    lines += ['', '## Limits', '',
              'New E5 and site scores remain exploratory. We did not run permutation tests for those procedures.',
              'Confidence intervals resample saved patient predictions. They do not include all uncertainty from fitting models or selecting procedures.',
              'Cross-validation uses the existing patient folds. It does not provide an independent replication cohort or unseen-site evaluation.',
              'We did not run ComBat, site correction, new encoders, or the remaining E7-E10 experiments.',
              'Strong site prediction does not prove that a cognitive classifier relies on site.',
              'The original M1-M4 pilot still has its earlier 20-permutation budget. This follow-up does not replace that full suite.', '',
              '## Evidence and recovery', '',
              '- `manifest.json` records the plan, source hashes, package versions, and inference scope.',
              '- `observed_summary.csv` contains the new aggregate results.',
              '- `permutation_summary.csv` and `permutation_null.csv` contain inference and null scores.',
              '- `permutations/` stores each completed shuffle with an integrity checksum.',
              '- `observed_fits/` stores classifier checkpoints and inner selection records.',
              '- Patient-level features and predictions stay in this ignored results folder.', '',
              '## Method references', '',
              '[Scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.permutation_test_score.html) describes grouped label permutations and refitting.',
              '[NIST](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm) explains the Bonferroni inequality for a specified comparison family.', '']
    (out / 'report.md').write_text('\n'.join(lines))


def run(cfg, bc, out, path):
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('The follow-up runner is already active') from None
        run_locked(cfg, bc, out, path)


def run_locked(cfg, bc, out, path):
    try:
        os.nice(10)
    except OSError:
        pass
    started = time.time()
    state = dict(state='preparing', pid=os.getpid(), completed_permutations=0,
                 total_permutations=cfg['n_permutations']*len(cfg['permutation_schemes']),
                 updated_at=started, started_at=started, current=None)
    def update(**changes):
        state.update(changes, updated_at=time.time())
        base.atomic_json(out / 'status.json', state)
    update()
    try:
        with threadpool_limits(limits=1):
            people, features, files = prepare(cfg, bc)
            manifest = make_manifest(cfg, bc, files, path)
            mp = out / 'manifest.json'
            if mp.exists() and not base.path_only_manifest_match(json.loads(mp.read_text()), manifest):
                raise ValueError('Frozen source, inputs, settings or environment changed. Use a new output folder.')
            if not mp.exists():
                base.atomic_json(mp, manifest)
            people.to_csv(out / 'population.csv', index=False)
            np.savez_compressed(out / 'pair_features.npz',
                                **{f'{b}_fold{k}': features[k][f'pairs_{b}'] for b in ('alpha','theta') for k in range(1,6)})
            update(state='observed_fits', current='E5 and site diagnostics')
            obs = observed(cfg, bc, out, people, features)
            y, sites, folds = people.true_impaired.to_numpy(), people.site.to_numpy(), people.fold.to_numpy()
            previous = pd.read_csv(ROOT / cfg['previous_run'] / 'predictions.csv')
            expected = pd.read_csv(ROOT / cfg['previous_run'] / 'summary.csv').set_index('id')
            for target in cfg['validation_targets']:
                name = target.removeprefix('E4_').removesuffix('_hgb')
                pred, score = fixed_hgb(features, name, y, folds, bc)
                np.testing.assert_array_equal(pred, previous[target+'_prediction'])
                np.testing.assert_allclose(score, previous[target+'_score'], atol=1e-12, rtol=0)
            print('Both fixed Alpha models reproduce all saved predictions. Starting permutation validation.', flush=True)
            null_rows, count = [], 0
            for scheme in cfg['permutation_schemes']:
                folder = out / 'permutations' / scheme
                folder.mkdir(parents=True, exist_ok=True)
                for i in range(cfg['n_permutations']):
                    target_path = folder / f'perm{i:04d}.json'
                    record = round_record(target_path)
                    seed = cfg['permutation_seed'] + i
                    if record is None:
                        yp = shuffled_labels(y, sites, folds, seed, scheme)
                        import hashlib
                        record = dict(scheme=scheme, permutation=i, seed=seed,
                                      labels_sha256=hashlib.sha256(yp.tobytes()).hexdigest())
                        for target in cfg['validation_targets']:
                            name = target.removeprefix('E4_').removesuffix('_hgb')
                            p, _ = fixed_hgb(features, name, yp, folds, bc)
                            record[target] = float(balanced_accuracy_score(yp, p))
                        save_round(target_path, record)
                    if record['seed'] != seed or record['scheme'] != scheme or record['permutation'] != i:
                        raise ValueError('Saved permutation assignment differs')
                    null_rows.append(record)
                    count += 1
                    update(state='permutations', current=f'{scheme} {i+1}/{cfg["n_permutations"]}',
                           completed_permutations=count)
                    if (i+1) % 25 == 0 or i == 0:
                        pd.DataFrame(null_rows).to_csv(out / 'permutation_null.csv', index=False)
                        print(f"Saved {scheme} {i+1}/{cfg['n_permutations']} ({count}/{state['total_permutations']} rounds)", flush=True)
            if make_manifest(cfg, bc, files, path) != manifest:
                raise ValueError('Frozen inputs changed during the follow-up')
            null = pd.DataFrame(null_rows)
            null.to_csv(out / 'permutation_null.csv', index=False)
            results = []
            for scheme in cfg['permutation_schemes']:
                for target in cfg['validation_targets']:
                    value = float(expected.loc[target, 'balanced_accuracy'])
                    results.append(dict(id=target, scheme=scheme, primary=scheme==cfg['primary_scheme'],
                                        observed_ba=value, **permutation_summary(value, null.loc[null.scheme.eq(scheme),target],
                                                                              cfg['reported_moca_family_size'])))
            inference = pd.DataFrame(results)
            inference.to_csv(out / 'permutation_summary.csv', index=False)
            write_report(cfg, out, obs, inference)
            update(state='complete', current=None, runtime_seconds=time.time()-started)
            print(f'Complete. Report: {out.relative_to(ROOT)}/report.md', flush=True)
    except BaseException as error:
        update(state='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
               error=f'{type(error).__name__}: {error}')
        raise


def status(out):
    path = out / 'status.json'
    if not path.exists():
        print('No follow-up status exists yet.')
        return
    obj = json.loads(path.read_text())
    active = False
    if (out / '.lock').exists():
        with (out / '.lock').open('r') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                active = True
    print('HGCN AIM 2 FOLLOW-UP')
    print(f"State: {obj['state']} | process active: {'yes' if active else 'no'}")
    print(f"Saved permutation rounds: {obj['completed_permutations']}/{obj['total_permutations']} (two model tests per round)")
    print(f"Current: {obj['current'] or '-'} | status age: {time.time()-obj['updated_at']:.0f}s")
    print(f"Report: {out.relative_to(ROOT)}/report.md")
    if obj.get('error'):
        print('Error:',obj['error'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check','run','start','status'])
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg,bc,out = config(args.config)
    if args.command == 'status':
        status(out)
    elif args.command == 'check':
        with threadpool_limits(limits=1):
            people,features,_ = prepare(cfg,bc)
            assert len(specs()) == 7 and all(features[k]['pairs_alpha'].shape==(71,4005) for k in range(1,6))
            print('Checked 71 patients, frozen sources, pairwise geometry, seven new procedures and both permutation schemes.')
    elif args.command == 'start':
        out.mkdir(parents=True, exist_ok=True)
        with (out / '.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('The follow-up runner is already active') from None
        env=os.environ.copy()
        env.update({k:'1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                                   'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')})
        with (out/'run.log').open('a') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'run',
                                   '--config',str(args.config.resolve())], cwd=ROOT,env=env,
                                  stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        print(f'Started independent follow-up, PID {proc.pid}. Log: {out.relative_to(ROOT)}/run.log')
    else:
        run(cfg,bc,out,args.config)


if __name__ == '__main__':
    main()
