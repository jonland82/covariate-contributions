"""Retrieve training-row minimum-support rules on the paper's exact benchmarks.

Run: python experiments/support_width/local_global/local_transfer.py
Tree evaluation uses full query TreeSHAP: a transfer diagnostic, not sparse inference.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from local_global import HERE, SEEDS, datasets, explanations, logits


def minimum_rules(phi, residual):
    """Exact signed residual via same-sign capacities and a fractional last term."""
    sign = np.where(residual >= 0, 1., -1.)
    capacity = np.maximum(sign[:, None] * phi, 0.)
    order = np.argsort(-capacity, axis=1, kind='stable')
    sorted_capacity = np.take_along_axis(capacity, order, axis=1)
    before = np.c_[np.zeros(len(phi)), sorted_capacity.cumsum(1)[:, :-1]]
    needed = np.maximum(np.abs(residual)[:, None] - before, 0.)
    sorted_weights = np.divide(needed, sorted_capacity,
                               out=np.zeros_like(needed), where=sorted_capacity > 0)
    sorted_weights = np.minimum(sorted_weights, 1.)
    weights = np.zeros_like(phi)
    np.put_along_axis(weights, order, sorted_weights, axis=1)
    if not np.allclose((weights * phi).sum(1), residual, atol=2e-4, rtol=2e-5):
        raise AssertionError('Stored rules do not reconstruct training logits')
    # A smaller set cannot reach the target even with the largest capacities.
    count = (weights > 0).sum(1)
    positive = count > 0
    prev = before[np.arange(len(phi))[positive], count[positive] - 1]
    if np.any(prev >= np.abs(residual[positive])):
        raise AssertionError('Support is not minimal')
    return weights


def scores(z, pred, labels):
    probability = np.exp(-np.logaddexp(0, -pred))
    return dict(nmse=float(np.mean((pred - z) ** 2) / z.var()),
                accuracy=float(accuracy_score(labels, pred >= 0)),
                label_log_loss=float(log_loss(labels, probability, labels=[0, 1])))


def run_case(name, X, labels, seed, N, kind, artifact):
    rng = np.random.default_rng(seed * 1000 + N)
    train, other = train_test_split(np.arange(len(labels)), test_size=.4,
                                   stratify=labels, random_state=seed)
    val, test = train_test_split(other, test_size=.5, stratify=labels[other],
                                random_state=seed + 1)
    cols = rng.choice(X.shape[1], N, replace=False)
    scaler = StandardScaler().fit(X[train][:, cols])
    A, V, T = (scaler.transform(X[idx][:, cols]) for idx in (train, val, test))
    if kind == 'logistic':
        model = LogisticRegression(C=1, max_iter=5000).fit(A, labels[train])
    else:
        model = xgb.XGBClassifier(
            n_estimators=150 if kind == 'xgb_fixed' else max(150, 25 * N),
            max_depth=3, learning_rate=.1, subsample=.8, random_state=seed,
            n_jobs=4, tree_method='hist').fit(A, labels[train])
    za, zv, zt = (logits(model, a).astype(float) for a in (A, V, T))
    pa, pv, pt = (explanations(model, a, A.mean(0)).astype(float) for a in (A, V, T))
    if kind == 'logistic':
        base = float(model.intercept_[0] + model.coef_[0] @ A.mean(0))
    else:
        base = float(model.get_booster().predict(xgb.DMatrix(A[:1]), pred_contribs=True)[0, -1])
    for phi, z in ((pa, za), (pv, zv), (pt, zt)):
        if not np.allclose(base + phi.sum(1), z, atol=2e-4, rtol=2e-5):
            raise AssertionError('SHAP additivity failed')
    # Use the additive sum to avoid floating-point mismatch in the exact capacity constraint.
    weights = minimum_rules(pa, pa.sum(1))
    counts = (weights > 0).sum(1)
    meta = dict(dataset=name, seed=seed, N=N, model=kind,
                ntrain=len(A), nval=len(V), ntest=len(T),
                train_mean_support=float(counts.mean()),
                train_max_support=int(counts.max()), baseline=base)
    curves = []
    saved = dict(train=train, validation=val, test=test, columns=cols,
                 weights=weights, train_logits=za, validation_logits=zv, test_logits=zt)

    def record(method, metric, predv, predt, kv, kt):
        row = dict(**meta, method=method, metric=metric,
                   val_mean_support=float(np.mean(kv)), test_mean_support=float(np.mean(kt)))
        row.update({'val_' + k: v for k, v in scores(zv, predv, labels[val]).items()})
        row.update({'test_' + k: v for k, v in scores(zt, predt, labels[test]).items()})
        curves.append(row)
        saved[f'{method}_{metric}_validation'] = predv
        saved[f'{method}_{metric}_test'] = predt

    precision = LedoitWolf().fit(A).precision_
    eigenvalues, eigenvectors = np.linalg.eigh(precision)
    whitening = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))
    for metric, transform in [('euclidean', np.eye(N)), ('mahalanobis', whitening)]:
        nn = NearestNeighbors(n_neighbors=1, algorithm='brute', n_jobs=4).fit(A @ transform)
        iv = nn.kneighbors(V @ transform, return_distance=False)[:, 0]
        it = nn.kneighbors(T @ transform, return_distance=False)[:, 0]
        saved[f'{metric}_validation_donor'] = iv
        saved[f'{metric}_test_donor'] = it
        predv = base + (pv * weights[iv]).sum(1)
        predt = base + (pt * weights[it]).sum(1)
        record('sparse_transfer', metric, predv, predt, counts[iv], counts[it])
        record('neighbor_copy', metric, za[iv], za[it], N, N)
        # Exact decomposition: transfer error = donor fit error + change mismatch.
        fit_error = base + (pa * weights).sum(1) - za
        mismatch = ((pt - pa[it]) * weights[it]).sum(1) - (zt - za[it])
        if not np.allclose(predt - zt, fit_error[it] + mismatch, atol=1e-8):
            raise AssertionError('Transfer-error identity failed')

    random_rng = np.random.default_rng(seed * 1000 + N + 900000)
    iv = random_rng.integers(len(A), size=len(V))
    it = random_rng.integers(len(A), size=len(T))
    saved['random_validation_donor'], saved['random_test_donor'] = iv, it
    record('sparse_transfer', 'random', base + (pv * weights[iv]).sum(1),
           base + (pt * weights[it]).sum(1), counts[iv], counts[it])
    record('neighbor_copy', 'random', za[iv], za[it], N, N)
    budget = min(N, int(np.ceil(counts.mean())))
    selected = np.argsort(-np.abs(pa).mean(0), kind='stable')[:budget]
    g = LinearRegression() if kind == 'logistic' else Ridge(alpha=1.)
    g.fit(A[:, selected], za)
    record('shared_linear', 'mean_abs_shap', g.predict(V[:, selected]),
           g.predict(T[:, selected]), budget, budget)
    record('constant', 'none', np.full(len(V), za.mean()), np.full(len(T), za.mean()), 0, 0)
    record('reference', 'none', zv, zt, N, N)
    # Query-specific support is a diagnostic oracle that computes full explanations.
    wv, wt = minimum_rules(pv, pv.sum(1)), minimum_rules(pt, pt.sum(1))
    record('query_oracle', 'none', base + (pv * wv).sum(1), base + (pt * wt).sum(1),
           (wv > 0).sum(1), (wt > 0).sum(1))
    chosen = []
    for method in ('sparse_transfer', 'neighbor_copy'):
        candidates = [r for r in curves if r['method'] == method
                      and r['metric'] in ('euclidean', 'mahalanobis')]
        chosen.append(min(candidates, key=lambda r: r['val_nmse']))
    chosen.extend(r for r in curves if r['method'] in ('shared_linear', 'constant', 'reference', 'query_oracle'))
    # Check we reproduced the original reference before comparing its results.
    original = HERE / 'results' / 'cases' / f'{name}_{seed}_{N}_{kind}.json'
    if original.exists():
        old = json.loads(original.read_text())
        old_meta = old['local'][0]
        if old['columns'] != cols.tolist() or not np.isclose(zt.var(), old_meta['test_logit_variance'], rtol=1e-5):
            raise AssertionError('Reference differs from paper benchmark')
    np.savez_compressed(artifact, **saved)
    return dict(curves=curves, selected=chosen,
                checks=['training reconstruction', 'minimum support', 'SHAP additivity',
                        'transfer error decomposition', 'reference benchmark agreement'])


def summarize(out):
    paths = sorted((out / 'cases').glob('*.json'))
    results = [json.loads(p.read_text()) for p in paths]
    for path, result in zip(paths, results):
        with np.load(path.with_suffix('.npz')) as artifact:
            train, val, test = (artifact[k] for k in ('train', 'validation', 'test'))
            if any(np.intersect1d(a, b).size for a, b in ((train, val), (train, test), (val, test))):
                raise AssertionError('Splits overlap')
            for metric in ('euclidean', 'mahalanobis', 'random'):
                for split in ('validation', 'test'):
                    donors = artifact[f'{metric}_{split}_donor']
                    if np.any((donors < 0) | (donors >= len(train))):
                        raise AssertionError('Donor outside training set')
            for row in result['curves']:
                for split, prefix in (('validation', 'val'), ('test', 'test')):
                    pred = artifact[f'{row["method"]}_{row["metric"]}_{split}']
                    z = artifact[f'{split}_logits']
                    if not np.isclose(np.mean((pred-z)**2) / z.var(), row[f'{prefix}_nmse']):
                        raise AssertionError('Saved predictions and scores disagree')
            for method in ('sparse_transfer', 'neighbor_copy'):
                candidates = [r for r in result['curves'] if r['method'] == method
                              and r['metric'] in ('euclidean', 'mahalanobis')]
                chosen = next(r for r in result['selected'] if r['method'] == method)
                if chosen != min(candidates, key=lambda r: r['val_nmse']):
                    raise AssertionError('Selection did not use validation minimum')
    for key in ('curves', 'selected'):
        pd.DataFrame([r for result in results for r in result[key]]).to_csv(out / f'{key}.csv', index=False)
    selected = pd.read_csv(out / 'selected.csv')
    full = selected[selected.N == selected.groupby('dataset').N.transform('max')]
    group = full.groupby(['dataset', 'model', 'method'])
    summary = group[['test_nmse', 'test_accuracy', 'test_label_log_loss', 'test_mean_support']].mean()
    summary.to_csv(out / 'full_width_summary.csv')
    lines = [f'Cases: {len(results)}; each case has train/validation/test splits.',
             'Distance selected by validation logit NMSE separately for sparse transfer and neighbor copy.',
             'Signed target: exact training logit minus the common SHAP baseline.',
             'Tree results require full query TreeSHAP and do not measure sparse inference cost.',
             'Shared control: mean-absolute-SHAP ranking; OLS/ridge at ceil(mean training support).',
             'Random controls use one reproducible donor draw per query.',
             'Full-width means over seeds (NMSE normalized separately within each split):',
             summary.to_string(float_format=lambda v: f'{v:.4f}'),
             '\nAll-width mean NMSE by method:',
             selected.groupby('method').test_nmse.mean().to_string(),
             '\nSelected distance counts:',
             selected[selected.method == 'sparse_transfer'].metric.value_counts().to_string()]
    report = '\n'.join(lines)
    (out / 'report.txt').write_text('\n'.join(line.rstrip() for line in report.splitlines()) + '\n')
    checks = results[0]['checks'] + ['disjoint splits', 'training-only donor indices',
                                   'saved-prediction NMSE agreement', 'validation-only distance selection']
    (out / 'verification.json').write_text(json.dumps(dict(cases=len(results), checks=checks), indent=2))
    versions = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    sklearn=sklearn.__version__, xgboost=xgb.__version__)
    (out / 'versions.json').write_text(json.dumps(versions, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=HERE / 'transfer_results')
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = args.out / 'cases'
    cases.mkdir(exist_ok=True)
    config = dict(seeds=list(args.seeds),
                  benchmark='Same datasets, splits, feature subsets and reference settings as local_global.py',
                  target='Signed logit residual, represented exactly by same-sign SHAP terms with weights in [0,1]',
                  metrics=['standardized Euclidean', 'training-only Ledoit-Wolf Mahalanobis'],
                  selection='Minimum validation NMSE among the two distances; no test tuning',
                  query_evaluation='Frozen weights times signed query SHAP plus common reference baseline',
                  cost='TreeSHAP requires full reference; logistic evaluation can use selected coordinates after full-input routing',
                  controls=['nearest donor logit', 'random donor transfer and logit',
                            'shared mean-absolute-SHAP OLS/ridge at mean training support budget',
                            'constant', 'full reference', 'query-specific exact support oracle'])
    config_path = args.out / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Use a new output directory for a changed protocol')
    config_path.write_text(json.dumps(config, indent=2))
    start = time.time()
    for name, X, labels in datasets():
        for seed in args.seeds:
            for N in sorted({8, X.shape[1] // 2, X.shape[1]}):
                for kind in ('logistic', 'xgb_fixed', 'xgb_scaled'):
                    stem = f'{name}_{seed}_{N}_{kind}'
                    path = cases / f'{stem}.json'
                    if path.exists():
                        continue
                    result = run_case(name, X, labels, seed, N, kind, cases / f'{stem}.npz')
                    path.write_text(json.dumps(result, indent=2))
                    sparse = result['selected'][0]
                    print(f'{stem}: NMSE={sparse["test_nmse"]:.4f}, '
                          f'support={sparse["test_mean_support"]:.2f} ({time.time()-start:.0f}s)', flush=True)
    summarize(args.out)
    print('Saved:', args.out, flush=True)


if __name__ == '__main__':
    main()
