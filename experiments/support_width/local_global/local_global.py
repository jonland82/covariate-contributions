"""Compare local SHAP support with held-out global reconstruction width.

Run: python experiments/support_width/local_global/local_global.py
Results are incremental and resumable; see config.json for the protocol.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
SEEDS = (17, 43, 89)
TARGETS = (1., 2., 3.)
TOLERANCES = (.01, .05, .10, .25)


def datasets():
    X, t = load_breast_cancer(return_X_y=True)
    yield 'breast_cancer', X, t
    X, t = load_digits(return_X_y=True)
    yield 'digits_ge5', X[:, X.std(0) > 0], (t >= 5).astype(int)
    rng = np.random.default_rng(1)
    X = rng.standard_normal((3000, 60))
    t = (rng.random(3000) < 1 / (1 + np.exp(-.35 * X.sum(1)))).astype(int)
    yield 'independent60', X, t


def explanations(model, X, mean):
    if isinstance(model, LogisticRegression):
        return model.coef_[0] * (X - mean)
    return model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]


def logits(model, X):
    if isinstance(model, LogisticRegression):
        return model.decision_function(X)
    return model.predict(X, output_margin=True)


def local_stats(phi, target, rng):
    pos = np.maximum(phi, 0)
    order = np.argsort(-pos, axis=1)
    cumulative = np.take_along_axis(pos, order, axis=1).cumsum(1)
    feasible = cumulative[:, -1] >= target
    counts = (cumulative < target).sum(1) + 1
    mask = np.zeros(pos.shape, dtype=bool)
    if feasible.any():
        ii, jj = np.where(np.arange(pos.shape[1])[None, :] < counts[feasible, None])
        selected = order[feasible]
        masks = np.zeros(selected.shape, dtype=bool)
        masks[ii, selected[ii, jj]] = True
        mask[feasible] = masks
        p = masks.mean(0)
        a = rng.integers(0, len(masks), 5000)
        b = rng.integers(0, len(masks), 5000)
        distinct = a != b
        a, b = a[distinct], b[distinct]
        union = (masks[a] | masks[b]).sum(1)
        jaccard = np.mean((masks[a] & masks[b]).sum(1) / union) if len(a) else np.nan
        effective = p.sum() ** 2 / np.square(p).sum()
        cover95 = np.searchsorted(np.sort(p)[::-1].cumsum(), .95 * p.sum()) + 1
    else:
        p = np.zeros(pos.shape[1])
        jaccard = effective = cover95 = np.nan
    return dict(feasibility=float(feasible.mean()), nfeasible=int(feasible.sum()),
                m=float(counts[feasible].mean()) if feasible.any() else np.nan,
                jaccard=float(jaccard), effective_features=float(effective),
                coverage95_features=float(cover95)), p


def run_case(name, X, t, seed, N, kind):
    rng = np.random.default_rng(seed * 1000 + N)
    train, other = train_test_split(np.arange(len(t)), test_size=.4, stratify=t, random_state=seed)
    val, test = train_test_split(other, test_size=.5, stratify=t[other], random_state=seed + 1)
    cols = rng.choice(X.shape[1], N, replace=False)
    scaler = StandardScaler().fit(X[train][:, cols])
    A, V, T = (scaler.transform(X[idx][:, cols]) for idx in (train, val, test))
    trees = 150 if kind == 'xgb_fixed' else max(150, 25 * N)
    tree_args = dict(n_estimators=trees, max_depth=3, learning_rate=.1,
                     subsample=.8, random_state=seed, n_jobs=4, tree_method='hist')
    if kind == 'logistic':
        model = LogisticRegression(C=1, max_iter=5000).fit(A, t[train])
    else:
        model = xgb.XGBClassifier(**tree_args).fit(A, t[train])
    za, zv, zt = (logits(model, a) for a in (A, V, T))
    pa, pv, pt = (explanations(model, a, A.mean(0)) for a in (A, V, T))
    # The SHAP additivity check uses the training mean for linear SHAP.
    for a, p, z in zip((A, V, T), (pa, pv, pt), (za, zv, zt)):
        if kind == 'logistic':
            base = model.intercept_[0] + model.coef_[0] @ A.mean(0)
        else:
            base = model.get_booster().predict(xgb.DMatrix(a), pred_contribs=True)[:, -1]
        if not np.allclose(p.sum(1) + base, z, atol=2e-4, rtol=2e-5):
            raise AssertionError('SHAP additivity failed')
    meta = dict(dataset=name, seed=seed, N=N, model=kind,
                ntrain=len(train), nval=len(val), ntest=len(test),
                reference_accuracy=accuracy_score(t[test], zt >= 0),
                val_logit_variance=float(zv.var()), test_logit_variance=float(zt.var()),
                abs_phi=float(np.abs(pt).mean()))
    local = []
    for split, phi in [('validation', pv), ('test', pt)]:
        for target in TARGETS:
            stats, _ = local_stats(phi, target, rng)
            local.append(dict(**meta, split=split, target=target, **stats))
        for rho in (.5, .8, .95):
            pos = np.maximum(phi, 0)
            total = pos.sum(1)
            cs = np.sort(pos, axis=1)[:, ::-1].cumsum(1)
            feasible = total > 0
            counts = (cs < rho * total[:, None]).sum(1) + 1
            local.append(dict(**meta, split=split, target=f'rho{rho}',
                              feasibility=float(feasible.mean()), nfeasible=int(feasible.sum()),
                              m=float(counts[feasible].mean())))
    _, frequency = local_stats(pa, 2., rng)
    rankings = dict(mean_abs_shap=np.argsort(-np.abs(pa).mean(0)),
                    local_frequency=np.argsort(-frequency), random=rng.permutation(N))
    grid = sorted({k for k in (0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 30, 40, 50, N) if k <= N})
    # Include each local-support budget, determined on validation data only.
    grid = sorted(set(grid) | {min(N, int(np.ceil(r['m']))) for r in local
                              if r['split'] == 'validation' and np.isfinite(r['m'])})
    curves = []
    for rank, order in rankings.items():
        for k in grid:
            families = ['linear'] if kind == 'logistic' else ['ridge', 'tree']
            if k == N:
                predictions = [('reference', zv, zt)]
            elif k == 0:
                predictions = [('constant', np.full(len(V), za.mean()), np.full(len(T), za.mean()))]
            else:
                selected = order[:k]
                predictions = []
                for family in families:
                    if family == 'tree':
                        g = xgb.XGBRegressor(objective='reg:squarederror', **tree_args)
                    elif family == 'linear':
                        g = LinearRegression()
                    else:
                        g = Ridge(alpha=1.)
                    g.fit(A[:, selected], za)
                    predictions.append((family, g.predict(V[:, selected]), g.predict(T[:, selected])))
            for family, predv, predt in predictions:
                curves.append(dict(**meta, ranking=rank, family=family, k=k,
                                   val_nmse=float(np.mean((predv-zv)**2) / zv.var()),
                                   test_nmse=float(np.mean((predt-zt)**2) / zt.var()),
                                   test_accuracy=float(accuracy_score(t[test], predt >= 0))))
    curve = pd.DataFrame(curves)
    selected = []
    for epsilon in TOLERANCES:
        ok = curve[curve.val_nmse <= epsilon].sort_values(['k', 'val_nmse']).iloc[0]
        selected.append(dict(**meta, epsilon=epsilon, **{key: ok[key] for key in
                         ('ranking', 'family', 'k', 'val_nmse', 'test_nmse', 'test_accuracy')},
                         test_pass=bool(ok.test_nmse <= epsilon)))
    budgets = []
    for row in local:
        if row['split'] != 'validation' or not np.isfinite(row['m']):
            continue
        budget = int(np.ceil(row['m']))
        best = curve[curve.k <= budget].sort_values('val_nmse').iloc[0]
        test_local = next(r for r in local if r['split'] == 'test' and r['target'] == row['target'])
        budgets.append(dict(**meta, target=row['target'], budget=budget,
                            test_local_m=test_local['m'],
                            **{key: best[key] for key in ('ranking', 'family', 'k', 'val_nmse', 'test_nmse')}))
    oracle = []
    if name == 'independent60' and kind == 'logistic':
        # Under the known N(0,I) population, this is the EXACT optimal width
        # for approximating this frozen linear f, even allowing arbitrary g.
        beta = model.coef_[0] / scaler.scale_
        energy = np.sort(beta**2)[::-1]
        tail = np.r_[energy.sum(), energy.sum() - energy.cumsum()]
        for epsilon in TOLERANCES:
            k = int(np.flatnonzero(tail <= epsilon * energy.sum())[0])
            oracle.append(dict(**meta, epsilon=epsilon, exact_population_k=k,
                               population_logit_variance=float(energy.sum())))
    return dict(local=local, curves=curves, selected=selected, budgets=budgets, oracle=oracle,
                columns=cols.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=HERE / 'results')
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = args.out / 'cases'
    cases.mkdir(exist_ok=True)
    config = dict(seeds=args.seeds, split='60% train / 20% validation / 20% test, stratified',
                  widths='8, floor(P/2), P; independent feature subset at each width',
                  targets=TARGETS, fractional_targets=[.5, .8, .95], tolerances=TOLERANCES,
                  fidelity='MSE to frozen reference logits / reference logit variance on the same split',
                  selection='smallest validation-passing k across 3 training-only rankings and reconstruction families',
                  full_width='reuse the frozen reference exactly; zero fidelity error',
                  candidate_widths='0,1,2,3,4,6,8,12,16,20,24,30,40,50,N plus validation local budgets',
                  rankings=['mean absolute training SHAP', 'training local selection frequency at y=2', 'one random ordering'],
                  reconstruction='OLS for linear reference; ridge and XGBoost regression for tree references',
                  tree_budget='same as reference, including for reduced-width reconstructors',
                  note='heuristic upper bound on optimal global width, except independent-Gaussian linear population oracle',
                  versions=dict(python=platform.python_version(), numpy=np.__version__,
                                sklearn=sklearn.__version__, xgboost=xgb.__version__))
    (args.out / 'config.json').write_text(json.dumps(config, indent=2))
    start = time.time()
    for name, X, t in datasets():
        for seed in args.seeds:
            for N in sorted({8, X.shape[1] // 2, X.shape[1]}):
                for kind in ('logistic', 'xgb_fixed', 'xgb_scaled'):
                    path = cases / f'{name}_{seed}_{N}_{kind}.json'
                    if path.exists():
                        continue
                    result = run_case(name, X, t, seed, N, kind)
                    path.write_text(json.dumps(result, indent=2, default=lambda value: value.item()))
                    print(f'{name} seed={seed} N={N} {kind}: done ({time.time()-start:.0f}s)', flush=True)
    for key in ('local', 'curves', 'selected', 'budgets', 'oracle'):
        rows = []
        for path in sorted(cases.glob('*.json')):
            rows.extend(json.loads(path.read_text())[key])
        pd.DataFrame(rows).to_csv(args.out / f'{key}.csv', index=False)
    print('All results saved:', args.out, flush=True)


if __name__ == '__main__':
    main()
