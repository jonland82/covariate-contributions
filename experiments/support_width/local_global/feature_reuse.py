"""Feature reuse, shared local coverage, and global fidelity on the saved protocol.

Refits reference models to recover per-observation supports; reuses saved global
reconstruction curves. All shared feature rankings are learned on training only.
"""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from local_global import datasets, explanations, logits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'reuse_results'
TARGETS = ('1', '2', '3', 'rho0.5', 'rho0.8', 'rho0.95', 'abs2')


def supports(phi, specification):
    values = np.abs(phi) if specification == 'abs2' else np.maximum(phi, 0)
    if specification.startswith('rho'):
        target = float(specification[3:]) * values.sum(1)
        feasible = values.sum(1) > 0
    else:
        target = np.full(len(phi), 2. if specification == 'abs2' else float(specification))
        feasible = values.sum(1) >= target
    order = np.argsort(-values, axis=1)
    cs = np.take_along_axis(values, order, axis=1).cumsum(1)
    counts = (cs < target[:, None]).sum(1) + 1
    order = order[feasible]
    counts = counts[feasible]
    mask = np.zeros(order.shape, dtype=bool)
    i, j = np.where(np.arange(phi.shape[1])[None, :] < counts[:, None])
    mask[i, order[i, j]] = True
    return mask, values[feasible], target[feasible], float(feasible.mean())


def describe(mask, rng):
    n, N = mask.shape
    if n == 0:
        return dict(nfeasible=0, m=np.nan, effective=np.nan, reuse=np.nan,
                    jaccard=np.nan, union=0, top_frequency=np.nan), np.zeros(N)
    p = mask.mean(0)
    m = p.sum()
    D = m*m / (p@p)
    a, b = rng.integers(n, size=(2, 10000))
    keep = a != b
    a, b = a[keep], b[keep]
    jaccard = np.mean((mask[a] & mask[b]).sum(1) / (mask[a] | mask[b]).sum(1)) if len(a) else np.nan
    return dict(nfeasible=n, m=m, effective=D, reuse=m/D,
                jaccard=jaccard, union=int((p>0).sum()), top_frequency=p.max()), p


def capacity_curve(values, target, ranking):
    if not len(values):
        return np.full(len(ranking)+1, np.nan)
    return np.r_[0., (values[:, ranking].cumsum(1) >= target[:, None]).mean(0)]


def one_case(path, data):
    saved = json.loads(path.read_text())
    meta = {key: saved['selected'][0][key] for key in ('dataset', 'seed', 'N', 'model')}
    name, seed, N, kind = (meta[k] for k in ('dataset', 'seed', 'N', 'model'))
    X, t = data[name]
    train, rest = train_test_split(np.arange(len(t)), test_size=.4, stratify=t, random_state=seed)
    val, test = train_test_split(rest, test_size=.5, stratify=t[rest], random_state=seed+1)
    cols = saved['columns']
    scaler = StandardScaler().fit(X[train][:, cols])
    A, V, T = (scaler.transform(X[idx][:, cols]) for idx in (train, val, test))
    if kind == 'logistic':
        f = LogisticRegression(C=1, max_iter=5000).fit(A, t[train])
    else:
        trees = 150 if kind == 'xgb_fixed' else max(150, 25*N)
        f = xgb.XGBClassifier(n_estimators=trees, max_depth=3, learning_rate=.1,
                             subsample=.8, random_state=seed, n_jobs=4,
                             tree_method='hist').fit(A, t[train])
    phis = [explanations(f, a, A.mean(0)) for a in (A, V, T)]
    # Reconstructed reference must match the earlier run before reusing its curves.
    assert np.isclose(logits(f, T).var(), saved['selected'][0]['test_logit_variance'], rtol=2e-6)
    rng = np.random.default_rng(seed*10000+N)
    records, frequencies, coverage, diagnostics = [], [], [], []
    for target in TARGETS:
        states = [supports(phi, target) for phi in phis]
        stats = [describe(state[0], rng) for state in states]
        for split, state, (summary, p) in zip(('train','validation','test'), states, stats):
            records.append(dict(**meta, target=target, split=split,
                                feasibility=state[3], **summary))
            if target in ('1','2','3') and split != 'train':
                old = next(r for r in saved['local'] if r['split']==split and r['target']==float(target))
                assert old['nfeasible'] == summary['nfeasible']
                assert np.isclose(old['m'], summary['m'], equal_nan=True)
            for j, frequency in enumerate(p):
                frequencies.append(dict(**meta, target=target, split=split,
                                        feature=int(cols[j]), frequency=float(frequency)))
        ptr = stats[0][1]
        ranking = np.argsort(-ptr)
        curves = [capacity_curve(s[1], s[2], ranking) for s in states]
        if ptr.sum() == 0:
            continue
        k95 = int(np.searchsorted(ptr[ranking].cumsum(), .95*ptr.sum())+1)
        val_curve = curves[1]
        k_cap = int(np.flatnonzero(val_curve >= .95)[0]) if np.isfinite(val_curve).all() else None
        test_mask = states[2][0]
        ptest = stats[2][1]
        concentration = ptr / ptr.sum()
        test_concentration = ptest / ptest.sum() if ptest.sum() else np.full(N, np.nan)
        diag = dict(**meta, target=target, train_event95_k=k95,
                    val_capacity95_k=k_cap,
                    test_event_coverage=float(ptest[ranking[:k95]].sum()/ptest.sum()) if ptest.sum() else np.nan,
                    test_support_containment=float((~test_mask[:, ranking[k95:]]).all(1).mean()) if len(test_mask) else np.nan,
                    test_capacity_at_event95=float(curves[2][k95]),
                    test_capacity_at_val95=float(curves[2][k_cap]) if k_cap is not None else np.nan,
                    participation_total_variation=float(.5*np.abs(concentration-test_concentration).sum()))
        if target == '2':
            candidates = pd.DataFrame(saved['curves'])
            candidates = candidates[(candidates.ranking=='local_frequency') & (candidates.k<=k95)]
            best = candidates.sort_values('val_nmse').iloc[0]
            diag.update(global_budget_k=int(best.k), global_budget_test_nmse=float(best.test_nmse))
        diagnostics.append(diag)
        for k in range(N+1):
            coverage.append(dict(**meta, target=target, k=k,
                                 train_capacity=curves[0][k], validation_capacity=curves[1][k],
                                 test_capacity=curves[2][k]))
    return dict(metrics=records, frequencies=frequencies, diagnostics=diagnostics, coverage=coverage)


def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'cases').mkdir(exist_ok=True)
    data = {name:(X,t) for name,X,t in datasets()}
    start = time.time()
    for path in sorted((ROOT/'results/cases').glob('*.json')):
        dest = OUT/'cases'/path.name
        if dest.exists():
            continue
        result = one_case(path, data)
        dest.write_text(json.dumps(result, default=lambda v:v.item()))
        print(path.stem, f'{time.time()-start:.0f}s', flush=True)
    for key in ('metrics','frequencies','diagnostics','coverage'):
        rows = [r for path in sorted((OUT/'cases').glob('*.json'))
                for r in json.loads(path.read_text())[key]]
        pd.DataFrame(rows).to_csv(OUT/f'{key}.csv', index=False)
    print('Saved reuse analysis', OUT, flush=True)


if __name__=='__main__':
    main()
