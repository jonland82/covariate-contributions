"""Known-predictor controls matching the local-transfer theorem assumptions.

Run: python experiments/support_width/local_global/local_transfer_population.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from local_global import HERE
from local_transfer import minimum_rules


def evaluate(bank, query, beta):
    pa, pt = bank * beta, query * beta
    weights = minimum_rules(pa, pa.sum(1))
    donor = NearestNeighbors(n_neighbors=1, algorithm='brute', n_jobs=4).fit(bank).kneighbors(
        query, return_distance=False)[:, 0]
    pred = (pt * weights[donor]).sum(1)
    target = pt.sum(1)
    missing = (1-weights[donor])*beta
    error = pred-target
    drift = -(missing*(query-bank[donor])).sum(1)
    if not np.allclose(error, drift, atol=1e-9):
        raise AssertionError('Pointwise transfer identity failed')
    if not np.allclose((weights*pa).sum(1), pa.sum(1), atol=1e-9):
        raise AssertionError('Training interpolation failed')
    if not np.all(np.abs(error) <= np.linalg.norm(missing, axis=1)*np.linalg.norm(query-bank[donor], axis=1)+1e-9):
        raise AssertionError('Pointwise sensitivity bound failed')
    norm2 = np.square(query).sum(1)
    donor_norm2 = np.square(bank[donor]).sum(1)
    perpendicular = np.maximum(norm2 - np.square((query*bank[donor]).sum(1))/donor_norm2, 0)
    counts = (weights>0).sum(1)
    return dict(mse=float(np.square(error).mean()),
                zero_predictor_mse=float(np.square(target).mean()),
                prediction_second_moment=float(np.square(pred).mean()),
                mean_query_support=float(counts[donor].mean()),
                max_library_support=int(counts.max()),
                support_fraction=float(counts[donor].mean()/bank.shape[1]),
                symmetry_rhs=float((np.square(missing).sum(1)*perpendicular/(bank.shape[1]-1)).mean()))


def main():
    out = HERE / 'transfer_population_rules'
    out.mkdir(exist_ok=True)
    cases = out / 'cases'
    cases.mkdir(exist_ok=True)
    config = dict(seed=20261211, replicates=8, nquery=1024,
                  gaussian_widths=[32, 64, 128, 256, 512], gaussian_library_sizes=[256, 1024],
                  low_dimensional_width=30, intrinsic_dimensions=[1, 2, 4],
                  low_dimensional_library_sizes=[16, 32, 64, 128, 256, 512],
                  gaussian_predictor='sum(x)/sqrt(N), population variance one',
                  latent_distribution='Uniform([-1,1]^d), X=UZ, orthonormal U',
                  latent_predictor='beta=sqrt(3)*U[:,0]+3*v, unit v orthogonal to U; population variance one',
                  retrieval='Euclidean nearest library row; exact per-row bounded-weight minimum support',
                  note='Known frozen predictors; independent library and query; no fitted labels or metric selection')
    config_path = out / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Use a new directory when changing the protocol')
    config_path.write_text(json.dumps(config, indent=2))
    for rep in range(config['replicates']):
        for N in config['gaussian_widths']:
            for n in config['gaussian_library_sizes']:
                path = cases / f'gaussian_{rep}_{N}_{n}.json'
                if path.exists():
                    continue
                rng = np.random.default_rng(np.random.SeedSequence([config['seed'], 0, rep, N, n]))
                bank, query = rng.normal(size=(n, N)), rng.normal(size=(config['nquery'], N))
                result = evaluate(bank, query, np.ones(N)/np.sqrt(N))
                path.write_text(json.dumps(dict(family='gaussian', replicate=rep, N=N, d=N, n=n, **result), indent=2))
        for d in config['intrinsic_dimensions']:
            N = config['low_dimensional_width']
            rng = np.random.default_rng(np.random.SeedSequence([config['seed'], 1, rep, d]))
            U, _ = np.linalg.qr(rng.normal(size=(N, d)))
            bank = rng.uniform(-1, 1, size=(max(config['low_dimensional_library_sizes']), d)) @ U.T
            query = rng.uniform(-1, 1, size=(config['nquery'], d)) @ U.T
            normal = rng.normal(size=N)
            normal -= U @ (U.T @ normal)
            normal /= np.linalg.norm(normal)
            beta = np.sqrt(3)*U[:, 0] + 3*normal
            for n in config['low_dimensional_library_sizes']:
                path = cases / f'latent_{rep}_{d}_{n}.json'
                if path.exists():
                    continue
                result = evaluate(bank[:n], query, beta)
                if d == 1 and result['mse'] > 1e-18:
                    raise AssertionError('Exact-line transfer failed')
                # A valid uniform small-ball constant for the latent cube.
                c = (4*np.sqrt(d))**(-d)
                from math import gamma
                result['risk_upper_bound'] = float(np.square(beta).sum()*gamma(1+2/d)/(c*n)**(2/d))
                path.write_text(json.dumps(dict(family='latent', replicate=rep, N=N, d=d, n=n, **result), indent=2))
        print(f'Population replicate {rep+1}/{config["replicates"]}: done', flush=True)
    rows = [json.loads(p.read_text()) for p in sorted(cases.glob('*.json'))]
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'cases.csv', index=False)
    grouping = ['family', 'N', 'd', 'n']
    summary = frame.groupby(grouping).mean(numeric_only=True).drop(columns='replicate')
    for metric in ('mse', 'support_fraction', 'mean_query_support'):
        summary[metric+'_min'] = frame.groupby(grouping)[metric].min()
        summary[metric+'_max'] = frame.groupby(grouping)[metric].max()
    summary.to_csv(out / 'summary.csv')
    checks = dict(cases=len(rows), checks=['exact library interpolation', 'minimum-support capacity witnesses',
        'pointwise omitted-drift identity', 'pointwise sensitivity bound', 'exact-line transfer'])
    (out / 'verification.json').write_text(json.dumps(checks, indent=2))
    report = summary.to_string(float_format=lambda x:f'{x:.6g}')
    (out / 'report.txt').write_text('\n'.join(line.rstrip() for line in report.splitlines())+'\n')
    print('Saved:', out, flush=True)


if __name__ == '__main__':
    main()
