"""Explain full-width transfer behavior; exploratory diagnostics, no test tuning.

Run: python experiments/support_width/local_global/local_transfer_diagnostics.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from local_global import HERE, datasets, explanations, logits
from local_transfer import minimum_rules


def diagnose(name, X, labels, path):
    result = json.loads(path.read_text())
    row = next(r for r in result['selected'] if r['method'] == 'sparse_transfer')
    seed, N, kind, base = (row[k] for k in ('seed', 'N', 'model', 'baseline'))
    with np.load(path.with_suffix('.npz')) as saved:
        train, val, test, cols, weights = (saved[k] for k in
                                        ('train', 'validation', 'test', 'columns', 'weights'))
        donor = saved[f'{row["metric"]}_test_donor']
        za, zt = saved['train_logits'], saved['test_logits']
        old_prediction = saved[f'sparse_transfer_{row["metric"]}_test']
    scaler = StandardScaler().fit(X[train][:, cols])
    A, T = (scaler.transform(X[idx][:, cols]) for idx in (train, test))
    if kind == 'logistic':
        model = LogisticRegression(C=1, max_iter=5000).fit(A, labels[train])
    else:
        model = xgb.XGBClassifier(
            n_estimators=150 if kind == 'xgb_fixed' else max(150, 25*N),
            max_depth=3, learning_rate=.1, subsample=.8, random_state=seed,
            n_jobs=4, tree_method='hist').fit(A, labels[train])
    if not np.allclose(logits(model, T), zt, atol=1e-6):
        raise AssertionError('Refit differs from saved reference')
    pa, pt = (explanations(model, a, A.mean(0)).astype(float) for a in (A, T))
    query_weights = minimum_rules(pt, pt.sum(1))
    reconstructed = minimum_rules(pa, pa.sum(1))
    if not np.allclose(reconstructed, weights):
        raise AssertionError('Rules differ from saved weights')
    pred = base + (weights[donor] * pt).sum(1)
    if not np.allclose(pred, old_prediction):
        raise AssertionError('Transferred predictions differ')
    variance = zt.var()
    # Exact error mechanism: training residual is zero; omitted contribution
    # changes are the only source of transfer error (up to additivity tolerance).
    omitted_drift = (1-weights[donor]) * (pt-pa[donor])
    fit_error = base + (weights * pa).sum(1) - za
    if not np.allclose(pred-zt, fit_error[donor]-omitted_drift.sum(1), atol=2e-4):
        raise AssertionError('Omitted-drift identity failed')
    covariance = np.cov(A, rowvar=False, bias=True)
    effective_rank = np.trace(covariance)**2 / np.square(covariance).sum()
    counts = (weights > 0).sum(1)
    selected = weights[donor] > 0
    union = selected | (query_weights > 0)
    intersection = selected & (query_weights > 0)
    euclidean_dist = np.square(T-A[donor]).sum(1)
    # Expected squared distance to a uniformly random training row, exactly.
    random_dist = np.square(T).sum(1) + np.square(A).sum(1).mean() - 2*T@A.mean(0)
    # Evaluate every stored rule on every test row. This averages over donors
    # exactly and separates support size from the effect of retrieval.
    all_pred = base + pt @ weights.T
    loss = np.square(all_pred-zt[:, None]) / variance
    support_matched = np.abs(counts[None, :] - counts[donor, None]) <= 1
    same_sign = np.sign(za-base)[None, :] == np.sign(zt-base)[:, None]

    def masked_loss(mask):
        eligible = mask.sum(1) > 0
        return float((np.where(mask, loss, 0).sum(1)[eligible]/mask.sum(1)[eligible]).mean())

    # This is a post-hoc diagnostic using full query explanations, not a new
    # low-cost deployment method and not validation-selected.
    nn = NearestNeighbors(n_neighbors=1, algorithm='brute', n_jobs=4).fit(pa)
    shap_donor = nn.kneighbors(pt, return_distance=False)[:, 0]
    shap_pred = base + (pt * weights[shap_donor]).sum(1)
    residual = pt.sum(1)
    coherence = np.divide(np.abs(residual), np.abs(pt).sum(1),
                          out=np.zeros(len(T)), where=np.abs(pt).sum(1)>0)
    info = dict(dataset=name, model=kind, seed=seed, N=N, metric=row['metric'],
                train_effective_rank=float(effective_rank),
                train_mean_abs_correlation=float(np.abs(covariance-np.eye(N)).sum()/(N*(N-1))),
                test_mean_support=float(selected.sum(1).mean()),
                support_fraction=float(selected.mean()),
                test_signed_coherence=float(coherence.mean()),
                neighbor_random_squared_distance_ratio=float(euclidean_dist.mean()/random_dist.mean()),
                neighbor_label_agreement=float((labels[train[donor]]==labels[test]).mean()),
                neighbor_residual_sign_agreement=float(same_sign[np.arange(len(T)), donor].mean()),
                support_jaccard=float(np.divide(intersection.sum(1), union.sum(1),
                                               out=np.ones(len(T)), where=union.sum(1)>0).mean()),
                selected_sign_flip_fraction=float(((pt*pa[donor]<0)&selected).sum()/max(1, selected.sum())),
                transfer_nmse=float(np.square(pred-zt).mean()/variance),
                omitted_drift_nmse=float(np.square(omitted_drift.sum(1)).mean()/variance),
                independent_sign_drift_nmse=float(np.square(omitted_drift).sum(1).mean()/variance),
                all_donor_mean_nmse=float(loss.mean()),
                support_matched_donor_mean_nmse=masked_loss(support_matched),
                oracle_same_residual_sign_donor_nmse=masked_loss(same_sign),
                shap_distance_transfer_nmse=float(np.square(shap_pred-zt).mean()/variance),
                transfer_accuracy=row['test_accuracy'],
                reference_accuracy=float(((zt>=0)==labels[test]).mean()))
    if kind == 'logistic':
        beta = model.coef_[0]
        missing_beta = (1-weights)*beta
        # Fixed-rule sensitivity under observed input covariance, and the
        # counterfactual diagonal covariance with identical marginal variances.
        full_var = beta @ covariance @ beta
        diag = np.diag(covariance)
        info['fixed_rule_correlated_variance_fraction'] = float(
            np.einsum('ij,jk,ik->i', missing_beta, covariance, missing_beta).mean()/full_var)
        info['fixed_rule_diagonal_variance_fraction'] = float(
            (missing_beta**2 @ diag).mean()/np.sum(beta**2*diag))
        # Exact counterfactual: randomly reflect each omitted feature change
        # independently. Expected squared transfer error is sum of squared
        # changes. This preserves magnitudes but destroys cross-feature covariance.
        linear_drift = (T-A[donor])*missing_beta[donor]
        if not np.allclose(linear_drift, omitted_drift, atol=1e-10):
            raise AssertionError('Linear drift formula failed')
    else:
        info['fixed_rule_correlated_variance_fraction'] = np.nan
        info['fixed_rule_diagonal_variance_fraction'] = np.nan
    points = pd.DataFrame(dict(dataset=name, model=kind, seed=seed,
                               squared_error=np.square(pred-zt)/variance,
                               squared_distance_ratio=euclidean_dist/random_dist,
                               support_size=selected.sum(1), coherence=coherence,
                               residual_sign_match=same_sign[np.arange(len(T)), donor],
                               label_match=labels[train[donor]]==labels[test]))
    return info, points


def main():
    source = HERE / 'transfer_results' / 'cases'
    out = HERE / 'transfer_diagnostics'
    out.mkdir(exist_ok=True)
    rows, points = [], []
    for name, X, labels in datasets():
        for path in sorted(source.glob(f'{name}_*.json')):
            case = json.loads(path.read_text())['selected'][0]
            if case['N'] != X.shape[1]:
                continue
            row, per_query = diagnose(name, X, labels, path)
            rows.append(row)
            points.append(per_query)
            print(f'{name} {row["model"]} {row["seed"]}: done', flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'cases.csv', index=False)
    queries = pd.concat(points)
    queries['distance_quartile'] = queries.groupby(['dataset', 'model', 'seed']).squared_distance_ratio.transform(
        lambda x: pd.qcut(x.rank(method='first'), 4, labels=False))
    queries.to_csv(out / 'queries.csv', index=False)
    distance_summary = queries.groupby(['dataset', 'model', 'distance_quartile']).squared_error.mean()
    distance_summary.to_csv(out / 'distance_quartiles.csv')
    summary = frame.groupby(['dataset', 'model']).mean(numeric_only=True)
    summary.to_csv(out / 'summary.csv')
    metrics = ['train_effective_rank', 'support_fraction', 'test_signed_coherence',
               'neighbor_random_squared_distance_ratio', 'neighbor_residual_sign_agreement',
               'support_jaccard', 'transfer_nmse', 'all_donor_mean_nmse',
               'support_matched_donor_mean_nmse', 'oracle_same_residual_sign_donor_nmse',
               'shap_distance_transfer_nmse', 'independent_sign_drift_nmse']
    text = ['Exploratory full-width diagnostics: 27 cases; three overlapping seeds.',
            'Reference/rule/prediction reproduction and exact omitted-drift identities checked.',
            'All-donor losses average every training donor, not a one-draw random control.',
            'Support-matched donors have count within one of the retrieved donor count.',
            'Same-residual-sign donor control uses the query reference output: diagnostic oracle.',
            'SHAP-distance retrieval uses full query explanations; diagnostic, no validation tuning.',
            'Independent-sign drift is a counterfactual expectation after independently reflecting omitted feature changes.',
            'Effective rank is trace(C)^2 / trace(C^2) on standardized training inputs.',
            'Coherence is |sum phi| / sum |phi|; low values mean strong cancellation.',
            summary[metrics].to_string(float_format=lambda x: f'{x:.4f}'),
            '\nLogistic fixed-rule omitted-variance fractions, observed vs diagonal covariance:',
            summary.loc[(slice(None), 'logistic'),
                        ['fixed_rule_correlated_variance_fraction', 'fixed_rule_diagonal_variance_fraction']].to_string(),
            '\nFull-width accuracy:',
            summary[['transfer_accuracy', 'reference_accuracy']].to_string(),
            '\nLogistic NMSE by neighbor-distance quartile (0 = closest):',
            distance_summary.loc[(slice(None), 'logistic', slice(None))].to_string()]
    report = '\n'.join(text)
    (out / 'report.txt').write_text('\n'.join(line.rstrip() for line in report.splitlines())+'\n')
    (out / 'verification.json').write_text(json.dumps(dict(cases=len(rows), checks=[
        'reference refit agreement', 'stored rule agreement', 'stored prediction agreement',
        'omitted drift identity', 'logistic linear drift identity']), indent=2))
    print('Saved:', out, flush=True)


if __name__ == '__main__':
    main()
