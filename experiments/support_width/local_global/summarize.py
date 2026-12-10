"""Build tables, a text report, and a standalone figure from the saved runs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
KEY = ['dataset', 'seed', 'N', 'model']
local = pd.read_csv(OUT / 'local.csv')
selected = pd.read_csv(OUT / 'selected.csv')
budgets = pd.read_csv(OUT / 'budgets.csv')
oracle = pd.read_csv(OUT / 'oracle.csv')
curves = pd.read_csv(OUT / 'curves.csv')
test = local[local.split == 'test'].copy()
test['target'] = test.target.astype(str)
target_rows = []
for keys, group in test.groupby(['dataset', 'model', 'N', 'target']):
    feasible = group[group.nfeasible > 0]
    target_rows.append(dict(zip(['dataset', 'model', 'N', 'target'], keys),
                            m=float(np.average(feasible.m, weights=feasible.nfeasible)) if len(feasible) else np.nan,
                            feasibility=group.feasibility.mean(), nfeasible=group.nfeasible.sum()))
target_summary = pd.DataFrame(target_rows)
target_summary.to_csv(OUT / 'target_sensitivity.csv', index=False)
full_targets = target_summary[target_summary.N == target_summary.groupby('dataset').N.transform('max')]
paired = selected.merge(test, on=KEY, suffixes=('', '_local'))
paired.to_csv(OUT / 'paired.csv', index=False)
rows = []
for (dataset, model, N), group in paired[(paired.epsilon == .05) & (paired.target == '2.0')].groupby(['dataset', 'model', 'N']):
    feasible = group[group.nfeasible > 0]
    rows.append(dict(dataset=dataset, model=model, N=N,
                     m=float(np.average(feasible.m, weights=feasible.nfeasible)) if len(feasible) else np.nan,
                     m_sd=float(group.m.std()), feasibility=group.feasibility.mean(),
                     k_mean=group.k.mean(), k_min=group.k.min(), k_max=group.k.max(),
                     k_sd=group.k.std(), test_nmse_mean=group.test_nmse.mean(),
                     test_pass_fraction=group.test_pass.mean(),
                     jaccard=group.jaccard.mean(), effective_features=group.effective_features.mean(),
                     reference_accuracy=group.reference_accuracy.mean()))
summary = pd.DataFrame(rows)
summary.to_csv(OUT / 'comparison_y2_epsilon005.csv', index=False)
full = summary[summary.N == summary.groupby('dataset').N.transform('max')].copy()
full.to_csv(OUT / 'full_width_comparison.csv', index=False)
corr = []
for (epsilon, target), group in paired.groupby(['epsilon', 'target']):
    # Average repeated splits first; at most 27 cells, not 81 independent trials.
    cell = group.groupby(['dataset', 'model', 'N']).agg(
        m=('m', 'mean'), effective_features=('effective_features', 'mean'),
        k=('k', 'mean'), nfeasible=('nfeasible', 'sum')).reset_index()
    cell = cell[cell.nfeasible >= 90]  # at least 30 feasible test rows per split on average
    for scope, subset in [('all_widths', cell), ('full_width', cell[cell.N == cell.groupby('dataset').N.transform('max')])]:
        for proxy in ('m', 'effective_features'):
            if subset[proxy].notna().sum() < 3:
                continue
            for normalized in (False, True):
                denom = subset.N if normalized else 1
                corr.append(dict(epsilon=epsilon, target=target, scope=scope,
                                 proxy=proxy, normalized=normalized, cells=len(subset),
                                 spearman=float(spearmanr(subset[proxy]/denom, subset.k/denom,
                                                         nan_policy='omit').statistic)))
pd.DataFrame(corr).to_csv(OUT / 'descriptive_correlations.csv', index=False)

lines = [
    'LOCAL ATTRIBUTION SUPPORT VERSUS GLOBAL RECONSTRUCTION WIDTH',
    '',
    '81 reference fits: three datasets, three models, three feature widths, three stratified splits.',
    '60/20/20 train/validation/test. All preprocessing and feature rankings fit on training only.',
    'Reference models fit labels; reduced models fit reference training logits (distillation).',
    'Select smallest passing k using validation only; report fidelity on untouched test data.',
    'Normalized MSE = MSE(reference logit, reduced logit) / variance(reference logit).',
    'The 5% tolerance means a target normalized logit MSE of 0.05, not 95% classification accuracy.',
    'Width is the smallest tested candidate passing validation, not the combinatorial optimum.',
    'At full width reuse the reference exactly. This guarantees a feasible endpoint.',
    '',
    'FULL-WIDTH REFERENCE MODELS: TARGET y=2, GLOBAL TOLERANCE 0.05',
    full.round(4).to_string(index=False),
    '',
    'VALIDATION-SELECTED WIDTH: TEST PASS RATE BY TOLERANCE (all 81 references)',
    selected.groupby('epsilon')[['test_pass', 'test_nmse', 'k']].mean().round(4).to_string(),
    '',
    'FULL-WIDTH LOCAL SUPPORT SENSITIVITY TO THE ATTRIBUTION TARGET',
    full_targets.pivot(index=['dataset', 'model'], columns='target', values='m').round(3).to_string(),
    '',
    'RECONSTRUCTION USING A FEATURE BUDGET ceil(validation m(y=2))',
    budgets[budgets.target.astype(str) == '2.0'].groupby(['dataset', 'model'])[
        ['budget', 'test_local_m', 'test_nmse']].mean().round(4).to_string(),
    '',
    'EXACT POPULATION CHECK: INDEPENDENT GAUSSIAN INPUTS, FROZEN LOGISTIC REFERENCE',
    'For f(X)=b+beta^T X with independent standard Gaussian X, the optimal g_S is the',
    'conditional mean; its MSE is sum(beta_j^2 for omitted j). Thus sorting beta_j^2 gives',
    'the true optimal global population width, without restricting g_S to linear functions.',
    oracle.groupby(['N', 'epsilon']).exact_population_k.agg(['mean', 'min', 'max']).round(3).to_string(),
    '',
    'DESCRIPTIVE SPEARMAN CORRELATIONS (split-averaged cells; no independence/p-value claim)',
    pd.DataFrame(corr).query("epsilon == .05 and target == '2.0'").round(4).to_string(index=False),
    '',
    'LIMITATIONS',
    '- Three overlapping random splits are a robustness check, not independent datasets.',
    '- Only three feature widths and three ranking paths per reference are searched.',
    '- Finite-sample validation selection can miss the target on test; pass rates are reported.',
    '- Local support uses positive contributions for a fixed target; fidelity measures the whole signed output.',
    '- Reconstructing the teacher is different from optimizing predictive error against true labels.',
    '- Gaussian exact population widths use the known synthetic input distribution and frozen fitted coefficients.',
]
(OUT / 'report.txt').write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines))

colors = dict(logistic='#1c4e80', xgb_fixed='#b35806', xgb_scaled='#388657')
markers = dict(breast_cancer='o', digits_ge5='s', independent60='^')
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), layout='constrained')
ypos = np.arange(len(full))
short_data = dict(breast_cancer='Cancer', digits_ge5='Digits', independent60='Independent')
short_model = dict(logistic='LR', xgb_fixed='fixed XGB', xgb_scaled='scaled XGB')
labels = [f'{short_data[r.dataset]} / {short_model[r.model]}' for _, r in full.iterrows()]
axes[0].barh(ypos-.16, full.m, height=.28, color='#b35806', label='Local mean, y=2')
axes[0].barh(ypos+.16, full.k_mean, height=.28, color='#1c4e80', label='Selected global width')
axes[0].set_yticks(ypos, labels, fontsize=8)
axes[0].invert_yaxis()
axes[0].set(xlabel='Feature count', title='Full-width models: 5% fidelity tolerance')
axes[0].legend(frameon=False, fontsize=7, loc='upper right')
for _, row in summary.iterrows():
    axes[1].scatter(row.m / row.N, row.k_mean / row.N, color=colors[row.model],
                    marker=markers[row.dataset], s=45)
axes[1].plot([0, 1], [0, 1], ':', color='gray')
axes[1].set(xlabel='Mean local support / reference width', ylabel='Selected global width / reference width',
            title='All 27 model-width combinations', xlim=(0, 1), ylim=(0, 1.05))
handles = [Line2D([], [], color=c, marker='o', linestyle='', label=short_model[m])
           for m, c in colors.items()]
handles += [Line2D([], [], color='black', marker=mark, linestyle='', label=short_data[d])
            for d, mark in markers.items()]
axes[1].legend(handles=handles, frameon=False, fontsize=6, loc='lower right', ncol=2)
o = oracle[oracle.epsilon == .05].groupby('N').exact_population_k.mean()
l = target_summary[(target_summary.dataset == 'independent60') &
                   (target_summary.model == 'logistic') & (target_summary.target == '2.0') &
                   (target_summary.nfeasible >= 90)].set_index('N').m
axes[2].plot(o.index, o.values, '-o', label='Exact optimal population width')
axes[2].plot(l.index, l.values, '-o', label='Mean local support, y=2')
axes[2].set(xlabel='Reference feature count N', ylabel='Feature count',
            title='Gaussian inputs, logistic reference')
axes[2].legend(frameon=False, fontsize=8)
for ax in axes:
    ax.spines[['top', 'right']].set_visible(False)
    ax.title.set_fontsize(10)
fig.savefig(OUT / 'local_global_comparison.png', dpi=170)
fig.savefig(OUT / 'local_global_comparison.pdf')
plt.close(fig)
