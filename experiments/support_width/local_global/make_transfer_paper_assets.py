"""Build the integrated transfer paper's tables and figures from saved results."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from local_global import HERE

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'papers' / 'local_support_transfer' / 'assets'
DATASETS = ['breast_cancer', 'digits_ge5', 'independent60']
NAMES = dict(breast_cancer='Breast cancer', digits_ge5='Digits', independent60='Independent')
MODELS = ['logistic', 'xgb_fixed', 'xgb_scaled']
MODEL_NAMES = dict(logistic='Logistic', xgb_fixed='XGB fixed', xgb_scaled='XGB scaled')
COLORS = ['#008577', '#BC861A', '#738296']


def save(fig, stem):
    fig.savefig(OUT / f'{stem}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{stem}.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    selected = pd.read_csv(HERE / 'transfer_results' / 'selected.csv')
    full = selected[selected.N == selected.groupby('dataset').N.transform('max')]
    mean = full.groupby(['dataset', 'model', 'method']).mean(numeric_only=True)
    lines = [r'\begin{tabular}{llrrrrrr}', r'\toprule',
             r'Dataset & Model & $\bar k$ & Transfer & Copy & Shared & Acc. & Ref.\\', r'\midrule']
    for dataset in DATASETS:
        for model in MODELS:
            sparse = mean.loc[(dataset, model, 'sparse_transfer')]
            copy = mean.loc[(dataset, model, 'neighbor_copy')]
            shared = mean.loc[(dataset, model, 'shared_linear')]
            reference = mean.loc[(dataset, model, 'reference')]
            lines.append(f'{NAMES[dataset]} & {MODEL_NAMES[model]} & {sparse.test_mean_support:.2f} & '
                         f'{sparse.test_nmse:.3f} & {copy.test_nmse:.3f} & {shared.test_nmse:.3f} & '
                         f'{100*sparse.test_accuracy:.1f} & {100*reference.test_accuracy:.1f}'+r'\\')
        if dataset != DATASETS[-1]:
            lines.append(r'\addlinespace')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT / 'benchmark_table.tex').write_text('\n'.join(lines)+'\n')

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for axis, dataset in zip(axes, DATASETS):
        x = np.arange(len(MODELS))
        for offset, (method, label, color) in enumerate(zip(
                ['sparse_transfer', 'neighbor_copy', 'shared_linear'],
                ['Transferred rule', 'Neighbor logit', 'Shared linear'], COLORS)):
            values = [mean.loc[(dataset, model, method)].test_nmse for model in MODELS]
            errors = []
            for model, value in zip(MODELS, values):
                sample = full[(full.dataset==dataset)&(full.model==model)&(full.method==method)].test_nmse
                errors.append((value-sample.min(), sample.max()-value))
            axis.bar(x+(offset-1)*.25, values, width=.24, color=color, label=label,
                     yerr=np.array(errors).T, capsize=2, error_kw={'linewidth':.7})
        axis.set(xticks=x, xticklabels=['Logistic', 'XGB\nfixed', 'XGB\nscaled'], title=NAMES[dataset],
                 ylabel='Test logit NMSE')
        axis.grid(axis='y', alpha=.18)
        axis.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.04), frameon=False)
    fig.tight_layout(rect=(0,0,1,.93))
    save(fig, 'benchmark_comparison')

    diagnostics = pd.read_csv(HERE / 'transfer_diagnostics' / 'summary.csv')
    lines = [r'\begin{tabular}{lrrrrr}', r'\toprule',
             r'Dataset & Eff. rank & Jaccard & Nearest & Matched random & SHAP route\\', r'\midrule']
    for dataset in DATASETS:
        r = diagnostics[(diagnostics.dataset==dataset)&(diagnostics.model=='logistic')].iloc[0]
        lines.append(f'{NAMES[dataset]} & {r.train_effective_rank:.2f} & {r.support_jaccard:.3f} & '
                     f'{r.transfer_nmse:.3f} & {r.support_matched_donor_mean_nmse:.3f} & '
                     f'{r.shap_distance_transfer_nmse:.3f}'+r'\\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT / 'diagnostic_table.tex').write_text('\n'.join(lines)+'\n')

    population = pd.read_csv(HERE / 'transfer_population_rules' / 'summary.csv')
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    for index, (n, color) in enumerate(zip((256, 1024), COLORS)):
        data = population[(population.family=='gaussian')&(population.n==n)].sort_values('N')
        axes[0].plot(data.N, data.mse, '-o', color=color, label=f'n = {n}', markersize=3)
        axes[0].fill_between(data.N, data.mse_min, data.mse_max, color=color, alpha=.12)
        axes[1].plot(data.N, 100*data.support_fraction, '-o', color=color, label=f'n = {n}', markersize=3)
    axes[0].axhline(1, color='#555555', linestyle='--', linewidth=1, label='Zero-predictor population MSE')
    axes[0].set(xscale='log', xlabel='Gaussian width N', ylabel='Population-normalized MSE', title='Dense independent signal')
    axes[0].legend(fontsize=6.5, loc='lower right')
    axes[1].set(xscale='log', xlabel='Gaussian width N', ylabel='Mean retained features (%)', title='Vanishing retained fraction')
    axes[1].legend(frameon=False, fontsize=7)
    for d, color in zip((2, 4), COLORS):
        data = population[(population.family=='latent')&(population.d==d)].sort_values('n')
        axes[2].plot(data.n, data.mse, '-o', color=color, label=f'd = {d}', markersize=3)
        axes[2].fill_between(data.n, data.mse_min, data.mse_max, color=color, alpha=.12)
    axes[2].set(xscale='log', yscale='log', xlabel='Library size n', ylabel='Population-normalized MSE', title='Low-dimensional support')
    axes[2].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=.18)
    fig.tight_layout()
    save(fig, 'population_controls')

    lines = [r'\begin{tabular}{rrrrr}', r'\toprule',
             r'$N$ & $n$ & Mean MSE & Replicate range & Mean support\\', r'\midrule']
    for n in (256, 1024):
        for N in (32, 128, 512):
            r = population[(population.family=='gaussian')&(population.n==n)&(population.N==N)].iloc[0]
            lines.append(f'{N} & {n} & {r.mse:.3f} & [{r.mse_min:.3f}, {r.mse_max:.3f}] & '
                         f'{r.mean_query_support:.2f}'+r'\\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT / 'population_table.tex').write_text('\n'.join(lines)+'\n')
    print('Saved paper assets:', OUT)


if __name__ == '__main__':
    main()
