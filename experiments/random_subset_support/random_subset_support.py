"""Independent-list minimum-support experiment (historical directory name)."""
from pathlib import Path
import csv
import json
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

EXPERIMENT = Path(__file__).resolve().parent
OUTPUT = EXPERIMENT / 'results'
DATA = OUTPUT / 'data'
FIGURES = OUTPUT / 'figures'
NOTE_ASSETS = OUTPUT / 'note_assets'
SEED = 20261205
B = 1.0
Y = 2.4
N_VALUES = np.arange(1, 51)
REPETITIONS = 1000


def simulate():
    rng = np.random.default_rng(SEED)
    # Zero denotes an infeasible list, not a zero-support reproduction.
    outcomes = np.zeros((len(N_VALUES), REPETITIONS), dtype=np.int16)
    candidates = {}
    for ni, n in enumerate(N_VALUES):
        x = rng.uniform(0, B, (REPETITIONS, n))
        candidates[f'x_N{n}'] = x
        selected = np.sort(x, axis=1)[:, ::-1]
        cumulative = np.cumsum(selected, axis=1)
        rows = np.flatnonzero(cumulative[:, -1] >= Y)
        c = np.argmax(cumulative[rows] >= Y, axis=1) + 1
        outcomes[ni, rows] = c
        # Check minimality and an explicit exact reproduction.
        previous = np.where(c > 1, cumulative[rows, np.maximum(c - 2, 0)], 0)
        last_weight = (Y - previous) / selected[rows, c - 1]
        assert np.all(previous < Y)
        assert np.all(cumulative[rows, c - 1] >= Y)
        assert np.all((last_weight > 0) & (last_weight <= 1 + 1e-12))
        assert np.allclose(previous + last_weight * selected[rows, c - 1], Y)
    return outcomes, candidates


def summarize(outcomes):
    counts = np.array([np.bincount(row[row > 0], minlength=max(N_VALUES) + 1)
                       for row in outcomes])
    feasible = counts.sum(axis=1)
    probabilities = np.divide(counts, feasible[:, None],
                              out=np.full(counts.shape, np.nan),
                              where=feasible[:, None] > 0)
    rates = feasible / outcomes.shape[1]
    means = (probabilities * np.arange(counts.shape[1])).sum(axis=1)
    assert np.allclose(probabilities[feasible > 0].sum(axis=1), 1)
    assert counts[:, :math.ceil(Y / B)].sum() == 0
    return counts, probabilities, rates, means, feasible


def exact_feasibility(n):
    """Irwin-Hall tail for n independent Uniform(0,B) values."""
    theta = Y / B
    if n <= theta:
        return 0.0
    cdf = sum((-1)**j * math.comb(n, j) * (theta - j)**n
              for j in range(math.floor(theta) + 1)) / math.factorial(n)
    return max(0.0, min(1.0, 1 - cdf))


def make_figures(probabilities, rates, means, counts, compact=False):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8 if compact else 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    width = 6.7 if compact else 11
    support_max = int(np.flatnonzero(counts.sum(axis=0))[-1])
    cmap = plt.get_cmap('Blues').copy()
    cmap.set_bad('#e6e8ec')
    fig, axes = plt.subplots(1, 2, figsize=(width, width * .39), layout='constrained')
    im = axes[0].imshow(np.ma.masked_invalid(probabilities[:, 3:support_max + 1].T),
                        origin='lower', aspect='auto', interpolation='nearest',
                        extent=(N_VALUES[0] - .5, N_VALUES[-1] + .5, 2.5, support_max + .5), cmap=cmap, vmin=0, vmax=1)
    axes[0].set(title='Support distribution given feasibility',
                xlabel='Candidate count N', ylabel='Minimum support c*')
    axes[0].set_yticks(range(3, support_max + 1))
    fig.colorbar(im, ax=axes[0], shrink=.8, ticks=[0, .5, 1])
    axes[1].plot(N_VALUES, means, color='#1c4e80', marker='o', markersize=3,
                 label=f'{REPETITIONS:,} repetitions per N')
    axes[1].axhline(math.ceil(Y / B), color='#687385', linestyle='--',
                    linewidth=1, label='Lower bound = 3')
    axes[1].set(title='Conditional mean support', xlabel='Candidate count N',
                ylabel='Mean c*', xlim=(3, N_VALUES[-1]))
    axes[1].legend(frameon=False, fontsize=7 if compact else 9)
    axes[1].grid(axis='y', alpha=.2)
    yield 'support_by_N', fig
    fig, axes = plt.subplots(1, 2, figsize=(width, width * .38), layout='constrained')
    ax = axes[0]
    ax.plot(N_VALUES, rates, color='#1c4e80', marker='o', markersize=2,
            label=f'{REPETITIONS:,} lists per N')
    ax.plot(N_VALUES, [exact_feasibility(int(n)) for n in N_VALUES], '--',
            color='#111827', label='Exact probability')
    ax.set(title='Feasibility', xlabel='Candidate count N', ylabel='Feasible fraction',
           xlim=(1, N_VALUES[-1]), ylim=(-.025, 1.025))
    ax.legend(frameon=False, loc='lower right', fontsize=7 if compact else 9)
    axes[1].plot(N_VALUES, probabilities[:, 3], color='#1c4e80', marker='o', markersize=2)
    axes[1].set(title='Three candidates suffice, given feasibility', xlabel='Candidate count N',
                ylabel=r'$\Pr(c^\star=3\mid F_N)$', xlim=(3, N_VALUES[-1]), ylim=(-.025, 1.025))
    for ax in axes:
        ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'])
        ax.grid(axis='y', alpha=.2)
    yield 'feasibility_by_N', fig

    fig, ax = plt.subplots(figsize=(width, width * .5), layout='constrained')
    ax.plot(N_VALUES, probabilities[:, 3], color='#1c4e80', marker='o', markersize=3)
    ax.set(title='Probability that three candidates suffice, given feasibility',
           xlabel='Candidate count N', ylabel=r'$\Pr(c^\star=3\mid F_N)$',
           xlim=(3, N_VALUES[-1]), ylim=(-.025, 1.025))
    ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'])
    ax.grid(axis='y', alpha=.2)
    yield 'probability_support_three_by_N', fig


def main():
    for directory in (DATA, FIGURES):
        directory.mkdir(parents=True, exist_ok=True)
    outcomes, candidates = simulate()
    counts, probabilities, rates, means, feasible = summarize(outcomes)
    np.savez_compressed(DATA / 'simulation_data.npz', outcomes=outcomes,
                        N_values=N_VALUES, **candidates)
    metadata = {'seed': SEED, 'B': B, 'y': Y, 'N_values': N_VALUES.tolist(),
                'repetitions_per_N': REPETITIONS, 'total_lists': int(outcomes.size),
                'sampling': 'Fresh independent Uniform(0,B) list every repetition.',
                'outcome_codes': {'0': 'infeasible list', 'positive': 'c*'},
                'aggregation': 'Per-N summaries; support conditions only on list feasibility.'}
    (DATA / 'parameters.json').write_text(json.dumps(metadata, indent=2) + '\n')
    with (DATA / 'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['N', 'attempted_lists', 'feasible_lists', 'feasibility_rate',
                         'mean_c_star_given_feasible'])
        for ni, n in enumerate(N_VALUES):
            writer.writerow([n, REPETITIONS, feasible[ni], rates[ni],
                             '' if np.isnan(means[ni]) else means[ni]])
    with (DATA / 'distributions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['N', 'c_star', 'probability_given_feasible'])
        for ni, n in enumerate(N_VALUES):
            for c in range(3, max(N_VALUES) + 1):
                p = probabilities[ni, c]
                writer.writerow([n, c, '' if np.isnan(p) else p])
    with PdfPages(FIGURES / 'experiment_plots.pdf') as pdf:
        for name, fig in make_figures(probabilities, rates, means, counts):
            fig.savefig(FIGURES / f'{name}.png', dpi=190)
            pdf.savefig(fig)
            plt.close(fig)
    for ni, n in enumerate(N_VALUES):
        print(f'N={n:2d}: feasible={feasible[ni]}/{REPETITIONS}; mean c*={means[ni]:.4f}')


if __name__ == '__main__':
    main()
