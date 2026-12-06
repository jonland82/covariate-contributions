"""Build compact vector figures and a table from saved independent-list data."""
import numpy as np
import matplotlib.pyplot as plt
from random_subset_support import DATA, NOTE_ASSETS, N_VALUES, REPETITIONS, summarize, make_figures


def main():
    NOTE_ASSETS.mkdir(parents=True, exist_ok=True)
    with np.load(DATA / 'simulation_data.npz') as data:
        assert np.array_equal(data['N_values'], N_VALUES)
        counts, probabilities, rates, means, feasible = summarize(data['outcomes'])
    for name, fig in make_figures(probabilities, rates, means, counts, compact=True):
        if name == 'probability_support_three_by_N':
            plt.close(fig)
            continue
        fig.savefig(NOTE_ASSETS / f'note_{name}.pdf')
        plt.close(fig)
    rows = []
    for n in [3, 4, 5, 6, 7, 8, 10, 20, 30, 40, 50]:
        ni = n - 1
        mean = f'${means[ni]:.3f}$' if feasible[ni] else '---'
        p3 = f'${100 * probabilities[ni, 3]:.2f}\\%$' if feasible[ni] else '---'
        rows.append(f'${n}$ & ${feasible[ni]}$ & ${100 * rates[ni]:.1f}\\%$ & {mean} & {p3} ' + r'\\')
    table = (r'\begin{tabular}{@{}rrccc@{}}' + '\n' + r'\toprule' + '\n'
             + r'Candidates $N$ & Feasible / 1,000 & Feasibility & Mean $c^\star$ & $\Pr(c^\star=3\mid F_N)$ \\' + '\n'
             + r'\midrule' + '\n' + '\n'.join(rows) + '\n'
             + r'\bottomrule' + '\n' + r'\end{tabular}' + '\n')
    (NOTE_ASSETS / 'note_table.tex').write_text(table)
    print('Generated two vector figures and the numerical table from saved outcomes.')


if __name__ == '__main__':
    main()
