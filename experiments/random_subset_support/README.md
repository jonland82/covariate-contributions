# Random-subset minimum-support experiment

The standalone report is [Minimum Support under Random Candidate Selection](../../papers/random_subset_support_note.pdf), by **J. R. Landers** (four pages).

## Reproduce

Run from the repository root with Python 3.10 or later:

```sh
python -m pip install -r experiments/random_subset_support/requirements.txt
python experiments/random_subset_support/random_subset_support.py
python experiments/random_subset_support/write_experiment_note_assets.py
python scripts/build_papers.py random_subset_support_note
```

The simulation uses random seed `20261205`. The asset script reads saved simulation outcomes without resampling. The build helper compiles the note twice and resolves its cross-references.

## Notation and design

- `N` is the number of candidate values `x_i` in an original list: 20, 50, 100, or 200.
- Generate 100 independent original lists for each `N`, with each `x_i` independently uniform on `[0, 1]`. The upper bound is `B = 1`.
- Fix target `y = 2.4`. For each feasible original list, set every original weight `w_i = y / sum(x)`, so the weighted sum equals `y` and weights are in `[0, 1]`. Record infeasible original lists separately.
- `k` is the number of entries randomly selected from an original list. For every `k = 1, ..., 20`, draw 200 uniform subsets per feasible original list, without replacement within each draw. Independent continuous random keys implement uniform subset selection.
- A selection `S` is feasible exactly when the selected unweighted values sum to at least `y`.
- `c*` is the fewest selected values needed to reproduce `y`. Sort a feasible selection descending and find the first prefix sum reaching `y`. The script checks minimality and the last reassigned weight numerically.

The distributions condition on selection feasibility and original-list feasibility. Feasibility rates use all selection trials attempted from feasible original lists. All 400 original lists were feasible in the recorded run. At each `k`, the across-`N` distribution is the arithmetic mean of the four per-`N` conditional distributions. It is undefined if any of those distributions has no feasible trials.

## Recorded outputs

All paths below are relative to this experiment directory.

| File | Contents |
| --- | --- |
| [results/figures/distributions_by_N.png](results/figures/distributions_by_N.png) | Four distribution heatmaps, one for each original-list size |
| [results/figures/average_distribution_across_N.png](results/figures/average_distribution_across_N.png) | Equal-weight average distribution and conditional means |
| [results/figures/feasibility_by_k.png](results/figures/feasibility_by_k.png) | Feasibility rates and independent uniform-sum benchmark |
| [results/figures/experiment_plots.pdf](results/figures/experiment_plots.pdf) | All three figures as a vector PDF |
| [results/data/summary.csv](results/data/summary.csv) | Trial counts, feasibility rates, and conditional mean support |
| [results/data/distributions.csv](results/data/distributions.csv) | All conditional probabilities; empty fields are undefined |
| [results/data/simulation_data.npz](results/data/simulation_data.npz) | Original candidate lists and all trial outcomes |
| [results/data/parameters.json](results/data/parameters.json) | Settings and aggregation convention |
| [results/note_assets/](results/note_assets/) | Compact vector figures and generated LaTeX table |

In the raw NumPy archive, outcome codes are `-1` for an infeasible original list, `0` for an infeasible selection, and positive integers for `c*`. The outcome axes are `N`, original-list repetition, `k`, trial; axis values are included. Candidate arrays are named `x_N20`, `x_N50`, `x_N100`, and `x_N200`.

## Interpretation and limits

With `B = 1` and `y = 2.4`, subsets of size one or two cannot succeed. Their conditional support distributions are undefined, not zero-support outcomes. Every feasible size-three selection has `c* = 3`, although only about 3.67% succeed. The conditional mean initially rises before declining toward the lower bound of three. By `k = 8`, about 97.56% of selections are feasible; at `k = 20`, the equally weighted mean support is about 3.056.

Before conditioning on original-list feasibility, this independent uniform model gives the same population law for a random `k`-subset for every `N >= k`. The observed differences across `N` do not establish a systematic population effect.

Trials from the same original list share candidate values. They are not independent new lists for uncertainty estimates. In particular, at `N = k = 20`, every trial selects the entire original list. These are descriptive Monte Carlo results without confidence intervals or significance claims.
