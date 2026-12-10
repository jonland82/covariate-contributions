# Independent-candidate minimum-support experiment

The standalone report is [Minimum Support for Independent Random Candidates](../../papers/random_subset_support_note/random_subset_support_note.pdf), by **J. R. Landers**. The directory and source filenames retain their historical names.

## Reproduce

Run from the repository root with Python 3.10 or later:

```sh
python -m pip install -r experiments/random_subset_support/requirements.txt
python experiments/random_subset_support/random_subset_support.py
python experiments/random_subset_support/write_experiment_note_assets.py
python experiments/random_subset_support/exact_support_theory.py
python scripts/build_papers.py random_subset_support_note
```

The exact-theory script is optional for the paper build. The simulation uses seed `20261205`. The asset script reads saved outcomes without resampling. The build helper compiles the note twice to resolve cross-references.

## Notation and design

- `N = 1, ..., 50` is the number of available candidate values.
- For each `N`, generate 1,000 independent fresh lists, with each `x_i` independently uniform on `[0, B]`, where `B = 1`. This gives 50,000 lists.
- Fix target `y = 2.4`. A list is feasible exactly when `sum(x) >= y`: weights in `[0, 1]` can then reproduce `y` exactly.
- `c*` is the fewest positive weights needed. Sort a feasible list descending and find the first prefix sum reaching `y`. Set preceding weights to one, trim the last weight, and set remaining weights to zero. The simulation verifies minimality and exact reproduction numerically.
- Feasibility uses all 1,000 lists per `N`. Support distributions and means use only the feasible lists at that `N`; they are undefined when none succeed.

There is no separate parent pool, subset-size `k`, initially assigned weight vector, repeated subset sampling, or average across candidate counts. A random set of distinct entries from an iid pool has the same joint value distribution as a fresh iid list of that size, before conditioning on the pool. Direct list generation therefore addresses the population question with one candidate-count parameter.

## Recorded outputs

Paths are relative to this experiment directory.

| File | Contents |
| --- | --- |
| [results/figures/support_by_N.png](results/figures/support_by_N.png) | Conditional support heatmap and mean versus candidate count |
| [results/figures/feasibility_by_N.png](results/figures/feasibility_by_N.png) | Feasibility and conditional probability of support three |
| [results/figures/probability_support_three_by_N.png](results/figures/probability_support_three_by_N.png) | Standalone plot of the conditional probability of support three |
| [results/figures/experiment_plots.pdf](results/figures/experiment_plots.pdf) | All three figures as a vector PDF |
| [results/data/summary.csv](results/data/summary.csv) | List counts, feasibility rates, and conditional mean support |
| [results/data/distributions.csv](results/data/distributions.csv) | Conditional probabilities; empty fields are undefined |
| [results/data/simulation_data.npz](results/data/simulation_data.npz) | All candidate lists and outcomes |
| [results/data/parameters.json](results/data/parameters.json) | Settings and aggregation convention |
| [results/note_assets/](results/note_assets/) | Compact vector figures and generated LaTeX table |

In the raw archive, `outcomes` has axes `(N, repetition)` and shape `(50, 1000)`. Zero denotes an infeasible list, and positive integers denote `c*`. `N_values` records the candidate-count axis. Arrays `x_N1`, ..., `x_N50` store the actual lists, each with shape `(1000, N)`.

## Interpretation and limits

The lower bound is `ceil(y/B) = 3`. Counts one and two cannot succeed; their conditional distributions are undefined. At `N = 3`, 33 of 1,000 lists succeed and each has `c* = 3`. The observed conditional mean peaks at approximately 3.878 at `N = 7`, then broadly declines with sampling fluctuations. This differs from the exact population maximum at `N = 6` because the empirical estimates contain sampling noise. At `N = 8`, 978 lists succeed. At `N = 20`, 95.2% have `c* = 3` and the conditional mean is 3.048. At `N = 50`, all 1,000 lists have `c* = 3`; this does not establish that the population mean equals three.

Conditioning explains the initial rise: small feasible lists must contain unusually large values, while larger lists can succeed using more smaller values. Adding candidates to any particular feasible list cannot increase its minimum support.

Lists are independent across repetitions and candidate counts. Even with 1,000 repetitions, estimates contain sampling noise, particularly when feasibility is rare. These are descriptive summaries without confidence intervals or significance claims. Empirical feasibility of 100% does not imply population certainty.

## Exact population calculation

Run `python experiments/random_subset_support/exact_support_theory.py` to compute the uniform-candidate population distribution and conditional mean using exact rational arithmetic. It reads saved simulation outcomes for comparison and does not resample them. Its derivation uses `n` for the candidate count represented by `N` in the paper.

- [Theory compared with simulation](results/figures/exact_support_theory_comparison.png)
- [Exact probabilities and means through N = 100](results/data/exact_support_theory.csv)
- [Global-maximum certificate](results/data/exact_support_peak_certificate.json)

For independent uniform candidates with `y/B = 2.4`, the conditional mean has its unique global maximum at `N = 6`, with exact value `1043958449 / 269068500`, approximately `3.8798984`. The certificate combines exact comparisons over `3 <= N <= 20` with an analytical upper bound valid for every `N >= 21`. The excess mean satisfies `m_N - 3 ~ (9/2)(4/5)^N`. A unique global maximum does not by itself establish only one turning point.

This theory matches the new independent-list design, with support conditioning only on the list's own feasibility. Finite simulation summaries fluctuate around the population quantities. Novelty is **not established**: the calculation uses classical methods for linear combinations of uniform order statistics; see [Diniz, de Souza e Silva, and Gail](https://doi.org/10.1287/ijoc.14.2.124.121).
