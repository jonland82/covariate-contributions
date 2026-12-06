# Covariate Contributions

Research by **J. R. Landers** on exact sparse reproduction of bounded nonnegative weighted sums, minimum support under random selection, and connections to Boolean feature pruning.

## Manuscripts

| Paper | Source | PDF | Pages |
| --- | --- | --- | --- |
| Exact Sparse Reproduction of Bounded Nonnegative Weighted Sums | [LaTeX](papers/exact_sparsification.tex) | [PDF](papers/exact_sparsification.pdf) | 3 |
| Understanding and Computing the Minimum Support c* | [LaTeX](papers/c_star_companion_note.tex) | [PDF](papers/c_star_companion_note.pdf) | 3 |
| Scalar Capacity and Feature Pruning | [LaTeX](papers/feature_pruning_bridge.tex) | [PDF](papers/feature_pruning_bridge.pdf) | 3 |
| Minimum Support for Independent Random Candidates | [LaTeX](papers/random_subset_support_note.tex) | [PDF](papers/random_subset_support_note.pdf) | 3 |

The main paper establishes the capacity criterion and optimal finite selection. The companion explains the calculation with a worked example. The feature-pruning note connects scalar selection to Fourier influence. The experiment note contains formalism, commented pseudocode, results, figures, and discussion.

## Repository layout

```text
papers/                              Manuscript sources and finished PDFs
references/                          External reference material
experiments/
  random_subset_support/
    README.md                        Experiment design and interpretation
    requirements.txt                 Recorded Python dependency versions
    random_subset_support.py         Simulation and full-size plots
    write_experiment_note_assets.py  Compact figures and table for the note
    results/
      data/                          CSV summaries, settings, raw outcomes
      figures/                       Full-size PNG plots and combined PDF
      note_assets/                   Vector figures and generated LaTeX table
scripts/
  build_papers.py                    Build all papers, or selected papers
```

LaTeX intermediates and Python caches are ignored. Finished PDFs and recorded experimental results are versioned. The default branch is **`master`**.

## Experiment and plots

In the experiment, `N` is the number of independently generated candidate values, and `c*` is the fewest needed to reproduce a fixed target using weights in `[0, 1]`. There is one candidate-count parameter and no separate subset-sampling stage.

The recorded run uses `B = 1`, target `y = 2.4`, and `N = 1, ..., 20`. It generates 100 fresh independent lists for each `N`: **2,000 lists**, with seed `20261205`.

- [Support distribution and conditional mean](experiments/random_subset_support/results/figures/support_by_N.png)
- [Feasibility rates](experiments/random_subset_support/results/figures/feasibility_by_N.png)
- [All plots as a PDF](experiments/random_subset_support/results/figures/experiment_plots.pdf)
- [Numerical summary](experiments/random_subset_support/results/data/summary.csv) and [full distributions](experiments/random_subset_support/results/data/distributions.csv)
- [Experiment instructions and limitations](experiments/random_subset_support/README.md)

At `N = 8`, 99 of 100 lists are feasible. At `N = 20`, all 100 lists have `c* = 3`, the lower bound. The conditional mean initially rises and then trends downward with sampling fluctuations. Conditional support distributions exclude infeasible lists, so they must be interpreted alongside feasibility rates; only three lists succeed at `N = 3`.

## Reproduce the experiment

Use Python 3.10 or later. From the repository root:

```sh
python -m pip install -r experiments/random_subset_support/requirements.txt
python experiments/random_subset_support/random_subset_support.py
python experiments/random_subset_support/write_experiment_note_assets.py
```

The first script regenerates data and full-size plots. The second reads the saved outcomes and creates the compact figures and numerical table used in the experiment note.

## Build the papers

Install a LaTeX distribution providing `pdflatex`. From the repository root:

```sh
python scripts/build_papers.py
```

The helper compiles each paper twice to resolve references, writes PDFs and ignored intermediates to `papers/`, and stops if compilation fails. It uses the recorded experiment-note assets already in the repository; rerunning the simulation is optional.

To rebuild only the experiment note:

```sh
python scripts/build_papers.py random_subset_support_note
```

## Reference material

[The maximal number of relevant variables of a Boolean function](references/maximal-relevant-variables.pdf), by **Franck Barthe, Paata Ivanisvili, Andreas Malliaris, and Xinyuan Xie**, is included as reference material. It is a separate work by those authors.
