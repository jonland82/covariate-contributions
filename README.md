# Covariate Contributions

**[Explore the analysis and papers](https://jonland82.github.io/covariate-contributions/)**

We study the smallest subset of nonnegative values that can reproduce a fixed target exactly when their weights may be reassigned within [0, 1]. We characterize when this is possible and analyze how the required subset size changes as more candidate values become available.

The site presents four papers, an associated derivation, and an interactive 3D explorer. It compares a 50,000-list experiment with exact population probabilities and examines minimum support as model width grows using SHAP attributions.

## Papers

| Paper | Summary | Read |
| --- | --- | --- |
| Exact Sparse Reproduction of Bounded Nonnegative Weighted Sums | Establishes the capacity criterion, sharp lower bound, and optimal finite selection rule. | [PDF](papers/exact_sparsification/exact_sparsification.pdf) / [LaTeX](papers/exact_sparsification/exact_sparsification.tex) / [One-page summary](papers/exact_sparsification/exact_sparsification_one_page.pdf) |
| Understanding and Computing the Minimum Support c* | Explains the derivation and sorting algorithm with a worked example. | [PDF](papers/c_star_companion_note/c_star_companion_note.pdf) / [LaTeX](papers/c_star_companion_note/c_star_companion_note.tex) / [One-page summary](papers/c_star_companion_note/c_star_companion_note_one_page.pdf) |
| Minimum Support for Independent Random Candidates | Studies feasibility and conditional support as the number of independent candidates grows. | [PDF](papers/random_subset_support_note/random_subset_support_note.pdf) / [LaTeX](papers/random_subset_support_note/random_subset_support_note.tex) / [One-page summary](papers/random_subset_support_note/random_subset_support_note_one_page.pdf) |
| Minimum Support Under Growing Width | Explains the roles of selection, order statistics, and target slack, and examines how attribution scale affects minimum support in SHAP experiments. | [PDF](papers/support_width_note/support_width_note.pdf) / [LaTeX](papers/support_width_note/support_width_note.tex) / [One-page summary](papers/support_width_note/support_width_note_one_page.pdf) |
| Local Attribution Support and Global Predictor Width | Connects local support and participation frequencies to global reconstruction, with impossibility, robustness, and finite-sample guarantees. | [PDF](papers/from_local_support_to_feature_count/from_local_support_to_feature_count.pdf) / [LaTeX](papers/from_local_support_to_feature_count/from_local_support_to_feature_count.tex) / [One-page summary](papers/from_local_support_to_feature_count/from_local_support_to_feature_count_one_page.pdf) |
| Why Local Minimum Support Can Be Much Smaller than Global Predictor Width | Provides the working derivation and population controls for the local-to-global support gap. | [PDF](papers/local_global_support_gap/local_global_support_gap.pdf) / [LaTeX](papers/local_global_support_gap/local_global_support_gap.tex) / [One-page summary](papers/local_global_support_gap/local_global_support_gap_one_page.pdf) |
| Scalar Capacity and Feature Pruning | Examines how scalar reproduction relates to feature pruning. | [PDF](papers/feature_pruning_bridge/feature_pruning_bridge.pdf) / [LaTeX](papers/feature_pruning_bridge/feature_pruning_bridge.tex) / [One-page summary](papers/feature_pruning_bridge/feature_pruning_bridge_one_page.pdf) |

Associated derivation: **Exact Mean Minimum Support Among Feasible Lists** ([PDF](papers/conditional_mean_support_note/conditional_mean_support_note.pdf) / [LaTeX](papers/conditional_mean_support_note/conditional_mean_support_note.tex) / [One-page summary](papers/conditional_mean_support_note/conditional_mean_support_note_one_page.pdf)). This two-page note derives the conditional mean from feasibility and support-count probabilities, with an exact finite-sum formula for uniform candidates.

The [growing-width experiment](experiments/support_width/README.md) contains the paper's simulation code, SHAP experiments, recorded results, figures, and reproduction instructions. Model width here means the number of input features. Stable per-feature attribution sizes allow minimum support to fall at larger widths; shrinking attributions can instead make support rise.

For nonnegative candidates and weights in `[0, 1]`, a selected set can reproduce target `y` exactly if and only if its unweighted sum is at least `y`. Minimum support `c*` is the fewest largest values whose sum reaches that threshold, and is at least `ceil(y/B)` when each value is bounded by `B`.

## Experiment and findings

[**Explore feasibility and minimum support in 3D**](explorers/support-landscape.html). Adjust candidate count `N` and target `y` for Uniform[0, 1] candidates. Surface height shows the sampled mean minimum support among feasible lists; color shows exact feasibility probability. The gold cross-section follows the selected target, and the marker identifies the selected candidate count. Means use 1,000 lists per `N`; cells with fewer than 20 feasible lists are omitted. The [editable source](work/support-landscape.html) and published explorer embed their data; Three.js loads from a CDN.

The recorded run uses `B = 1`, `y = 2.4`, and `N = 1, ..., 50`, with 1,000 fresh independent uniform lists per candidate count: **50,000 lists**, seed `20261205`. There is no separate subset-sampling stage.

- At `N = 3`, only 33 lists succeed; each needs all three values.
- At `N = 8`, 978 of 1,000 lists succeed.
- At `N = 20`, 95.2% of feasible lists need only three values; conditional mean support is 3.048.
- At `N = 50`, all 1,000 recorded lists need three values. This finite observation does not establish a population guarantee.

The conditional mean initially rises and then approaches three. Conditioning explains the initial rise: small feasible lists require unusually large values, whereas larger lists can succeed using more smaller values. The empirical mean peaks at `N = 7`; the exact population mean peaks at `N = 6`. Sampling noise can change the observed peak.

[Support distribution and mean](experiments/random_subset_support/results/figures/support_by_N.png) · [Feasibility and support-three probability](experiments/random_subset_support/results/figures/feasibility_by_N.png) · [All figures](experiments/random_subset_support/results/figures/experiment_plots.pdf)

[Numerical results](experiments/random_subset_support/results/data/summary.csv) · [Full distributions](experiments/random_subset_support/results/data/distributions.csv) · [Exact probabilities](experiments/random_subset_support/results/data/exact_support_theory.csv) · [Design and limitations](experiments/random_subset_support/README.md)

## View the site locally

Open [index.html](index.html) directly, or serve the repository:

```sh
python -m http.server 8000
```

Then visit `http://localhost:8000/`. No frontend build or package installation is required. The chart data is embedded in the page. The masthead font is bundled locally under its included SIL Open Font License; MathJax loads from a CDN and requires an internet connection.

## Reproduce the analysis

Use Python 3.10 or later. From the repository root:

```sh
python -m pip install -r experiments/random_subset_support/requirements.txt
python experiments/random_subset_support/random_subset_support.py
python experiments/random_subset_support/write_experiment_note_assets.py
python experiments/random_subset_support/exact_support_theory.py
```

The simulation writes the lists, outcomes, CSV summaries, and full-size figures. The asset script reads saved outcomes and creates the paper's figures and table. The exact-theory script computes population probabilities and compares them with the saved simulation. The website embeds the recorded data; refresh that embedded data when changing the simulation settings or results.

For the growing-width paper, see the [full reproduction instructions](experiments/support_width/README.md). To rebuild its figures and table from recorded results without refitting models:

```sh
python -m pip install -r experiments/support_width/requirements.txt
python experiments/support_width/make_note_assets.py
```

## Build the papers

Install a LaTeX distribution providing `pdflatex`, then run:

```sh
python scripts/build_papers.py
```

Each manuscript has its own folder under papers/, containing its LaTeX source, PDF, and an editable one-page summary. Summary filenames end in _one_page.tex and _one_page.pdf. Use the same command with --summaries-only to rebuild just the summaries. The helper compiles each paper and its summary twice to resolve cross-references. Pass manuscript stems to build selected papers. Finished PDFs and recorded results are versioned; LaTeX intermediates and Python caches are ignored.

## GitHub Pages

Pushes to `master` run [.github/workflows/pages.yml](.github/workflows/pages.yml), which prepares and publishes the site to GitHub Pages. The workflow can also be run manually from Actions.

[scripts/prepare_site.py](scripts/prepare_site.py) copies the landing page, its linked files, and local font assets into `_site/`. The deployment contains only the featured papers and linked analysis assets, rather than the entire repository. Preview that exact output with:

```sh
python scripts/prepare_site.py
python -m http.server 8000 --directory _site
```

GitHub Pages uses **GitHub Actions** as its publishing source. The repository homepage points to the live site.
