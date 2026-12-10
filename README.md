# Covariate Contributions

**[Explore the analysis and papers](https://jonland82.github.io/covariate-contributions/)**

We study how few contributions can preserve a scalar output, when local explanations identify shared predictive features, and when a sparse rule can transfer to a new example. The papers develop capacity criteria, exact support formulas, growing-width theory, and reconstruction guarantees and obstructions for frozen predictors.

The collection contains nine papers and notes, each with a one-page summary covering its question, contributions, main equations, argument, and takeaways. The site also includes an interactive 3D explorer, a 50,000-list experiment, and SHAP attribution studies.

## Questions and takeaways

| Question | Takeaway |
| --- | --- |
| **How few contributions can reproduce one prediction?** | Under the weight limits studied, take the largest contributions pointing toward the target, then trim the last weight. This gives the smallest support. |
| **Why can average support rise before falling as more candidates become available?** | More candidates initially bring in newly feasible lists that need more terms. Later, large candidates become easier to find. We have exact formulas for uniform random candidates. |
| **Do small explanations imply that one small feature set works everywhere?** | No. Different examples can rely on different features. Tiny individual explanations can coexist with a large global feature requirement. |
| **When can feature rankings guide selection?** | We have an exact ranking guarantee when contributions are independent and share a common distribution shape. For certain yes/no models with limited interactions, influence ranking has an approximation guarantee. |
| **Can a training example's sparse rule predict a nearby unseen example?** | Sometimes. Omitted contributions must remain balanced between examples. Low-dimensional structure can help; certain independent-Gaussian settings defeat nearest-example transfer. Breast-cancer experiments worked best. |
| **Can classification remain accurate when reconstructed predictions differ?** | Yes. Getting the class right requires less precision than matching the model's exact score. Digits showed this clearly. |
| **Does using fewer contributions make prediction cheaper?** | Not automatically. Retrieval currently examines all features, and tree experiments still compute full query explanations. |
| **Have we identified the feature set that minimizes training loss?** | No. Most results concern reproducing a frozen model. Optimal feature selection after retraining on labels remains open. |

## Papers, ranked by significance and interestingness

This editorial ranking weighs conceptual interest, substantive results, and independent contribution, discounting overlap. The transfer paper has the highest research potential; the local-to-global paper is the most mature. Novelty remains provisional. [Detailed assessments](papers/README.md).

| Rank | Paper | Summary | Read |
| --- | --- | --- | --- |
| 1 | Nearest-Example Transfer of Minimum-Support Attribution Rules | Sparse-rule retrieval, transfer guarantees and a Gaussian obstruction, 81 fitted benchmark configurations, and 224 known-predictor population controls. | [PDF](papers/local_support_transfer/local_support_transfer.pdf) / [One-page summary](papers/local_support_transfer/local_support_transfer_one_page.pdf) / [LaTeX](papers/local_support_transfer/local_support_transfer.tex) |
| 2 | Local Attribution Support and Global Predictor Width | Under independent additive contributions with a common shape, local selection frequencies recover the optimal global feature ranking. Robustness and finite-sample bounds quantify departures. | [PDF](papers/from_local_support_to_feature_count/from_local_support_to_feature_count.pdf) / [One-page summary](papers/from_local_support_to_feature_count/from_local_support_to_feature_count_one_page.pdf) / [LaTeX](papers/from_local_support_to_feature_count/from_local_support_to_feature_count.tex) |
| 3 | Scalar Capacity and Feature Pruning | For degree-d Boolean functions under uniform independent inputs, retaining the most influential features gives a factor-d guarantee for optimal squared reconstruction error. | [PDF](papers/feature_pruning_bridge/feature_pruning_bridge.pdf) / [One-page summary](papers/feature_pruning_bridge/feature_pruning_bridge_one_page.pdf) / [LaTeX](papers/feature_pruning_bridge/feature_pruning_bridge.tex) |
| 4 | Minimum Support Under Growing Width | Feasibility selection and order statistics explain the rise and fall in minimum support. SHAP experiments examine how attribution scale changes with model width. | [PDF](papers/support_width_note/support_width_note.pdf) / [One-page summary](papers/support_width_note/support_width_note_one_page.pdf) / [LaTeX](papers/support_width_note/support_width_note.tex) |
| 5 | Exact Mean Minimum Support Among Feasible Lists | Nested capacity-failure probabilities give the conditional support distribution and mean, with an exact finite-sum formula for uniform candidates. | [PDF](papers/conditional_mean_support_note/conditional_mean_support_note.pdf) / [One-page summary](papers/conditional_mean_support_note/conditional_mean_support_note_one_page.pdf) / [LaTeX](papers/conditional_mean_support_note/conditional_mean_support_note.tex) |
| 6 | Why Local Minimum Support Can Be Much Smaller than Global Predictor Width | At constant output variance, local support can grow as the square root of width while global feature count grows linearly. Much of this derivation is incorporated into the local-to-global paper. | [PDF](papers/local_global_support_gap/local_global_support_gap.pdf) / [One-page summary](papers/local_global_support_gap/local_global_support_gap_one_page.pdf) / [LaTeX](papers/local_global_support_gap/local_global_support_gap.tex) |
| 7 | Exact Sparse Reproduction of Bounded Nonnegative Weighted Sums | A selected set reproduces a target exactly when its total capacity reaches it. The paper gives a sharp lower bound and an optimal finite-pool selection rule. | [PDF](papers/exact_sparsification/exact_sparsification.pdf) / [One-page summary](papers/exact_sparsification/exact_sparsification_one_page.pdf) / [LaTeX](papers/exact_sparsification/exact_sparsification.tex) |
| 8 | Minimum Support for Independent Random Candidates | Across 50,000 independent uniform lists, feasibility rises while conditional mean support first rises and then approaches its lower bound. | [PDF](papers/random_subset_support_note/random_subset_support_note.pdf) / [One-page summary](papers/random_subset_support_note/random_subset_support_note_one_page.pdf) / [LaTeX](papers/random_subset_support_note/random_subset_support_note.tex) |
| 9 | Understanding and Computing the Minimum Support c* | A step-by-step derivation, an optimal sorting algorithm, and a worked example show how to find the smallest support and choose its weights. | [PDF](papers/c_star_companion_note/c_star_companion_note.pdf) / [One-page summary](papers/c_star_companion_note/c_star_companion_note_one_page.pdf) / [LaTeX](papers/c_star_companion_note/c_star_companion_note.tex) |

The [transfer paper and reproduction guide](papers/local_support_transfer/README.txt) bring together the methodology, proofs, benchmark comparisons, and population controls. The [local-to-global experiments](experiments/support_width/local_global/README.txt) include held-out reconstruction comparisons, feature participation measurements, population controls, and tests of robustness and finite-sample stopping. The [growing-width experiments](experiments/support_width/README.md) examine attribution scale as model width changes.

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

To reproduce the transfer paper's benchmarks, diagnostics, and known-predictor controls, then rebuild its figures and tables:

```sh
python experiments/support_width/local_global/local_transfer.py
python experiments/support_width/local_global/local_transfer_diagnostics.py
python experiments/support_width/local_global/local_transfer_population.py
python experiments/support_width/local_global/make_transfer_paper_assets.py
```

The transfer scripts use the local-to-global experiment dependencies. The new paper distinguishes reconstruction accuracy from inference cost: tree transfer requires full query TreeSHAP, and retrieval uses all input coordinates.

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
