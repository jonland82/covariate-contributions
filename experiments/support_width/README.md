# Minimum Support Under Growing Width

Experiments for [Minimum Support Under Growing Width](../../papers/support_width_note/support_width_note.pdf): *order statistics, and what they predict for SHAP attributions* (J. R. Landers, December 7, 2026). The [LaTeX source](../../papers/support_width_note/support_width_note.tex) lives alongside the repository's other papers. Width means the number of input features in the fitted model.

## Contents

```
experiments/support_width/
  support_theory/
    surface.py                             Monte Carlo support surface m(N, theta), exact vs leading-order tails
    tail_check.py                          checks the spacing tail formula against simulation
    results/support_surface.npz            4,000 lists per (N, theta) cell, theta 0.2..15, N 1..120
    results/tail_exact_vs_leading.json
    results/tail_check_output.txt
  shap_width/
    shap_width.py                          SHAP width experiment (3 datasets x 3 models x 12 subsets)
    results/data/shap_width_runs.csv       one row per dataset, model, N, subset
    results/data/summary_y2.csv            pooled means at y = 2
    results/data/shape_table_y2.csv        second-half diagnostic
    results/data/parameters.json
  make_note_assets.py                      builds figures and the LaTeX table
  results/note_assets/                     fig_theory.pdf/png, fig_shap.pdf/png, shape_table.tex
  README.md
  requirements.txt
```

## Reproduce

Run all commands from the repository root. The SHAP experiment refits all models and can take about 10 minutes:

```
python -m pip install -r experiments/support_width/requirements.txt
python experiments/support_width/support_theory/surface.py experiments/support_width/support_theory/results
python experiments/support_width/shap_width/shap_width.py experiments/support_width/shap_width/results/data
python experiments/support_width/make_note_assets.py
python scripts/build_papers.py support_width_note
```

Recorded results are included. To regenerate only the figures and table, run the asset script without rerunning the simulations or model fits. It resolves paths relative to its own location and can run from any working directory. The build helper compiles the paper twice to resolve cross-references.

The optional spacing-tail simulation check uses its own seed (`3`) and prints its comparison to standard output:

```sh
python experiments/support_width/support_theory/tail_check.py
```

All datasets are bundled with scikit-learn or generated, so nothing is downloaded. The main experiments use seed `20261207`.

## Headline results

- **Theory:** the hump in the conditional mean support has two separate causes. A selection effect builds a ridge at the feasibility front, N ≈ 2θ + 1. Order statistics drive the descent: first algebraic (≈ θ + θ²/2N), then exponential at rate −log(1 − δ/r₀), where δ is the fractional slack. The variation of that rate with δ produces the sawtooth across θ.
- **SHAP:** treat positive SHAP contributions as candidates and vary model width. Over the second half of the width range, c* fell where the per-feature attribution scale held or grew and rose where it shrank. That matched in 27 of 27 cases (3 datasets × 3 models × 3 targets). Width-scaled XGBoost restores the hump that a fixed 150-tree budget erases. On breast cancer, correlated features dilute attributions and erase the hump under every model tested.
