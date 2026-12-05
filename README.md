# Covariate Contributions

Research manuscripts by **J. R. Landers** on exact sparse reproduction of bounded nonnegative weighted sums and its connection to feature pruning in low-degree Boolean functions.

## Manuscripts

| Paper | Source | PDF |
| --- | --- | --- |
| Exact Sparse Reproduction of Bounded Nonnegative Weighted Sums | [LaTeX](exact_sparsification.tex) | [PDF](exact_sparsification.pdf) |
| Understanding and Computing the Minimum Support c* | [LaTeX](c_star_companion_note.tex) | [PDF](c_star_companion_note.pdf) |
| Scalar Capacity and Feature Pruning | [LaTeX](feature_pruning_bridge.tex) | [PDF](feature_pruning_bridge.pdf) |

The companion note explains the capacity criterion, optimal finite selection, and a worked example. The standalone feature-pruning note develops the connection through Fourier influence, including a degree-dependent approximation guarantee and the limits of exact input pruning. Both notes are three pages, including references where applicable.

## Reference paper

[The maximal number of relevant variables of a Boolean function](maximal-relevant-variables.pdf), by **Franck Barthe, Paata Ivanisvili, Andreas Malliaris, and Xinyuan Xie**, is included as reference material. It is a separate work by those authors.

## Build

Run these commands with a LaTeX installation providing `pdflatex`:

```sh
pdflatex -interaction=nonstopmode -halt-on-error exact_sparsification.tex
pdflatex -interaction=nonstopmode -halt-on-error c_star_companion_note.tex
pdflatex -interaction=nonstopmode -halt-on-error feature_pruning_bridge.tex
pdflatex -interaction=nonstopmode -halt-on-error feature_pruning_bridge.tex
```

The second pass on the feature-pruning note resolves its cross-references. Finished PDFs are versioned; intermediate build files are ignored.

The default branch is `master`.
