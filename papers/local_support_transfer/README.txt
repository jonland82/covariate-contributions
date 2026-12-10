Working research paper: nearest-example transfer of minimum-support rules
========================================================================

local_support_transfer.pdf is the integrated manuscript: methodology, complete
proofs, benchmark experiments, diagnostics, population controls, and related work.
local_support_transfer_one_page.pdf is the one-page research summary.
The corresponding .tex files are editable sources.

The paper is registered in scripts/build_papers.py and linked from the repository
paper lists. GitHub Pages publishes linked PDFs and site assets on pushes to master.
Build from the repository root:

  python scripts/build_papers.py local_support_transfer

Reproduce the experiment outputs and manuscript tables/figures:
  python experiments/support_width/local_global/local_transfer.py
  python experiments/support_width/local_global/local_transfer_diagnostics.py
  python experiments/support_width/local_global/local_transfer_population.py
  python experiments/support_width/local_global/make_transfer_paper_assets.py

Recorded results are in experiments/support_width/local_global/:
  transfer_results/: 81 fitted benchmark configurations, saved rules and predictions.
  transfer_diagnostics/: 27 full-width refits and explanatory comparisons.
  transfer_population_rules/: 224 known-predictor cases matching theorem assumptions.
Tables and figures in assets/ are generated directly from the recorded CSV files.

Main results:
  Exact omitted-contribution transfer identity.
  Necessary and sufficient condition for exact transfer on an affine subspace.
  Nearest-example reconstruction risk O(n^(-2/d)) plus bounded normal-noise error.
  A finite-dimensional independent-Gaussian lower bound.
  Under a fixed equal-coefficient Gaussian signal and subexponential library
  size, minimum-support nearest-example transfer has asymptotic MSE with
  limit inferior at least the constant predictor's MSE.

Scope:
  The theorems concern reconstruction of a fixed predictor, independent library
  and query samples, and the specified linear contribution decomposition.
  Gaussian rules must depend only on their own library row; the router is
  Euclidean nearest-example retrieval. The upper bound requires support and
  small-ball assumptions, not just low covariance effective rank.
  Proofs do not establish that the benchmark populations satisfy those
  assumptions, do not establish globally optimal training-label loss, and
  do not establish priority over the literature.

Validation:
  Both PDFs compiled successfully; cross-references resolved.
  All 81 benchmark cases, 27 diagnostic cases, and 224 population cases pass
  their recorded verification checks. Plots show descriptive replicate ranges,
  not confidence intervals. The three benchmark splits overlap.
  An exact-line numerical check verified all 930 noncentral-donor/query pairs.
  A finite-dimensional Gaussian sanity check (seed 20261210, library 256,
  queries 2048) gave support/MSE pairs 2.87/0.801 at N=32, 4.87/0.915 at N=128,
  and 7.10/1.011 at N=512, with exact transfer identities verified pointwise.
  These finite simulations are sanity checks, not proofs or confidence bounds.
