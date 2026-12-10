Local attribution support versus global reconstruction width
===========================================================

Run from the repository root:
  python experiments/support_width/local_global/local_global.py
  python experiments/support_width/local_global/summarize.py

Dependencies: numpy, pandas, scipy, scikit-learn, xgboost, matplotlib.
The recorded run's actual package versions are stored in results/config.json.
Case JSON files are checkpoints. To change the protocol, use a NEW --out directory
instead of mixing old checkpoints with a new configuration. The summarizer reads
the default results directory.

Question
--------
Does the mean number of positive local SHAP contributions needed to account for
a fixed log-odds target predict how many shared input features can reconstruct
the reference predictor over the input distribution?

Protocol
--------
Three datasets from the original growing-width experiment; logistic regression,
fixed-budget XGBoost (150 trees), and scaled-budget XGBoost (max(150,25N)).
Three widths per dataset: 8, floor(P/2), and P. Three seeds: 17, 43, 89.
81 reference fits. Feature subsets are shared across model configurations within
each dataset/seed/width. Each seed has a stratified 60/20/20 train/validation/test
split. Standardization is learned on training rows only. Reference classifiers
fit the training labels, using the original paper's settings.

Local support: fixed targets 1, 2, 3 in log-odds, conditional on feasibility;
also targets that are 50%, 80%, and 95% of each row's positive attribution mass.
SHAP uses the training mean for linear models and XGBoost's built-in TreeSHAP
for trees. We record pairwise Jaccard overlap between distinct feasible rows
and effective feature participation (sum p_j)^2 / sum p_j^2, where p_j is the
fraction of feasible observations selecting feature j in its minimal support.
Only the fixed targets get overlap diagnostics.

Global reconstruction: candidate predictors use one SHARED subset per model.
They fit the reference model's training logits, not the original class labels.
Linear references use OLS reconstruction; tree references try both ridge and
XGBoost regression with the reference's tree budget. This is distillation.
Three training-only feature orderings: mean absolute SHAP, frequency of selection
in local supports at target 2, and one random order. We search nested prefixes
on a recorded size grid. Validation selects the smallest feature count attaining
each fidelity tolerance, breaking ties by validation error. Untouched test rows
provide the reported reconstruction error and classification accuracy.

Fidelity is normalized MSE of logits: E[(f-g)^2] / Var(f). Tolerances are 0.01,
0.05, 0.10, 0.25. Width N always reuses the reference model with zero error.
The width is an estimate from the searched reconstruction families, NOT proof
of the optimal subset over all possible predictors. Validation success need not
imply test success; both errors and the test-pass indicator are saved.

The local-budget analysis selects, on validation only, the best candidate using
at most ceil(validation mean local support) features, then reports its test error.
The grid includes those budgets to avoid rounding-grid artifacts.

Exact control
-------------
For synthetic independent Gaussian inputs and a frozen logistic reference,
f(X)=b+beta^T X. The best predictor using coordinates S is the conditional mean,
and its population MSE is sum_{j not in S} beta_j^2. Sorting coefficient squares
therefore gives the EXACT optimal global width even among nonlinear predictors.
The coefficients used here are in raw input units, undoing training scaling.
This oracle does not select using test data; it uses the known input distribution.

Outputs
-------
results/config.json: experiment settings and runtime versions.
results/cases/: resumable per-reference results, including selected input columns.
results/local.csv: local support and feasibility per split and target.
results/curves.csv: every candidate reconstruction's validation and test errors.
results/selected.csv: validation-selected widths at each error tolerance.
results/budgets.csv: reconstruction under the local-support feature budget.
results/oracle.csv: exact synthetic-logistic population widths.
results/report.txt: numerical report and limitations.
results/local_global_comparison.pdf and .png: standalone comparison figure.

Interpretation
--------------
Positive local accounting and signed global reconstruction are different tasks.
No conversion from the attribution target to error tolerance is assumed. This
experiment measures their association. Split-averaged correlations are descriptive;
the three splits overlap and are not independent replications of the population.

Feature reuse follow-up
-----------------------
Run:
  python experiments/support_width/local_global/feature_reuse.py
  python experiments/support_width/local_global/summarize_reuse.py

The first script refits the same 81 reference models, checks their logit variance
and fixed-target local statistics against saved results, and recovers per-feature
selection frequencies on train, validation, and test rows. It checkpoints in
reuse_results/cases. It does not refit the reduced global models.

If p_j is the fraction of feasible rows selecting feature j, the effective pool
is D=(sum p_j)^2/sum p_j^2. The same two always-selected features give D=2;
two-feature explanations drawing equally on 60 features give D=60. Thus larger
D means broader feature usage, not stronger concentration or more reuse.

Training-only frequency rankings define shared subsets. Event95 keeps 95% of
training feature-selection events; Capacity95 selects the smallest ranked prefix
reaching the local target in at least 95% of feasible validation observations.
Held-out selection-event coverage, full-support containment, local capacity,
and global fidelity are distinct quantities and are reported separately.

Prospective correlations use TRAINING reuse metrics versus validation-selected
global width. Cell averages are across three splits; reliable cells have at least
90 feasible observations summed over splits on both train and test. Partial rank
correlations remove the linear effects of ranked N and ranked mean support.
These are descriptive, not statistical significance tests.

Leave-one-dataset-out prediction uses a fixed Ridge(alpha=1) regressor for log
global width from log N, log m, and/or log D, with training-only standardization.
It fits the other two datasets and predicts the excluded dataset, clipping width
to [1,N]. The targets are the earlier heuristic width estimates, not true optima.
Only three dataset folds exist, so this is a limited generalization check.

Ranking comparisons select widths separately on validation for local frequency,
mean absolute SHAP, and random paths. Equal-budget comparisons use the same
tested width per reference and choose reconstruction family on validation only.

Main outputs:
  reuse_results/report.txt: numerical findings and limitations.
  reuse_results/full_width_reuse.csv: nine dataset-model summaries.
  reuse_results/frequencies.csv: per-feature selection rates, using original
    dataset feature indices (digits indices refer to its 61 nonconstant pixels).
  reuse_results/prospective_correlations.csv: target/tolerance sensitivity.
  reuse_results/leave_dataset_out_summary.csv: prediction control.
  reuse_results/feature_reuse.pdf and .png: standalone comparison figure.

Theory of the local/global support gap
------------------------------------
Read papers/local_global_support_gap/local_global_support_gap.pdf (source .tex). Rebuild with:
  python scripts/build_papers.py local_global_support_gap
Run its population controls and recorded reuse-bound checks with:
  python experiments/support_width/local_global/check_support_gap.py

The note proves exact omitted-energy error for independent linear predictors,
an order-N versus constant local/global gap at fixed per-feature scale, and
an order-N versus order-sqrt(N) gap with bounded inputs and output variance one.
It also distinguishes a shared local-capacity pool from full-output reconstruction:
in the variance-one example the former is asymptotically four times the local
mean, while global reconstruction still requires order N features.
Participation frequencies give necessary counts for selection-event coverage
and a sufficient bound for local target coverage; neither is a global fidelity
guarantee without additional assumptions.

gap_theory_results/population_control.csv: 5000 independent Uniform[-1,1]
vectors at each width, fixed target 2.4, constant and variance-one feature scales.
Global widths are exact; local averages and shared 95%-coverage widths are
Monte Carlo estimates. The shared subset is a fixed coordinate prefix; all fixed
subsets of a given size have the same law in this symmetric population model.
gap_theory_results/verification.json: 554 checks of the shared-coverage bounds
using the previously recorded reuse populations, plus population-control settings.
gap_theory_results/support_gap.pdf and .png: standalone figure.

Bridge robustness and finite-sample controls
------------------------------------------
Run python experiments/support_width/local_global/check_bridge.py.
bridge_results/ contains trials.csv, summary.csv, stopping.csv,
verification.json, report.txt, and bridge_stress.pdf/png.
These known Gaussian polynomial models have exact SHAP and exact subset risks.
The shape and interaction sweeps use common random draws and 30 replicates.
The independent pilot estimates reference frequencies and mismatch probabilities.
Pilot-based bounds have additional uncertainty and are pointwise across settings.
The stopping experiment uses supplied coordinate fourth-moment bounds.
See the main manuscript for all assumptions, proofs, and limitations.
