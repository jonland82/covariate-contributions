Nearest-training-example sparse-rule transfer
============================================

Reproduce from the repository root:
  python experiments/support_width/local_global/local_transfer.py

The experiment completed all 81 cases from the local attribution support paper:
breast cancer, digits >= 5, and independent60; three widths per dataset;
seeds 17, 43, 89; logistic, fixed-budget XGBoost, scaled-budget XGBoost.
Splits, training-only scaling, feature draws, and reference fits match the
original experiment. Saved reference variances and feature subsets are checked.
Packages are recorded in versions.json. Cases are resumable; use a new --out
directory when changing the protocol. No original experiment outputs are changed.

Representation
--------------
For each training row, the target is its frozen reference logit minus the
common SHAP baseline. For a positive target, sort positive SHAP contributions;
for a negative target, sort magnitudes of negative SHAP contributions.
Select the smallest prefix reaching the target magnitude, using a fractional
last weight in [0,1] to make equality exact. Store support and weights.
This is minimum support among bounded-weight signed SHAP sums: contributions
opposite to the target sign cannot reduce the number needed to reach it.
Zero residual has empty support.

This differs from the paper's c*(x; y) at a fixed positive target. It is the
same capacity construction with a row-dependent signed prediction target.
Its support counts should not be equated with the paper's m_N(2).

Retrieval and evaluation
------------------------
Each query retrieves one TRAINING row, using either standardized Euclidean
distance or Mahalanobis distance with training-only Ledoit-Wolf covariance.
Choose the distance separately for each reference and method by validation
logit reconstruction NMSE. Test examples never choose a distance or a donor pool.
Neither metric is claimed to be information-theoretically optimal.

Evaluate the donor's frozen weights on the query's SIGNED SHAP contributions,
then add the reference baseline. Contributions are allowed to change sign at
the query. There is no query refitting of weights or supports. Random-donor
transfer is a reproducible one-draw control, not a many-draw Monte Carlo mean.

TreeSHAP requires evaluating the full tree model on the query. Thus tree results
test transfer fidelity, not inference savings or an independently deployable
sparse raw-input predictor. For logistic models, selected SHAP terms depend only
on selected coordinates and can be evaluated directly. Both retrieval distances
use all N query coordinates; support size excludes this routing cost.

Controls and scoring
--------------------
Compare transferred sums with copying the retrieved training logit; random
donor sums/logits; a shared mean-absolute-training-SHAP feature set with OLS for
logistic or ridge for trees at ceil(mean training support); a training-mean
constant; the full reference; and an exact query-specific sparse-support oracle.
The shared linear control does not reproduce the original paper's full search
over reconstruction families, and transferred test support sizes may differ
from its fixed training-derived budget. The query oracle needs the query's
reference output and explanations and is not a prediction method.

Report held-out logit NMSE divided by reference variance on that split,
classification accuracy, and label log loss. Representation and distance
selection target reference reconstruction, not label-loss minimization.
Training sums are exact by construction; this is not evidence of generalization.
There is no claim of a globally optimal feature set or routing metric.

Findings
--------
At full width, averaging each model over the three splits:
  Breast cancer (30 features): support 8.85--10.02; NMSE 0.0387--0.0510.
  Digits >= 5 (61 features): support 2.93--7.69; NMSE 0.0687--0.1916.
  Independent60 (60 features): support 3.44--5.95; NMSE 0.8265--0.8497.
Ranges are across the three reference model types, not uncertainty intervals.
Sparse transfer improves reconstruction over nearest-logit copying in all nine
full-width dataset/model averages, but does not consistently improve label
accuracy. Euclidean distance wins validation selection in 73 of 81 cases.
Results support transfer on these two structured datasets and show substantial
failure on independent features with the tested distances. They do not rule out
better learned distances. The three splits overlap; this is descriptive evidence.

Files
-----
config.json and versions.json: protocol and package versions.
curves.csv: both distances and all controls, validation and test metrics.
selected.csv: validation-selected distances and fixed controls.
full_width_summary.csv and report.txt: numerical summaries.
verification.json: completed consistency checks across all cases.
cases/*.json: per-reference metrics and chosen methods.
cases/*.npz: original split indices, selected columns, training weights/logits,
validation/test reference logits, donor indices, and every candidate prediction.
Donor indices index the stored train array; weight columns index stored columns.

Checks include SHAP additivity, exact training reconstruction, minimum-support
capacity witnesses, the transfer-error decomposition, original reference
agreement, disjoint splits, training-only donors, saved-prediction score agreement,
and validation-only distance selection. An additional exhaustive check over
202 seven-feature signed examples (including zero targets) matched the greedy
support counts against all subsets.
