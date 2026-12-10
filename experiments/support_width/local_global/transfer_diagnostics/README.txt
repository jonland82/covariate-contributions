Why sparse-rule transfer behaves differently across benchmarks
=============================================================

Reproduce:
  python experiments/support_width/local_global/local_transfer_diagnostics.py

These are exploratory diagnostics on the existing test sets, not new held-out
evidence or a proof of one causal explanation. They cover all 27 full-width
dataset/model/seed combinations and reproduce saved references, stored weights,
and transferred predictions. No original predictions or selection rules change.

Exact mechanism
---------------
Write phi_j(x) for signed SHAP, b for the common baseline, and w_i for a stored
training rule. Training reconstruction is exact:
  b + sum_j w_ij phi_j(x_i) = f(x_i).
For a query x, the exact error identity, up to numerical SHAP tolerance, is
  g_i(x) - f(x)
    = -sum_j (1-w_ij) [phi_j(x)-phi_j(x_i)].
Thus the weighted omitted terms cancel at the training example. Transfer needs
that cancellation to survive the change to the query. Minimum cardinality at
one row does not control this change. For logistic models the error is exactly
  -[(1-w_i) * beta]^T (x-x_i),
using the standardized input coordinates and fitted standardized coefficients.
Euclidean closeness helps only insofar as it controls this omitted direction.

Observed mechanisms
-------------------
Standardized training covariance has effective rank trace(C)^2/trace(C^2):
  Breast cancer: 3.87 out of 30 features.
  Digits:       19.84 out of 61 features.
  Independent:  58.03 out of 60 features.
This measures variance concentration, not intrinsic manifold dimension.
For the original nearest donors, squared input distance relative to the exact
mean distance to a random training donor is 0.133, 0.175, and 0.542 respectively.
The independent benchmark has the largest training pool, so its poor neighbor
coverage is not explained by having fewer training examples.

Logistic references provide a common model family for comparison. Seed means:
                                      Cancer    Digits    Independent
  Mean transferred support             10.02      2.93       3.44
  Donor/query minimum-support Jaccard    0.594     0.483      0.069
  |sum phi| / sum |phi|                  0.589     0.191      0.133
  Nearest-rule NMSE                      0.039     0.192      0.845
  All-donor average NMSE                 0.281     0.779      0.938
  Support-matched donor average NMSE     0.140     0.665      0.928
  SHAP-distance nearest-rule NMSE        0.031     0.139      0.827

Support matching allows counts within one of the actual retrieved count and
averages all eligible donors. Retrieval helps beyond choosing larger supports
on cancer and digits, and helps relatively little on independent data.
The independent benchmark also has strong cancellation in the original sum:
a few large same-sign terms can match the net output at one row while omitting
many varying contributions. The omitted pattern is different at nearby rows.

Even the closest quarter of test queries by relative neighbor distance has
logistic NMSE 0.014 (cancer), 0.093 (digits), and 0.762 (independent).
The farthest quarter has NMSE 0.081, 0.338, and 1.004. Closeness matters, but the
independent dataset's closest available neighbors remain insufficient.

Support fractions differ: cancer retains about one third of its coordinates,
whereas the independent logistic model retains about 6%. These comparisons do
not isolate geometry from the effect of the representation's size. The
support-matched donor control isolates part of the retrieval benefit within
each dataset, not all causes of differences across datasets.

For logistic rules averaged over training donors, omitted variance divided by
total variance under the observed training covariance is 0.276, 0.785, 0.937.
Replacing covariance by its diagonal while preserving marginal variances gives
0.451, 0.802, 0.937. This is a fixed-rule sensitivity calculation, not a refit or
a new benchmark. It supports a role for correlated variation on cancer and
shows that a typical fixed independent-data rule leaves most variation out.

Digits is not a failure on classification
---------------------------------------
Digits transfer accuracy is 93.4% for logistic and 97.9--98.1% for trees,
compared with 90.3% and 96.6--96.7% for their reference models. Its reconstruction
error is larger than cancer's, particularly for logistic logits, but preserving
class sign is easier than preserving exact logit magnitude. Copying nearest
training logits also performs strongly on digits; transfer does not uniformly
beat this baseline for label accuracy.

Interpretation and next criterion
--------------------------------
Evidence supports a combination of concentrated input variation, useful
neighbors, more substantial supports, and stable local feature patterns on
cancer. Digits has useful neighborhoods and classification transfer but more
variable logit magnitudes. Independent signals need many coordinates; exact
one-row cancellation provides weak evidence of validity in a neighborhood.

Full-query-SHAP distance improves tree NMSE on independent data from roughly
0.83--0.85 to 0.59--0.65, so routing quality contributes. It remains poor, and
logistic error only improves from 0.845 to 0.827. This metric comparison does
not establish a lower bound over all possible learned routing rules.

A useful next support criterion is the smallest representation that remains
accurate across a training neighborhood, with its validity radius checked on
validation examples. The exact error identity supplies the quantity to control:
the sum of weighted omitted contribution changes.

Files and limitations
---------------------
cases.csv: one diagnostic row per reference and seed.
queries.csv: query errors, distances, support sizes, cancellation, and agreement.
distance_quartiles.csv: error stratified within each case by neighbor distance.
summary.csv and report.txt: means over the three overlapping seeds.
verification.json: completed reproduction and algebra checks.

Oracle same-residual-sign donor averages use the full query reference output.
SHAP-distance routing uses full query explanations. These are explanatory
controls, not proposed low-cost predictors. Independent-sign drift in the raw
report is a counterfactual expectation that independently reflects each omitted
contribution change; it should not be read as a new data distribution.
Tree evaluations still require full query TreeSHAP. All reported relationships
are descriptive; no hyperparameters are selected using these test diagnostics.
