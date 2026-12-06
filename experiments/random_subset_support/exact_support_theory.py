"""Exact population theory for the uniform-candidate experiment.

Run from the repository root:
    python experiments/random_subset_support/exact_support_theory.py

Let theta=y/B, let A_{n,r} be the sum of the r largest of n iid
Uniform(0,1) values, and put H(n,r)=P(A_{n,r}<theta). For 0<theta<r<=n,

 H(n,r) = 1/(r-1)! * sum_{j=0}^{floor(theta)}
          (-1)^j binom(r-1,j) (theta-j)^n / (r-j)^(n-r+1).

For r<=theta, H(n,r)=1 (the equality event has zero probability).
To derive the formula, condition on the r-th largest value t, whose
density is n! t^(n-r) (1-t)^(r-1) / ((n-r)!(r-1)!). Above t the other
r-1 values are uniform on (t,1). Insert the inclusion-exclusion CDF for
their sum, then integrate each positive-part polynomial using the beta
integral. For theta<r the j-th integration endpoint is (theta-j)/(r-j).

Writing q_n=1-H(n,n), conditional probabilities and means follow from

 P(C_n=r | feasible) = (H(n,r-1)-H(n,r))/q_n,
 m_n = r0 + sum_{r=r0}^{n-1}(H(n,r)-H(n,n))/q_n,

where r0=floor(theta)+1. This also handles integer theta for continuous
uniform candidates: ceil(theta) is then a bound that cannot be attained.

At theta=12/5, r0=3 and
 H(n,3) = (9/2)(4/5)^n - 4(7/10)^n + (1/2)(2/5)^n.
Thus m_n-3 ~ (9/2)(4/5)^n. Terms involving r>=4 are smaller by an
exponential factor (bound their total by n*H(n,4)/q_n). This also implies
eventual strict decrease, but not necessarily unimodality at every n.

The global-maximum certificate below uses exact arithmetic for 3<=n<=20.
For n>=21, monotonicity in r and q_n>=q_10 give
 m_n-3 <= (n-3) H(n,3)/q_n
        <= (n-3)(9/2)(4/5)^n/q_10
        <= 18(9/2)(4/5)^21/q_10 < m_6-3.
The last inequality is rational; the preceding envelope decreases for
n>=21. Consequently n=6 is the unique global maximizer.

These are derivations for this project, not a claim of established
novelty. Linear combinations of uniform order statistics have a substantial
prior literature, including Diniz, de Souza e Silva and Gail (2002),
https://doi.org/10.1287/ijoc.14.2.124.121.
This calculation matches the independent-list experiment: each candidate
count uses fresh iid lists, and support conditions only on list feasibility.
"""

import csv
from fractions import Fraction
from functools import lru_cache
import json
from math import comb, factorial

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from random_subset_support import DATA, FIGURES, N_VALUES, REPETITIONS, summarize


THETA = Fraction(12, 5)
R0 = 3


@lru_cache(None)
def failure_probability(n, r, theta=THETA):
    """Return P(sum of r largest of n iid uniforms < theta), exactly."""
    if not 0 <= r <= n:
        raise ValueError("Require 0 <= r <= n")
    if theta <= 0:
        raise ValueError("Require theta > 0")
    if r <= theta:
        return Fraction(1)
    result = sum(((-1)**j * comb(r-1, j) * (theta-j)**n
                  / (r-j)**(n-r+1) for j in range(int(theta)+1)), Fraction(0))
    return result / factorial(r-1)


def conditional_mean(n, theta=THETA):
    r0 = int(theta) + 1
    total_failure = failure_probability(n, n, theta)
    q = 1-total_failure
    if not q:
        return None
    excess = sum((failure_probability(n, r, theta)-total_failure
                  for r in range(r0, n)), Fraction(0))
    return r0 + excess/q


def certify_peak():
    peak = conditional_mean(6)
    assert peak == Fraction(1043958449, 269068500)
    assert all(conditional_mean(n) < peak for n in range(3, 21) if n != 6)
    q10 = 1-failure_probability(10, 10)
    envelope = 3 + 18*Fraction(9, 2)*Fraction(4, 5)**21/q10
    assert envelope < peak
    # ((n-2)/(n-3))*(4/5) < 1 for all n>=21, so the envelope decreases.
    assert Fraction(19, 18)*Fraction(4, 5) < 1
    return {"theta": "12/5", "unique_global_maximizer_N": 6,
            "mean_at_peak_exact": str(peak), "mean_at_peak": float(peak),
            "finite_comparisons": "All 3 <= n <= 20, except n=6, have smaller exact means.",
            "tail_bound_from_N": 21,
            "upper_bound_for_all_N_ge_21_exact": str(envelope),
            "upper_bound_for_all_N_ge_21": float(envelope),
            "excess_mean_asymptotic": "m_n - 3 ~ (9/2)*(4/5)^n",
            "novelty_status": "Not established; known order-statistics machinery is used."}


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    certificate = certify_peak()
    (DATA / "exact_support_peak_certificate.json").write_text(
        json.dumps(certificate, indent=2)+"\n")
    rows = []
    for n in range(3, 101):
        q = 1-failure_probability(n, n)
        mean = conditional_mean(n)
        pmf = [(failure_probability(n, r-1)-failure_probability(n, r))/q
               for r in range(R0, n+1)]
        assert sum(pmf) == 1 and all(p >= 0 for p in pmf)
        assert sum(r*p for r, p in zip(range(R0, n+1), pmf)) == mean
        rows.append((n, float(q), float(mean), float(pmf[0]), str(q), str(mean)))
    with (DATA / "exact_support_theory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["N", "population_feasibility", "conditional_mean_c_star",
                         "probability_c_star_3_given_feasible", "feasibility_exact_fraction",
                         "conditional_mean_exact_fraction"])
        writer.writerows(rows)

    raw = np.load(DATA / "simulation_data.npz")
    _, _, rates, means, _ = summarize(raw["outcomes"])
    theory = np.array([row[:4] for row in rows if row[0] <= max(N_VALUES)])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), layout="constrained")
    axes[0].plot(N_VALUES, means, color="#1c4e80", marker="o", markersize=3,
                 linewidth=1.2, label=f"Simulation: {REPETITIONS:,} lists per N")
    axes[1].plot(N_VALUES, rates, color="#1c4e80", marker="o", markersize=3,
                 linewidth=1.2)
    axes[0].plot(theory[:, 0], theory[:, 2], color="#111827", linewidth=2.4,
                 marker="o", markersize=3, label="Exact iid population")
    axes[0].axhline(3, color="#7c8795", linestyle="--", linewidth=1)
    axes[0].annotate("Global maximum: N=6", xy=(6, float(conditional_mean(6))),
                     xytext=(9, 3.82), arrowprops={"arrowstyle": "-", "color": "#111827"})
    axes[0].set(xlabel="Candidate count N", ylabel="Mean c* given feasibility",
                title="The hump follows from exact probabilities", xlim=(3, max(N_VALUES)))
    axes[0].legend(frameon=False, fontsize=8, loc="lower left", ncol=2)
    axes[1].plot([1, 2, *theory[:, 0]], [0, 0, *theory[:, 1]], color="#111827", linewidth=2.4)
    axes[1].set(xlabel="Candidate count N", ylabel="Feasibility probability",
                title="Feasibility: theory and simulation", xlim=(1, max(N_VALUES)), ylim=(-.02, 1.02))
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
    fig.supxlabel("Uniform(0,1) candidates; y=2.4. Fresh independent lists at every N.\n"
                  f"Support means condition on list feasibility; {int((raw['outcomes'][2]>0).sum())} of {REPETITIONS:,} lists succeed at N=3.", fontsize=9)
    fig.savefig(FIGURES / "exact_support_theory_comparison.png", dpi=180)
    fig.savefig(FIGURES / "exact_support_theory_comparison.pdf")
    plt.close(fig)
    print(json.dumps(certificate, indent=2))


if __name__ == "__main__":
    main()
