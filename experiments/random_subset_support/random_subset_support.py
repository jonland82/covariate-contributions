"""Reproduce the random-subset minimum-support experiment and its figures.

Run from the repository root:
    python experiments/random_subset_support/random_subset_support.py
"""

from pathlib import Path
import csv
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


EXPERIMENT = Path(__file__).resolve().parent
OUTPUT = EXPERIMENT / "results"
DATA = OUTPUT / "data"
FIGURES = OUTPUT / "figures"
NOTE_ASSETS = OUTPUT / "note_assets"
SEED = 20261205
B = 1.0
Y = 2.4
N_VALUES = (20, 50, 100, 200)
K_VALUES = np.arange(1, 21)
POOLS = 100
TRIALS = 200


def simulate():
    rng = np.random.default_rng(SEED)
    # -1: original pool infeasible; 0: subset infeasible; positive: c*(S).
    outcomes = np.full((len(N_VALUES), POOLS, len(K_VALUES), TRIALS), -1,
                       dtype=np.int8)
    candidate_pools = {}
    feasible_pools = np.zeros(len(N_VALUES), dtype=int)
    for n_index, N in enumerate(N_VALUES):
        values = np.empty((POOLS, N))
        for pool in range(POOLS):
            x = rng.uniform(0, B, N)
            values[pool] = x
            if x.sum() < Y:
                continue
            feasible_pools[n_index] += 1
            w = np.full(N, Y / x.sum())
            assert np.all((0 <= w) & (w <= 1))
            assert np.isclose(w @ x, Y)
            for k_index, k in enumerate(K_VALUES):
                # Independent continuous random keys give a uniform k-subset
                # in each row, without replacement within that row.
                keys = rng.random((TRIALS, N))
                S = np.argpartition(keys, kth=k - 1, axis=1)[:, :k]
                selected = np.sort(x[S], axis=1)[:, ::-1]
                A = np.cumsum(selected, axis=1)
                feasible = A[:, -1] >= Y
                result = np.zeros(TRIALS, dtype=np.int8)
                result[feasible] = np.argmax(A[feasible] >= Y, axis=1) + 1
                outcomes[n_index, pool, k_index] = result

                # Check minimality and the last reassigned weight explicitly.
                rows = np.flatnonzero(feasible)
                c = result[rows].astype(int)
                previous = np.where(c > 1, A[rows, np.maximum(c - 2, 0)], 0)
                last_weight = (Y - previous) / selected[rows, c - 1]
                assert np.all(previous < Y)
                assert np.all(A[rows, c - 1] >= Y)
                assert np.all((last_weight > 0) & (last_weight <= 1 + 1e-12))
                assert np.allclose(previous + last_weight * selected[rows, c - 1], Y)
        candidate_pools[f"x_N{N}"] = values
        print(f"N={N}: {feasible_pools[n_index]}/{POOLS} original pools feasible",
              flush=True)
    return outcomes, candidate_pools, feasible_pools


def summarize(outcomes):
    counts = np.zeros((len(N_VALUES), len(K_VALUES), len(K_VALUES) + 1), dtype=int)
    attempted = (outcomes >= 0).sum(axis=(1, 3))
    for ni in range(len(N_VALUES)):
        for ki in range(len(K_VALUES)):
            samples = outcomes[ni, :, ki, :].ravel()
            counts[ni, ki] = np.bincount(samples[samples > 0], minlength=21)
    feasible = counts.sum(axis=2)
    probabilities = np.divide(counts, feasible[:, :, None],
                              out=np.full(counts.shape, np.nan),
                              where=feasible[:, :, None] > 0)
    rates = np.divide(feasible, attempted, out=np.full(feasible.shape, np.nan),
                      where=attempted > 0)
    means = (probabilities * np.arange(21)).sum(axis=2)
    average = np.full(probabilities.shape[1:], np.nan)
    available = (feasible > 0).all(axis=0)
    # Equal weight for each N's conditional distribution, not pooled trials.
    average[available] = probabilities[:, available].mean(axis=0)
    assert np.allclose(probabilities[feasible > 0].sum(axis=1), 1)
    assert np.allclose(average[available].sum(axis=1), 1)
    lower_bound = math.ceil(Y / B)
    assert counts[:, :, :lower_bound].sum() == 0
    return counts, probabilities, rates, means, average, attempted, feasible


def exact_feasibility(k):
    """Irwin-Hall tail: P(sum of k independent Uniform(0,1) values >= Y)."""
    if k < Y:
        return 0.0
    cdf = sum((-1)**j * math.comb(k, j) * (Y - j)**k
              for j in range(math.floor(Y) + 1)) / math.factorial(k)
    return max(0.0, min(1.0, 1 - cdf))


def heatmap(ax, distribution, support_max, title):
    # distribution is indexed by k, then c*. Missing feasible trials stay masked.
    grid = distribution[:, 3:support_max + 1].T
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#e6e8ec")
    im = ax.imshow(np.ma.masked_invalid(grid), origin="lower", aspect="auto",
                   extent=(0.5, 20.5, 2.5, support_max + 0.5),
                   interpolation="nearest", cmap=cmap, vmin=0, vmax=1)
    ax.set(title=title, xlabel="Sampled subset size k", ylabel="Minimum support c*")
    ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
    ax.set_yticks(range(3, support_max + 1))
    return im


def figures(probabilities, rates, means, average, counts):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.facecolor": "white",
                         "savefig.facecolor": "white", "axes.labelpad": 8})
    support_max = int(np.flatnonzero(counts.sum(axis=(0, 1)))[-1])
    colors = ["#1c4e80", "#10847b", "#b76e19", "#8a4e91"]
    figs = []

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), layout="constrained")
    for ni, ax in enumerate(axes.ravel()):
        im = heatmap(ax, probabilities[ni], support_max, f"Original pool N = {N_VALUES[ni]}")
    fig.colorbar(im, ax=axes, label="Probability among feasible subsets", shrink=0.84)
    fig.suptitle("Distribution of c* at each sampled subset size", fontsize=18)
    fig.supxlabel("Uniform(0, 1) candidates | target y = 2.4 | 100 pools per N | 200 trials per pool and k\n"
                  "Gray columns: no feasible subsets (k = 1, 2). White cells: zero observed probability.",
                  fontsize=10)
    figs.append(("distributions_by_N", fig))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), layout="constrained",
                             gridspec_kw={"width_ratios": [1.25, 1]})
    im = heatmap(axes[0], average, support_max, "Equal-weight average of the four distributions")
    fig.colorbar(im, ax=axes[0], label="Conditional probability", shrink=0.85)
    for ni, N in enumerate(N_VALUES):
        axes[1].plot(K_VALUES, means[ni], color=colors[ni], linewidth=1.4,
                     alpha=0.8, label=f"N = {N}")
    axes[1].plot(K_VALUES, (average * np.arange(21)).sum(axis=1), color="#111827",
                 linewidth=2.6, marker="o", markersize=3, label="Equal-weight mean")
    axes[1].axhline(3, color="#687385", linestyle="--", linewidth=1,
                   label="Universal lower bound = 3")
    axes[1].set(title="Mean c*, conditional on feasibility", xlabel="Sampled subset size k",
                ylabel="Mean minimum support c*", xlim=(2.5, 20.5))
    axes[1].set_xticks([3, 5, 8, 11, 14, 17, 20])
    axes[1].grid(axis="y", alpha=0.2)
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("Average behavior across original pool sizes N", fontsize=18)
    fig.supxlabel("Each N receives weight 1/4. Distributions exclude infeasible selections.\n"
                  "At k = 3, every feasible selection necessarily has c* = 3; low means there do not imply high feasibility.",
                  fontsize=10)
    figs.append(("average_distribution_across_N", fig))

    fig, ax = plt.subplots(figsize=(10.5, 5.8), layout="constrained")
    for ni, N in enumerate(N_VALUES):
        ax.plot(K_VALUES, rates[ni], color=colors[ni], linewidth=1.6,
                marker="o", markersize=3, label=f"N = {N}")
    ax.plot(K_VALUES, [exact_feasibility(int(k)) for k in K_VALUES], "--",
            color="#111827", linewidth=2, label="Independent uniform-sum benchmark")
    ax.set(title="How often does the sampled subset have enough capacity?",
           xlabel="Sampled subset size k", ylabel="Feasible fraction", xlim=(1, 20), ylim=(-0.025, 1.025))
    ax.set_xticks(K_VALUES)
    ax.set_yticks(np.linspace(0, 1, 6), ["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, loc="lower right")
    fig.supxlabel("Feasible means the selected unweighted values sum to at least y = 2.4.\n"
                  "Rates use trials from feasible original pools; the benchmark is unconditional on original-pool feasibility.",
                  fontsize=10)
    figs.append(("feasibility_by_k", fig))
    with PdfPages(FIGURES / "experiment_plots.pdf") as pdf:
        for name, fig in figs:
            fig.savefig(FIGURES / f"{name}.png", dpi=190)
            pdf.savefig(fig)
            plt.close(fig)


def main():
    for directory in (DATA, FIGURES):
        directory.mkdir(parents=True, exist_ok=True)
    outcomes, pools, feasible_pools = simulate()
    counts, probabilities, rates, means, average, attempted, feasible = summarize(outcomes)
    np.savez_compressed(DATA / "simulation_data.npz", outcomes=outcomes,
                        N_values=N_VALUES, k_values=K_VALUES, **pools)
    metadata = {"seed": SEED, "B": B, "y": Y, "N_values": N_VALUES,
                "k_values": K_VALUES.tolist(), "pools_per_N": POOLS,
                "trials_per_pool_and_k": TRIALS,
                "feasible_original_pools": dict(zip(map(str, N_VALUES), map(int, feasible_pools))),
                "outcome_codes": {"-1": "original pool infeasible", "0": "subset infeasible", "positive": "c*"},
                "aggregation": "For each k, equally average the four per-N distributions conditional on subset feasibility. Undefined if any N has no feasible trials."}
    (DATA / "parameters.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (DATA / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["N", "k", "attempted_subsets", "feasible_subsets", "feasibility_rate", "mean_c_star_given_feasible"])
        for ni, N in enumerate(N_VALUES):
            for ki, k in enumerate(K_VALUES):
                writer.writerow([N, k, attempted[ni, ki], feasible[ni, ki], rates[ni, ki],
                                 "" if np.isnan(means[ni, ki]) else means[ni, ki]])
    with (DATA / "distributions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["N_or_equal_weight_average", "k", "c_star", "probability_given_feasible"])
        for ni, label in enumerate([*N_VALUES, "equal_weight_average"]):
            distribution = probabilities[ni] if ni < len(N_VALUES) else average
            for ki, k in enumerate(K_VALUES):
                for c in range(3, 21):
                    p = distribution[ki, c]
                    writer.writerow([label, k, c, "" if np.isnan(p) else p])
    figures(probabilities, rates, means, average, counts)
    for k in [3, 4, 5, 8, 10, 20]:
        ki = k - 1
        print(f"k={k:2d}: mean feasible rate={rates[:, ki].mean():.4f}; "
              f"equal-weight mean c*={(average[ki] * np.arange(21)).sum():.4f}")
    print(f"Saved results to {OUTPUT}")


if __name__ == "__main__":
    main()
