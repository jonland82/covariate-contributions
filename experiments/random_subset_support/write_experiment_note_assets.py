"""Build compact vector figures and a table from the saved simulation data."""
import numpy as np
import matplotlib.pyplot as plt
from random_subset_support import DATA, NOTE_ASSETS, N_VALUES, K_VALUES, summarize, exact_feasibility


def main():
    NOTE_ASSETS.mkdir(parents=True, exist_ok=True)
    data = np.load(DATA / "simulation_data.npz")
    counts, probabilities, rates, means, average, _, _ = summarize(data["outcomes"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 9, "axes.labelsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 7})
    colors = ["#1c4e80", "#10847b", "#b76e19", "#8a4e91"]
    support_max = int(np.flatnonzero(counts.sum(axis=(0, 1)))[-1])
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#e6e8ec")

    def heatmap(ax, dist, title):
        im = ax.imshow(np.ma.masked_invalid(dist[:, 3:support_max+1].T),
                       origin="lower", aspect="auto", interpolation="nearest",
                       extent=(0.5, 20.5, 2.5, support_max+0.5), cmap=cmap, vmin=0, vmax=1)
        ax.set(title=title, xlabel="Subset size k", ylabel="Minimum support c*")
        ax.set_xticks([1, 3, 5, 10, 15, 20])
        ax.set_yticks([3, 5, 7, 9, 11])
        return im

    fig, axes = plt.subplots(2, 2, figsize=(6.7, 3.9), layout="constrained")
    for ni, ax in enumerate(axes.ravel()):
        im = heatmap(ax, probabilities[ni], f"N = {N_VALUES[ni]}")
    fig.colorbar(im, ax=axes, label="Probability given feasibility", shrink=.9)
    fig.savefig(NOTE_ASSETS / "note_distributions_by_N.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.45), layout="constrained")
    im = heatmap(axes[0], average, "Equal-weight average across N")
    fig.colorbar(im, ax=axes[0], shrink=.8, ticks=[0, .5, 1])
    for ni, N in enumerate(N_VALUES):
        axes[1].plot(K_VALUES, means[ni], color=colors[ni], linewidth=1, label=f"N={N}")
    axes[1].plot(K_VALUES, (average * np.arange(21)).sum(axis=1), color="#111827", linewidth=1.8, label="Average")
    axes[1].axhline(3, color="#687385", linestyle="--", linewidth=.8)
    axes[1].set(title="Conditional mean c*", xlabel="Subset size k", ylabel="Mean c*", xlim=(3, 20))
    axes[1].set_xticks([3, 5, 10, 15, 20])
    axes[1].grid(axis="y", alpha=.2)
    axes[1].legend(frameon=False, loc="upper right", ncol=2, columnspacing=.7, handlelength=1)
    fig.savefig(NOTE_ASSETS / "note_average_distribution.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.7, 2.65), layout="constrained")
    for ni, N in enumerate(N_VALUES):
        ax.plot(K_VALUES, rates[ni], color=colors[ni], linewidth=1.2, label=f"N={N}")
    ax.plot(K_VALUES, [exact_feasibility(int(k)) for k in K_VALUES], "--", color="#111827", linewidth=1.5, label="Uniform-sum benchmark")
    ax.set(xlabel="Subset size k", ylabel="Feasible fraction", xlim=(1, 20), ylim=(-.025, 1.025))
    ax.set_xticks([1, 3, 5, 8, 10, 15, 20])
    ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, loc="lower right", ncol=2)
    fig.savefig(NOTE_ASSETS / "note_feasibility.pdf")
    plt.close(fig)

    rows = []
    for k in [3, 4, 5, 6, 8, 10, 15, 20]:
        ki = k - 1
        row = (f"${k}$ & ${100*rates[:, ki].mean():.2f}\\%$ & "
               f"${(average[ki]*np.arange(21)).sum():.3f}$ & "
               f"${100*average[ki, 3]:.2f}\\%$ \\\\")
        rows.append(row)
    table = (r"\begin{tabular}{@{}rccc@{}}" + "\n" + r"\toprule" + "\n"
             + r"Subset size $k$ & Mean feasibility & Mean $c^\star$ & Probability $c^\star=3$ \\" + "\n"
             + r"\midrule" + "\n" + "\n".join(rows) + "\n"
             + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")
    (NOTE_ASSETS / "note_table.tex").write_text(table)
    print("Generated three vector figures and the numerical table from saved outcomes.")


if __name__ == "__main__":
    main()
