"""Build the paper's figures from recorded results."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "manuscript_figures"
OUT.mkdir(exist_ok=True)
NAVY, TEAL, GOLD = "#233E58", "#008577", "#B37A22"
GRAY = "#65717D"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 11,
    "axes.titleweight": "medium", "axes.titlepad": 12,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#CBD2D8", "axes.labelcolor": NAVY,
    "text.color": NAVY, "xtick.color": GRAY, "ytick.color": GRAY,
    "grid.color": "#E9EDF0", "grid.linewidth": .7,
    "pdf.fonttype": 42, "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


# A population whose exact global optimum is known.
data = pd.read_csv(ROOT / "gap_theory_results/population_control.csv")
data = data[data.kind == "variance_one"]
fig, ax = plt.subplots(figsize=(6.5, 3.35), layout="constrained")
series = [
    ("exact_global_005_width", NAVY, "^", "Global reconstruction"),
    ("shared_local_95_width", GOLD, "s", "Shared local capacity"),
    ("mean_local", TEAL, "o", "Local minimum support"),
]
for column, color, marker, label in series:
    ax.loglog(data.N, data[column], color=color, marker=marker,
              ms=4, lw=1.7, label=label)
    last = data.iloc[-1]
    ax.annotate(f"{last[column]:,.0f}", (last.N, last[column]),
                xytext=(7, 0), textcoords="offset points",
                va="center", fontsize=9, color=color, fontweight="bold")
ax.loglog(data.N, data.theta, color=TEAL, lw=.9, ls=(0, (3, 3)), alpha=.6)
ax.loglog(data.N, 4 * data.theta, color=GOLD, lw=.9, ls=(0, (3, 3)), alpha=.6)
ax.set(xlabel="Available features  N", ylabel="Required features",
       title="A growing gap at constant output variance", xlim=(24, 22000))
ax.set_xticks([30, 100, 1000, 10000], ["30", "100", "1,000", "10,000"])
ax.set_yticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"])
ax.grid(axis="y", which="major")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.text(.98, .03, "Dashed curves: leading local asymptotics",
        transform=ax.transAxes, ha="right", fontsize=7, color=GRAY)
save(fig, "theory_separation")

# Local means versus widths from held-out subset selection.
data = pd.read_csv(ROOT / "results/full_width_comparison.csv")
data = data[data.model == "logistic"].set_index("dataset")
order = ["breast_cancer", "digits_ge5", "independent60"]
fig, ax = plt.subplots(figsize=(6.5, 2.8), layout="constrained")
for y, name in enumerate(order):
    row = data.loc[name]
    ax.plot([row.m, row.k_mean], [y, y], color="#D4DCE2", lw=2, zorder=1)
    ax.plot(row.m, y, "o", color=TEAL, ms=7, zorder=3)
    ax.errorbar(row.k_mean, y,
                xerr=np.array([[row.k_mean-row.k_min], [row.k_max-row.k_mean]]),
                fmt="s", color=NAVY, ms=6, capsize=4, lw=2, zorder=3)
    ax.annotate(f"{row.m:.2f}", (row.m, y), xytext=(0, -17),
                textcoords="offset points", ha="center", color=TEAL, fontsize=8)
    label = f"{row.k_min:.0f}–{row.k_max:.0f}" if row.k_min != row.k_max else f"{row.k_mean:.0f}"
    ax.annotate(label, (row.k_mean, y), xytext=(0, 11),
                textcoords="offset points", ha="center", color=NAVY, fontsize=8)
ax.plot(53.667, 2, "D", color=GOLD, ms=6)
ax.annotate("53–54 exact", (53.667, 2), xytext=(-12, -17),
            textcoords="offset points", ha="center", fontsize=8, color=GOLD)
ax.set_yticks(range(3), ["Breast cancer · 30 inputs", "Digits · 61 inputs",
                         "Independent · 60 inputs"])
ax.invert_yaxis()
ax.set(xlim=(0, 65), ylim=(2.65, -.65), xlabel="Feature count",
       title="Small local explanations, larger shared predictors")
ax.grid(axis="x")
handles = [
    Line2D([], [], marker="o", color=TEAL, ls="", label="Mean local support"),
    Line2D([], [], marker="s", color=NAVY, ls="", label="Selected global width"),
    Line2D([], [], marker="D", color=GOLD, ls="", label="Population optimum"),
]
ax.legend(handles=handles, frameon=False, fontsize=7, ncol=3,
          loc="upper center", bbox_to_anchor=(.5, -.28))
save(fig, "heldout_feature_counts")

# Compare prospective proxies on exactly the same reliable cells.
data = pd.read_csv(ROOT / "reuse_results/prospective_cell_metrics.csv")
data = data[(data.target.astype(str) == "2") & (data.epsilon == .05)]
colors = {"breast_cancer": NAVY, "digits_ge5": GOLD, "independent60": TEAL}
markers = {"logistic": "o", "xgb_fixed": "s", "xgb_scaled": "^"}
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.05), layout="constrained", sharey=True)
for ax, column, title, xlabel in zip(
        axes, ["m", "effective"], ["Mean support", "Effective feature pool"],
        ["Training mean support  m", "Training effective pool  D"]):
    for _, row in data.iterrows():
        ax.scatter(row[column], row.k, s=32, marker=markers[row.model],
                   color=colors[row.dataset], edgecolor="white", linewidth=.35)
    rho = spearmanr(data[column], data.k).statistic
    ax.set(xlabel=xlabel, title=title, ylim=(0, 65))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.text(.96, .05, f"Rank correlation  {rho:.2f}", transform=ax.transAxes,
            va="bottom", ha="right", fontsize=8, color=GRAY)
axes[0].set_ylabel("Validation-selected global width")
handles = [Line2D([], [], marker="o", color=color, ls="", label=name)
           for name, color in [("Breast cancer", NAVY), ("Digits", GOLD), ("Independent", TEAL)]]
handles += [Line2D([], [], marker=markers[name], color=GRAY, ls="", label=label)
            for name, label in [("logistic", "Logistic"), ("xgb_fixed", "Fixed XGB"),
                                ("xgb_scaled", "Scaled XGB")]]
fig.legend(handles=handles, frameon=False, fontsize=7, ncol=6,
           loc="outside lower center")
save(fig, "reuse_predicts_width")
