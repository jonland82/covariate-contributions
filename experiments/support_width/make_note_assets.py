"""Figures and table for the note. Run from any working directory."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from pathlib import Path
BLUE, INK, GRAY, MUTED = "#1c4e80", "#111827", "#7c8795", "#687385"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 9, "axes.labelsize": 8})
BASE = Path(__file__).resolve().parent
out = BASE / "results/note_assets"; out.mkdir(parents=True, exist_ok=True)

# ---------- Figure 1: theory ----------
S = np.load(BASE / "support_theory/results/support_surface.npz")
th, Ns, M = S["thetas"], S["Ns"], S["mean"]
r0 = np.floor(th + 1e-9) + 1
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.45), layout="constrained")
cmap = plt.get_cmap("Blues").copy(); cmap.set_bad("#e6e8ec")
im = ax[0].imshow(M - r0[:, None], origin="lower", aspect="auto", cmap=cmap, norm=PowerNorm(0.45, 0, 9),
                  extent=(Ns[0]-.5, Ns[-1]+.5, th[0]-.05, th[-1]+.05), interpolation="nearest")
ax[0].plot(2*th + 1, th, color=INK, lw=0.9, ls="--")
ax[0].text(70, 13.2, r"$N=2\theta+1$", fontsize=7, color=INK)
ax[0].set(xlabel="candidates $N$", ylabel=r"target $\theta=y/B$", title=r"A. Excess $m_N-r_0$", xlim=(1, 120))
fig.colorbar(im, ax=ax[0], shrink=.85, ticks=[0, .5, 2, 5, 9])
for t, ls in [(6.0, "-"), (12.0, "-")]:
    i = np.argmin(abs(th - t)); n = Ns.astype(float)
    ax[1].plot(Ns, M[i], color=BLUE if t == 6 else INK, lw=1.3, label=fr"simulation, $\theta={t:g}$")
    fl = np.where(n > 2*t, n - np.sqrt(np.clip(n*n - 2*t*n, 0, None)) + .5, np.nan)
    ax[1].plot(Ns, fl, color=GRAY, lw=1, ls="--")
    ax[1].axhline(np.floor(t)+1, color=MUTED, lw=.6, ls=":")
ax[1].plot([], [], color=GRAY, ls="--", lw=1, label="fluid limit")
ax[1].set(xlabel="candidates $N$", ylabel=r"$m_N=E[c^\star\mid F_N]$", title="B. Ridge and fluid descent", xlim=(1, 120))
ax[1].legend(frameon=False, fontsize=6.5)
T = json.load(open(BASE / "support_theory/results/tail_exact_vs_leading.json"))
cols = {"2.1": "#9ecae1", "2.4": "#4a89c2", "2.7": BLUE, "3.0": INK}
for t, v in T.items():
    ax[2].semilogy(v["N"], v["exact"], color=cols[t], lw=1.3, label=fr"$\theta={t}$, $\delta={np.floor(float(t))+1-float(t):.1f}$")
    ax[2].semilogy(v["N"], v["lead"], color=cols[t], lw=.9, ls="--")
ax[2].set(ylim=(1e-6, 1.2), xlabel="candidates $N$", ylabel=r"$P(c^\star>r_0\mid F_N)$", title="C. Slack sets the decay")
ax[2].legend(frameon=False, fontsize=6.5, loc="lower left")
fig.savefig(out / "fig_theory.pdf"); fig.savefig(out / "fig_theory.png", dpi=170); plt.close(fig)

# ---------- Figure 2: SHAP width ----------
df = pd.read_csv(BASE / "shap_width/results/data/shap_width_runs.csv")
Y = 2
def pooled(g):
    w = g[f"nfeas_{Y}"]; m = g[f"mean_c_{Y}"]
    ok = w > 0
    mean = (m[ok] * w[ok]).sum() / w[ok].sum() if w[ok].sum() >= 30 else np.nan
    per = m[ok]; se = per.std(ddof=1) / np.sqrt(len(per)) if len(per) > 2 and not np.isnan(mean) else np.nan
    return pd.Series(dict(mean=mean, se=se, phi=g["abs_phi"].mean(), feas=g[f"feas_{Y}"].mean(), nfeas=w.sum()))
agg = df.groupby(["dataset", "model", "N"]).apply(pooled, include_groups=False).reset_index()
agg.to_csv(BASE / "shap_width/results/data/summary_y2.csv", index=False)
names = {"breast_cancer": "Breast cancer (30, correlated)", "digits_ge5": "Digits, label $\\geq5$ (61 pixels)",
         "independent60": "Independent signal (60)"}
sty = {"logistic": dict(color=INK, ls="-", label="logistic (linear SHAP)"),
       "xgb_fixed": dict(color=GRAY, ls="--", label="XGBoost, 150 trees"),
       "xgb_scaled": dict(color=BLUE, ls="-", label=r"XGBoost, $\max(150,25N)$ trees")}
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.3), layout="constrained", sharex="col")
for j, d in enumerate(names):
    for mdl, s in sty.items():
        a = agg[(agg.dataset == d) & (agg.model == mdl)]
        ax[0, j].plot(a.N, a["mean"], marker="o", ms=2.2, lw=1.2, **s)
        ax[0, j].fill_between(a.N, a["mean"] - a.se, a["mean"] + a.se, color=s["color"], alpha=.12, lw=0)
        ax[1, j].plot(a.N, a.phi / a.phi.iloc[0], marker="o", ms=2.2, lw=1.2, **{k: v for k, v in s.items() if k != "label"})
    ax[1, j].axhline(1, color=MUTED, lw=.6, ls=":")
    ax[0, j].set_title(names[d]); ax[1, j].set_xlabel("features in model $N$")
ax[0, 0].set_ylabel(r"$E[c^\star\mid F]$, $y=2$ log-odds"); ax[1, 0].set_ylabel(r"$s(N)/s(1)$, mean $|\phi_i|$")
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False, fontsize=7)
fig.savefig(out / "fig_shap.pdf"); fig.savefig(out / "fig_shap.png", dpi=170); plt.close(fig)

# ---------- Table: second-half diagnostic ----------
rows = []
for d in names:
    for mdl in sty:
        a = agg[(agg.dataset == d) & (agg.model == mdl)].dropna(subset=["mean"]).reset_index(drop=True)
        Nmax = a.N.max(); h = a.iloc[(a.N - Nmax / 2).abs().idxmin()]; last = a.iloc[-1]
        k = a["mean"].idxmax()
        rows.append(dict(dataset=d, model=mdl, Npeak=int(a.N[k]), peak=a["mean"][k], Nh=int(h.N), mh=h["mean"],
                         Nmax=int(Nmax), final=last["mean"], drift=last.phi / h.phi, dm=last["mean"] - h["mean"]))
tab = pd.DataFrame(rows); tab.to_csv(BASE / "shap_width/results/data/shape_table_y2.csv", index=False); print(tab.round(3))
lab = {"breast_cancer": "Breast cancer", "digits_ge5": "Digits", "independent60": "Independent"}
mlab = {"logistic": "Logistic", "xgb_fixed": "XGBoost, fixed", "xgb_scaled": "XGBoost, scaled"}
with open(out / "shape_table.tex", "w") as f:
    f.write("\\begin{tabular}{llrrrrr}\n\\toprule\n")
    f.write("Data & Model & $N_{1/2}\\to N_{\\max}$ & $m(N_{1/2})$ & $m(N_{\\max})$ & $\\Delta m$ & $s(N_{\\max})/s(N_{1/2})$\\\\\n\\midrule\n")
    for i, r in tab.iterrows():
        f.write(f"{lab[r.dataset] if i % 3 == 0 else ''} & {mlab[r.model]} & {r.Nh}$\\to${r.Nmax} & {r.mh:.2f} & {r.final:.2f} & ${r.dm:+.2f}$ & {r.drift:.2f}\\\\\n")
        if i % 3 == 2 and i < 8: f.write("\\addlinespace[2pt]\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
