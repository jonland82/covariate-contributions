"""Minimum support c* of positive SHAP contributions as a function of model width N.

For each dataset, each width N, and R random feature subsets of size N, fit
  - logistic regression (exact linear SHAP: phi_i = beta_i (x_i - mean x_i)),
  - XGBoost with a fixed budget of 150 trees,
  - XGBoost with a budget scaled with width, 25*N trees (min 150),
and compute TreeSHAP / linear SHAP contributions on the log-odds scale. For a
target gap y (log-odds), candidate values are the positive contributions of one
prediction; feasibility is sum of positives >= y and c* is the greedy minimum
support. Usage: python shap_width.py OUTDIR
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SEED = 20261207
TARGETS = (1.0, 2.0, 3.0)
R = 12
rng = np.random.default_rng(SEED)

def cstar_rows(pos, y):
    s = -np.sort(-pos, axis=1); c = np.cumsum(s, axis=1)
    feas = c[:, -1] >= y
    cs = (c < y).sum(axis=1) + 1
    return feas, cs

def datasets():
    X, yb = load_breast_cancer(return_X_y=True)
    yield "breast_cancer", X, yb, [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 21, 24, 27, 30]
    X, d = load_digits(return_X_y=True)
    X = X[:, X.std(0) > 0]
    yield "digits_ge5", X, (d >= 5).astype(int), [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 25, 30, 40, 50, 61]
    g = np.random.default_rng(1)
    n, P = 3000, 60
    X = g.standard_normal((n, P))
    yb = (g.random(n) < 1 / (1 + np.exp(-(X @ np.full(P, 0.35))))).astype(int)
    yield "independent60", X, yb, [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 25, 30, 40, 50, 60]

def fit_shap(model, Xc, yb, seed):
    if model == "logistic":
        m = LogisticRegression(C=1.0, max_iter=5000).fit(Xc, yb)
        return m.coef_[0] * (Xc - Xc.mean(0))
    trees = 150 if model == "xgb_fixed" else max(150, 25 * Xc.shape[1])
    m = xgb.XGBClassifier(n_estimators=trees, max_depth=3, learning_rate=0.1, subsample=0.8,
                          random_state=seed, n_jobs=8, verbosity=0, tree_method="hist")
    m.fit(Xc, yb)
    return m.get_booster().predict(xgb.DMatrix(Xc), pred_contribs=True)[:, :-1]

rows = []
for name, X, yb, Ns in datasets():
    X = StandardScaler().fit_transform(X)
    for N in Ns:
        for r in range(R):
            cols = rng.choice(X.shape[1], N, replace=False)
            for model in ("logistic", "xgb_fixed", "xgb_scaled"):
                t0 = time.time()
                phi = fit_shap(model, X[:, cols], yb, r)
                pos = np.clip(phi, 0, None); tot = pos.sum(1)
                rec = dict(dataset=name, model=model, N=N, rep=r, rows=len(phi),
                           abs_phi=float(np.abs(phi).mean()),
                           top_share=float(np.median(pos.max(1)[tot > 0] / tot[tot > 0])) if (tot > 0).any() else np.nan)
                for y in TARGETS:
                    feas, cs = cstar_rows(pos, y)
                    rec[f"feas_{y:g}"] = float(feas.mean())
                    rec[f"nfeas_{y:g}"] = int(feas.sum())
                    rec[f"mean_c_{y:g}"] = float(cs[feas].mean()) if feas.any() else np.nan
                rows.append(rec)
        print(name, N, "done", flush=True)

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame(rows); df.to_csv(out / "shap_width_runs.csv", index=False)
json.dump(dict(seed=SEED, targets=TARGETS, reps=R, xgb=dict(max_depth=3, learning_rate=0.1, subsample=0.8,
          fixed_trees=150, scaled_trees="max(150, 25N)"), logistic=dict(C=1.0), features="standardized"),
          open(out / "parameters.json", "w"), indent=2)
