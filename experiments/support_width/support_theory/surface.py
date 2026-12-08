"""Monte Carlo support surface m(N, theta) for iid Uniform(0,1) candidates, plus exact tails.
Usage: python surface.py OUTDIR"""
import sys, json, numpy as np
from math import floor, factorial, comb
from pathlib import Path
rng = np.random.default_rng(20261207)
thetas = np.round(np.arange(0.2, 15.01, 0.1), 2); Ns = np.arange(1, 121); L = 4000
M = np.full((len(thetas), len(Ns)), np.nan); Q = np.zeros_like(M)
for j, N in enumerate(Ns):
    V = -np.sort(-rng.random((L, N)), 1); C = np.cumsum(V, 1)
    for i, t in enumerate(thetas):
        f = C[:, -1] >= t; Q[i, j] = f.mean()
        if f.sum() >= 40: M[i, j] = ((C[f] < t).sum(1) + 1).mean()
def H(N, r, t):  # Landers' exact formula, P(A_r < theta)
    if r <= t: return 1.0
    return sum((-1)**k * comb(r-1, k) * (t-k)**N / (r-k)**(N-r+1) for k in range(floor(t)+1)) / factorial(r-1)
def exact_tail(N, t):  # P(c* > r0 | F_N)
    r0 = floor(t) + 1; hN = H(N, N, t)
    return (H(N, r0, t) - hN) / (1 - hN)
def lead(N, t):
    r0 = floor(t) + 1; d = r0 - t
    return r0**(r0-1) / factorial(r0-1) * (1 - d/r0)**N
tails = {}
for t in [2.1, 2.4, 2.7, 3.0]:
    n0 = floor(t) + 2
    tails[str(t)] = dict(N=list(range(n0, 61)), exact=[exact_tail(N, t) for N in range(n0, 61)],
                         lead=[lead(N, t) for N in range(n0, 61)])
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / "support_surface.npz", thetas=thetas, Ns=Ns, mean=M, feas=Q, lists_per_cell=L)
json.dump(tails, open(out / "tail_exact_vs_leading.json", "w"))
# diagnostics
for t in [3.0, 6.0, 9.0, 12.0, 15.0]:
    i = np.argmin(abs(thetas - t)); row = M[i]; k = np.nanargmax(row)
    for N in [int(2*t+2), 40, 80, 120]:
        if N > 2*t: print(f"theta={t} N={N} sim={row[N-1]:.2f} fluid={N-np.sqrt(N*N-2*t*N)+0.5:.2f}")
    print(f"theta={t} peakN={Ns[k]} peak={row[k]:.2f} ratio={row[k]/Ns[k]:.3f} feas_at_peak={Q[i,k]:.2f}")
for t, v in tails.items():
    for N in [10, 20, 40]:
        ix = v["N"].index(N); print(t, N, "exact %.5f lead %.5f" % (v["exact"][ix], v["lead"][ix]))
