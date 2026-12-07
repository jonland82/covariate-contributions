import numpy as np
from math import floor
def tail_exact(y, N):
    """P(A_k < y) for iid Uniform(0,1), k = floor(y)+1, via spacings divided difference."""
    k = floor(y) + 1; d = k - y; s = 0.0
    for i in range(1, k + 1):
        den = float(i) ** (N + 1 - k) * np.prod([i - j for j in range(1, k + 1) if j != i])
        s += max(i - d, 0.0) ** N / den
    return s
rng = np.random.default_rng(3)
for y in [0.6, 1.5, 2.1, 2.4, 2.8, 3.0, 4.7]:
    for N in [6, 10, 20, 40]:
        if N <= y: continue
        V = -np.sort(-rng.random((400000, N)), 1); C = np.cumsum(V, 1); k = floor(y) + 1
        print(f"y={y} N={N} sim P(A_k<y)={(C[:, k-1] < y).mean():.5f} exact={tail_exact(y, N):.5f}")
