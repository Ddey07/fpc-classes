"""counterexample.py -- eigenvectors on 8 points whose Chebyshev minors of orders 1 to 3 at lag 2 are all positive, while the
third eigenvector changes sign only once on the full grid (Supplementary Table S13, Section S9). Rounded to 3 decimals.
Usage (from analysis/): python3 counterexample.py   (about 15 seconds)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'simulations', 'study4')); import simlib as sl
rng = np.random.default_rng(5); p = 8; best = None
def check(V):
    m = min(float((np.sign(x.sum()) * x).min()) for x in sl.cheb_minors(V, 3, 2))
    return m, sl.s_minus(np.where(np.abs(V[:, 2]) < 1e-9, 0, V[:, 2]))
for it in range(100000):
    f1 = rng.uniform(0.6, 1.4, p); u = np.empty(p); u[0::2] = np.sort(rng.normal(0, 2, 4)); u[1::2] = np.sort(rng.normal(0, 2, 4))
    w = np.empty(p)
    for c in (0, 1): w[c::2] = np.abs(rng.normal(1, .5)) * (u[c::2] - rng.normal(0, 1.5)) ** 2
    Q, Rr = np.linalg.qr(np.column_stack([f1, f1 * u, f1 * w])); Q = Q * np.sign(np.diag(Rr))
    if Q[:, 0].min() <= 0: continue
    m, s3 = check(Q)
    if s3 < 2 and m > 0:
        Vr = np.round(Q, 3); mr, s3r = check(Vr)
        if mr > 0.01 and s3r < 2 and (best is None or mr > best[0]): best = (mr, Vr)
print('best rounded margin', best[0]); V = best[1]
print('gram', np.round(V.T @ V, 3)); print(V.T.tolist())
for c in (0, 1): print('subgrid', c, [sl.s_plus(V[c::2, j]) for j in range(3)])
print('S- full', [sl.s_minus(V[:, j]) for j in range(3)])
