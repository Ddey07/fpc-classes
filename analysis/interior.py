"""interior.py -- confirmation test for a strictly oscillatory covariance (interior of the oscillatory class, up to diagonal measurement error).

H0: theta_min <= 0   against   H1: theta_min > 0,
theta_min = min over diagonal-free blocks (rows consecutive, columns disjoint; orders 1..k; order 3 two-sided only) of
sign(det Sigma[I, J]) * smallest canonical correlation of (X_I, X_J).
Intersection-union test: reject (confirm) iff every block has theta_hat_j / se_j > z_{1-alpha}; p-value = max_j (1 - Phi(t_j)).
Equivalently the lower confidence bound min_j (theta_hat_j - z se_j) is positive. No multiplicity adjustment is needed
(each component test has level alpha at theta_j = 0).
Standard errors: 'common' = sqrt((1 + kappa) / N) (asymptotic sd of a zero canonical correlation, kappa = Mardia kurtosis),
'iid' = bootstrap sd per block, 'block' = moving-block bootstrap sd per block (serial dependence).

Usage (from analysis/):  python3 interior.py   -> ../output/interior.json   (Supplementary Table S2, yield curves)
"""
import sys, os, json, numpy as np
from scipy.stats import norm
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'simulations', 'study2'))
import simlib as sl

def mardia_kappa(X):
    """Excess multivariate kurtosis kappa = b_{2,p} / {p (p + 2)} - 1 (Mardia, 1970)."""
    Xc = X - X.mean(0); N, p = Xc.shape; Si = np.linalg.inv(Xc.T @ Xc / N)
    d = np.einsum('ij,jk,ik->i', Xc, Si, Xc); return max(float(np.mean(d ** 2) / (p * (p + 2)) - 1), 0.0)

def thetas(R, sets, k):
    t = sl.pivots12(R, sets)
    return np.concatenate([t, sl.pivots3(R, sets.full3)], -1) if k == 3 else t

def boot_R(X, B, rng, block=None):
    N = len(X); out = np.empty((B, X.shape[1], X.shape[1]))
    for b in range(B):
        if block is None: idx = rng.integers(0, N, N)
        else:
            starts = rng.integers(0, N - block + 1, size=int(np.ceil(N / block))); idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:N]
        out[b] = sl.cov_stack(X[idx][None])[1][0]
    return out

def confirm(X, k, B=999, seed=1, block=None, alpha=0.05):
    N, p = X.shape; X = X - X.mean(0); sets = sl.Sets(p, full3=(k == 3)); R = sl.cov_stack(X[None])[1][0]; th = thetas(R, sets, k)
    rng = np.random.default_rng(seed); kap = mardia_kappa(X); res = dict(N=N, p=p, k=k, m=int(len(th)), kappa=round(kap, 3), theta_min=float(th.min()))
    ses = {'common': np.full(len(th), np.sqrt((1 + kap) / N))}
    if B:
        ses['iid'] = thetas(boot_R(X, B, rng), sets, k).std(0, ddof=1)
        if block: ses[f'block{block}'] = thetas(boot_R(X, B, rng, block), sets, k).std(0, ddof=1)
    z = norm.ppf(1 - alpha)
    for nm, se in ses.items():
        t = th / se; j = int(np.argmin(t))
        res[nm] = dict(t_min=round(float(t.min()), 3), p_value=float(1 - norm.cdf(t.min())), lower_bound=round(float((th - z * se).min()), 4), confirmed=bool(t.min() > z), weakest_block=int(j), theta_at_weakest=round(float(th[j]), 4))
    return res

if __name__ == '__main__':
    D = os.path.join(HERE, '..', 'data'); OUT = os.path.join(HERE, '..', 'output'); os.makedirs(OUT, exist_ok=True); out = {}
    for lab, f in [('Bundesbank', 'bbk/logret_1980_2004.csv'), ('Federal Reserve', 'fed/fed_diff.csv')]:
        X = np.loadtxt(os.path.join(D, f), delimiter=','); X = X[:, X.std(0) > 1e-12]
        for k in (2, 3):
            r = confirm(X, k, B=999, block=12); out[f'{lab} k={k}'] = r
            print(f'{lab:16s} k={k}  theta_min {r["theta_min"]:.3f}  t_min (analytic / curve / block) '
                  f'{r["common"]["t_min"]:.2f} / {r["iid"]["t_min"]:.2f} / {r["block12"]["t_min"]:.2f}  p-value '
                  f'{r["common"]["p_value"]:.3f} / {r["iid"]["p_value"]:.3f} / {r["block12"]["p_value"]:.3f}', flush=True)
    json.dump(out, open(os.path.join(OUT, 'interior.json'), 'w'), indent=1)
