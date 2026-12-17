"""Power of the Chebyshev confirm test as a function of the spacing D (all lags), p = 48, N = 1000 and 3000.
Standard errors are taken from Monte Carlo (oracle), so the curve shows the shape, not the exact bootstrap power.
Also: resolution index m(D) = min_t s / tau, and the largest angle increment over a window (k = 2)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'study2'))
import simlib as sl
from scipy.stats import norm
z = norm.ppf(.95); p = 48; R = 400; out = {}
for nm in ('ou', 'se', 'matern32', 'greens', 'mcos0.2', 'oumix', 'tilt', 'cheb_int'):
    S, t, w = sl.make_design(nm, p); L = np.linalg.cholesky(S + 1e-9 * np.eye(p)); lam, V0 = sl.eig_desc(S); V0 = V0[:, :4]
    rng = np.random.default_rng(7); Vs = {}
    for N in (1000, 3000):
        A = []
        for _ in range(R):
            X = sl.gen_curves(L, N, 'gauss', rng); _, Vh = sl.eig_desc(np.cov(X.T)); Vh = Vh[:, :4] * np.sign(np.sum(Vh[:, :4] * V0, 0)); A.append(Vh)
        Vs[N] = np.array(A)
    for k in (2, 3):
        rows = []
        for lag in range(1, 47):
            if (k - 1) * lag >= p - 2: break
            pop = sl.cheb_minors(V0, k, lag); ori = [np.sign(x.sum()) or 1. for x in pop]; s = np.concatenate([o * x for o, x in zip(ori, pop)])
            if s.min() <= 1e-8: rows.append((lag, None, None, None)); continue
            rec = [lag]
            for N in (1000, 3000):
                sh = np.concatenate([o * x for o, x in zip(ori, sl.cheb_minors(Vs[N], k, lag))], axis=-1); tau = sh.std(0)
                if N == 1000: rec.append(float(np.min(s / (tau * np.sqrt(N)))))
                rec.append(float(np.mean((sh / tau).min(1) > z)))
            rows.append(tuple(rec))
        out[f'{nm}_k{k}'] = rows
        ok = [r for r in rows if r[1] is not None]
        if not ok: print(f'{nm:9s} k={k}: not Chebyshev at any spacing'); continue
        b1 = max(ok, key=lambda r: r[2]); b3 = max(ok, key=lambda r: r[3]); bm = max(ok, key=lambda r: r[1])
        smallest = lambda col, thr: next((r[0] for r in ok if r[col] >= thr), None)
        print(f"{nm:9s} k={k}: index m max at lag {bm[0]} ({bm[0] / (p - 1):.2f} of domain) | power N=1000 max {b1[2]:.2f} at lag {b1[0]} ({b1[0] / (p - 1):.2f}), "
              f"N=3000 max {b3[3]:.2f} at lag {b3[0]} ({b3[0] / (p - 1):.2f}) | smallest spacing with power >= 0.8: N=1000 {smallest(2, .8)}, N=3000 {smallest(3, .8)}")
        print('          power N=3000 by lag: ' + ' '.join(f'{r[0]}:{r[3]:.2f}' for r in ok if r[0] in (1, 2, 4, 6, 9, 12, 15, 17, 20, 25, 30, 35, 40, 45)))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'summaries', 'study3', 'spacing_curve.json'), 'w'))
