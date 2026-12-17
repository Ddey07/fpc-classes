"""data_analysis.py -- class report of the four data sets (Section 6, Table 2, Figure 4, Supplementary Figure S6).

For each data set, k = 2, 3 and lag g in {1, 2, 4, 8, 16, 32} (where the windows fit):
  raw p-values  confirm S(g) [band + eigengap], confirm C(g) [1 - Phi(min(t_min, t_gap))],
                rule out O [two-step, full or dyadic set], rule out C(g) and S(g) [counted only if t_gap > 3]
  adjusted p-values of P2 (alpha = 0.05):
      confirm C   2 p_cC                      confirm S   2 min(p_cS, p_cC)   (a confirmed C(g) implies S(g))
      rule out O  p_O                         rule out C  max(p_O, p_rC)      rule out S  max(p_O, p_rC, 2 p_rS)
  interval [l, u] on 0 outside S(g), 1 S(g) minus C(g), 2 C(g) minus O, 3 O:
      l = 2 if adj confirm C <= alpha, else 1 if adj confirm S <= alpha, else 0
      u = 3 unless adj rule out O <= alpha; then 2 unless adj rule out C <= alpha; then 1 unless adj rule out S <= alpha; else 0
Resampling: iid curves (NHANES), participants (glucose), moving blocks of 12 months (yields). B = 999, seed 1.
Inputs: the files written by the scripts in ../data (see the README).
Usage (from analysis/): python3 data_analysis.py [B]   -> ../output/data_results.json   (about 10 minutes)
"""
import sys, os, json, time, csv
import numpy as np
from scipy.stats import norm
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'simulations', 'study4'))
import simlib as sl

B = int(sys.argv[1]) if len(sys.argv) > 1 else 999
A = 0.05
OLEV = tuple(sorted(set(np.round(np.geomspace(0.001, 0.5, 28), 5).tolist()) | {0.0125, 0.025, 0.05, 0.10}))
U = os.path.join(HERE, '..', 'data')
OUT = os.path.join(HERE, '..', 'output'); os.makedirs(OUT, exist_ok=True)

def draws(N, B, rng, kind, groups=None, block=12):
    if kind == 'iid': return rng.integers(0, N, size=(B, N))
    if kind == 'cluster':
        G = list(groups.values()); return [np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))]) for _ in range(B)]
    nb = int(np.ceil(N / block)); out = []
    for _ in range(B):
        st = rng.integers(0, N - block + 1, size=nb); out.append((st[:, None] + np.arange(block)[None, :]).ravel()[:N])
    return out

def stack(X, idx):
    S = np.empty((len(idx), X.shape[1], X.shape[1])); R = np.empty_like(S)
    for b, d in enumerate(idx):
        s, r = sl.cov_stack(X[d][None]); S[b], R[b] = s[0], r[0]
    return S, R

def p_two_step(t, d):
    for a, r in zip(OLEV, sl.two_step(t, d, levels=OLEV)):
        if r: return a
    return 1.0

def lb_p(V, Vb):
    """Native lower-bound certificate: every vector in the entry band has at least j-1 sign changes (j <= k). p-value by bisection."""
    seV = Vb.std(0, ddof=1); seV[seV == 0] = 1e-12; Me = np.max(np.abs(Vb - V) / seV, axis=(1, 2))
    def cert(q):
        sV = np.where(V - q * seV > 0, 1, np.where(V + q * seV < 0, -1, 0))
        for j in range(V.shape[1]):
            c = sV[:, j][sV[:, j] != 0]
            if len(c) == 0 or int(np.sum(np.diff(c) != 0)) < j: return False
        return True
    return sl._pval(cert, Me)

def interval(adj):
    lo = 2 if adj['confirm_C'] <= A else (1 if adj['confirm_S'] <= A else 0)
    hi = 3 if adj['rule_out_O'] > A else (2 if adj['rule_out_C'] > A else (1 if adj['rule_out_S'] > A else 0))
    return lo, hi

def run(name, X, kind, grid, unit, groups=None, o3_full=True, seed=1):
    t0 = time.time(); N, p = X.shape; rng = np.random.default_rng(seed); X = X - X.mean(0); n_eff = len(groups) if groups else N
    idx = draws(N, B, rng, kind, groups)
    S, R = sl.cov_stack(X[None]); S, R = S[0], R[0]; Sb, Rb = stack(X, idx)
    lam, V = sl.eig_desc(S); lamb, Vb = sl.eig_desc(Sb); V = V[:, :4]; Vb = Vb[:, :, :4]
    V = V * np.where(V.sum(0) >= 0, 1.0, -1.0)
    sg = np.sign(np.einsum('bij,ij->bj', Vb, V)); sg[sg == 0] = 1; Vb = Vb * sg[:, None, :]
    step = float(np.diff(grid)[0]) if np.allclose(np.diff(grid), np.diff(grid)[0]) else None
    res = dict(name=name, N=N, n_eff=n_eff, p=p, resampling=kind, B=B, unit=unit, grid_step=step,
               var_explained=[round(float(x), 4) for x in (lam[:4] / lam.sum())],
               grid=[float(x) for x in grid], eigvec=[[round(float(v), 6) for v in V[:, j]] for j in range(V.shape[1])])
    # oscillation rule-out (does not depend on the spacing)
    sets = sl.Sets(p, full3=o3_full); sc = np.sqrt(n_eff)
    th12 = sl.pivots12(R, sets); thb12 = sl.pivots12(Rb, sets); sl.clean(th12, thb12); t12 = th12 * sc; d12 = (thb12 - th12) * sc
    O = dict(O2_full=p_two_step(t12, d12), O2_dyadic=p_two_step(t12[sets.dy12], d12[:, sets.dy12]),
             theta2=round(float(th12.min()), 4))
    th3 = sl.pivots3(R, sets.dy3); thb3 = sl.pivots3(Rb, sets.dy3); sl.clean(th3, thb3)
    O['O3_dyadic'] = p_two_step(np.concatenate([t12[sets.dy12], th3 * sc]), np.concatenate([d12[:, sets.dy12], (thb3 - th3) * sc], 1))
    O['theta3_dyadic'] = round(float(min(th12[sets.dy12].min(), th3.min())), 4)
    if o3_full:
        th3f = sl.pivots3(R, sets.full3); thb3f = sl.pivots3(Rb, sets.full3, dtype=np.float32).astype(np.float64); sl.clean(th3f, thb3f)
        O['O3_full'] = p_two_step(np.concatenate([t12, th3f * sc]), np.concatenate([d12, (thb3f - th3f) * sc], 1)); O['theta3'] = round(float(min(th12.min(), th3f.min())), 4)
    res['O'] = O
    for k in (2, 3):
        gap = -np.diff(lam[:k + 1]); gapb = -np.diff(lamb[:, :k + 1], axis=1); gt = float((gap / gapb.std(0, ddof=1)).min())
        full, dy = O.get(f'O{k}_full'), O[f'O{k}_dyadic']
        pO = min(1.0, 2 * min(full, dy)) if full is not None else dy
        rows = []
        for g in [g for g in (1, 2, 4, 8, 16, 32) if (k - 1) * g <= p - 2]:
            m = sl.cheb_minors(V, k, g); mb = sl.cheb_minors(Vb, k, g); ori = [np.sign(x.sum()) or 1.0 for x in m]
            gg = np.concatenate([o * x for o, x in zip(ori, m)]); ggb = np.concatenate([o * x for o, x in zip(ori, mb)], axis=1)
            se = ggb.std(0, ddof=1); se[se == 0] = np.inf; tmin = float((gg / se).min())
            p_cC = float(norm.sf(min(tmin, gt)))
            if k == 3 and g >= 2: p_cC = max(p_cC, lb_p(V[:, :k], Vb[:, :, :k]))          # C_3(g) includes the native lower bound
            p_rC = float(sl.cheb_consistency(gg, ggb, n_eff)) if gt > 3 else 1.0
            p_cS, p_rS = sl.s_pvalues(V[:, :k], Vb[:, :, :k], gt, g)
            if gt <= 3: p_rS = 1.0
            raw = dict(confirm_S=round(p_cS, 4), confirm_C=round(p_cC, 4), rule_out_O=pO, rule_out_C=round(p_rC, 4), rule_out_S=round(p_rS, 4))
            adj = dict(confirm_C=min(1.0, 2 * p_cC), confirm_S=min(1.0, 2 * min(p_cS, p_cC)), rule_out_O=pO,
                       rule_out_C=max(pO, p_rC), rule_out_S=max(pO, p_rC, min(1.0, 2 * p_rS)))
            lo, hi = interval(adj)
            rows.append(dict(lag=g, spacing=(round(g * step, 3) if step else None), t_min=round(tmin, 2), raw=raw,
                             adj={a: round(v, 4) for a, v in adj.items()}, interval=[lo, hi], conflict=lo > hi))
        res[f'k{k}'] = dict(gap_t=round(gt, 2), p_O=pO, rows=rows)
    res['sec'] = round(time.time() - t0, 1)
    return res

if __name__ == '__main__':
    out = []
    grid30 = 7 + 0.5 * np.arange(30) + 0.25                                     # 30-minute bins over 07:00-22:00 (hours)
    X = np.loadtxt(f'{U}/nhanes/out/curves_30min.csv', delimiter=','); out.append(run('NHANES', X, 'iid', grid30, 'hours'))
    print(out[-1]['name'], out[-1]['sec'], 's', flush=True)
    X = np.loadtxt(f'{U}/cgm/cgm_days_30min.csv', delimiter=','); ids = list(csv.DictReader(open(f'{U}/cgm/cgm_days_ids.csv')))
    pid = [r['pid'] for r in ids]; grp = np.array([r['group'] for r in ids])
    for gname in set(grp): X[grp == gname] -= X[grp == gname].mean(0)            # centre within diabetes type
    groups = {}
    for i, q in enumerate(pid): groups.setdefault(q, []).append(i)
    out.append(run('Glucose', X, 'cluster', 0.5 * np.arange(48) + 0.25, 'hours', groups=groups, o3_full=False)); print(out[-1]['name'], out[-1]['sec'], 's', flush=True)
    X = np.loadtxt(f'{U}/bbk/logret_1980_2004.csv', delimiter=','); out.append(run('Bundesbank', X, 'block', np.arange(1, 11), 'years')); print(out[-1]['name'], out[-1]['sec'], 's', flush=True)
    X = np.loadtxt(f'{U}/fed/fed_diff.csv', delimiter=','); out.append(run('Federal Reserve', X, 'block', np.loadtxt(f'{U}/fed/fed_grid.csv'), 'months'))
    print(out[-1]['name'], out[-1]['sec'], 's', flush=True)
    json.dump(out, open(os.path.join(OUT, 'data_results.json'), 'w'), indent=1)
