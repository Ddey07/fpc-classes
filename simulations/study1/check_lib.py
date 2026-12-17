"""Checks of simlib against the implementations validated earlier (run from cluster_sim/, needs ../code on the path)."""
import sys, time, numpy as np; sys.path.insert(0, '../code')
import simlib as sl
import cheb_test as ct, class_sim as cs, class_report as cr, curve_test as cv
from pivot_diag import mardia_kappa
rng = np.random.default_rng(0)
# 1. designs and truth against class_sim (p = 12)
D = cs.designs(12); name_map = {'se': 'se', 'matern32': 'matern32', 'ou': 'ou', 'greens': 'greens', 'mcos0.1': 'mcos0.1', 'mcos0.2': 'mcos0.2', 'cheb_int': 'cheb_int', 'cheb_flat': 'cheb_flat',
                                'cheb_dip0.5': 'cheb_dip0.5', 'cheb_dip2': 'cheb_dip2', 'setrend': 'setrend', 'oumix': 'oumix', 'ar2_0.3': 'ar2_0.3', 'periodic': 'periodic'}
bad = 0
for new, old in name_map.items():
    S, t, w = sl.make_design(new, 12); tr = sl.truth(S); dS = np.abs(S - D[old]).max()
    for k in (2, 3):
        o = cs.truth(D[old], k); same = (tr[f'k{k}']['L'] == o['L']) and (np.sign(round(tr[f'k{k}']['chon_min'], 9)) >= 0) == (o['tn_min'] >= -1e-9); bad += (not same) or dS > 1e-12
print('1. designs identical and classes agree with class_sim.truth for k = 2, 3:', 'OK' if bad == 0 else f'{bad} MISMATCHES')
# 2. statistics and two-step decisions against curve_test / class_report (with the kurtosis factor)
p, N, B = 24, 1000, 300; sets = sl.Sets(p); mism = 0; tot = 0
for nm in ('greens', 'mcos0.2', 'setrend', 'oumix', 'ar2_0.3'):
    L = np.linalg.cholesky(sl.make_design(nm, p)[0] + 1e-9 * np.eye(p))
    for rep in range(12):
        X = sl.gen_curves(L, N, 't6' if rep % 3 == 0 else 'gauss', rng); R = sl.cov_stack(X[None])[1][0]; Rb = sl.cov_stack(X[rng.integers(0, N, size=(B, N))])[1]
        th = np.concatenate([sl.pivots12(R, sets), sl.pivots3(R, sets.full3)]); thb = np.concatenate([sl.pivots12(Rb, sets), sl.pivots3(Rb, sets.full3)], 1)
        if rep == 0:
            ref = np.concatenate([cv.pivots_fast(R, cv.index_sets(p)), cv.pivots3_fast(R, cv.index_sets3(p))]); assert np.abs(ref - th).max() < 1e-12
        se = np.sqrt((1 + mardia_kappa(X)) / N); new = sl.two_step(th * np.sqrt(N), ((thb - th) * np.sqrt(N)).astype(np.float32), (0.025, 0.05, 0.10))
        old = [cr.two_step(th / se, ((thb - th) / se).astype(np.float32), a) for a in (0.025, 0.05, 0.10)]; mism += sum(a != b for a, b in zip(new, old)); tot += 3
print(f'2. statistics identical; two-step decisions without the kurtosis factor vs with it: {mism} differences in {tot} decisions')
# 3. eigenvector tests against cheb_test on the same bootstrap draws
mm = 0; tt = 0
for nm in ('cheb_dip0.5', 'cheb_int', 'ou', 'periodic', 'setrend'):
    L = np.linalg.cholesky(sl.make_design(nm, 12)[0] + 1e-9 * np.eye(12)); sets12 = sl.Sets(12)
    for rep in range(6):
        X = sl.gen_curves(L, 1000, 'gauss', rng); seed = 100 + rep; out = sl.analyze(X, 200, np.random.default_rng(seed), sets12)
        idx = np.random.default_rng(seed).integers(0, 1000, size=(200, 1000)); S = np.cov(X.T); Sb = sl.cov_stack(X[idx])[0]; lam, V = sl.eig_desc(S); lamb, Vb = sl.eig_desc(Sb)
        for k in (2, 3):
            Vk = V[:, :k + 1]; Vbk = np.array([ct.align(Vb[b][:, :k + 1], Vk) for b in range(200)]); g = ct.cons_minors(Vk, k); ori = [np.sign(x.sum()) or 1. for x in g]
            b_ = dict(g=np.concatenate([o * x for o, x in zip(ori, g)]), Gb=np.array([np.concatenate([o * x for o, x in zip(ori, ct.cons_minors(Vbk[b], k))]) for b in range(200)]),
                      V=Vk[:, :k], Vb=Vbk[:, :, :k], w=lam[:k + 1], Wb=lamb[:, :k + 1], N=1000)
            r = out[f'k{k}']; chk = [abs(ct.cheb_consistency(b_)['p_minP'] - r['C_rule_out_p']) < 1e-3, abs(ct.cheb_certify(b_)['t_min'] - r['C_t1']) < 2e-3]
            chk += [ct.s_certify(b_, a) == x for a, x in zip(sl.LEVELS, r['S_confirm'])] + [ct.s_reject(b_, a) == x for a, x in zip(sl.LEVELS, r['S_rule_out'])]; mm += sum(not c for c in chk); tt += len(chk)
print(f'3. S_k and C_k tests against cheb_test on the same draws: {mm} differences in {tt} comparisons')
# 4. irregular arms run, and timing
for p, N, sch, o3 in ((24, 1000, 'regular', True), (24, 1000, 'unequal', True), (24, 1000, 'mcar30', True), (24, 1000, 'gap', True), (48, 1000, 'regular', True), (48, 1000, 'gap', False), (96, 1000, 'regular', False)):
    S, t, w = sl.make_design('ou', p, sch if sch == 'unequal' else 'regular'); t0 = time.time(); sets = sl.Sets(p, full3=o3 and p <= 48); ts = time.time() - t0
    L = np.linalg.cholesky(S + 1e-9 * np.eye(p)); X = sl.gen_curves(L, N, 'gauss', rng); M = sl.gen_mask(sch, N, p, rng); t0 = time.time(); out = sl.analyze(X, 500, rng, sets, M=M, w=w, o3_full=o3)
    print(f'4. p={p} N={N} {sch:8s}: {time.time() - t0:6.1f} s per replicate at B=500 (sets {ts:.1f} s once); parts {out["sec"]}; observed share {1.0 if M is None else M.mean():.2f}; O2 {out["O2_full"]} O3d {out["O3_dyadic"]} O3f {out.get("O3_full")} bad {out["bad"]}')
