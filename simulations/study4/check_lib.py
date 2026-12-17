"""Checks before release (v3).
1. Native-grid sign-change p-values reproduce the v2 decisions (s_certify, s_reject) at every level, on the same bootstrap draws.
2. Monotonicity of the band tests in the level, on the subgrids (the bisection assumes it).
3. analyze() reproduces the v2 Chebyshev statistics and the v1 oscillation decisions on the same data and seeds.
Usage: python check_lib.py [n_datasets per design, default 12]"""
import sys, numpy as np, simlib as sl
n = int(sys.argv[1]) if len(sys.argv) > 1 else 12; lv = [0.01, 0.0125, 0.025, 0.05, 0.10, 0.2]; bad = 0; tot = 0; mono = 0; mtot = 0
for design, p, N in [('ou', 24, 300), ('tilt', 12, 300), ('cheb_flat', 24, 1000), ('ar2_0.3', 24, 300), ('periodic', 48, 1000), ('cheb_dip2', 24, 3000), ('se', 48, 300)]:
    S, t, w = sl.make_design(design, p); L = np.linalg.cholesky(S + 1e-9 * np.eye(p)); rng = np.random.default_rng(5)
    for r in range(n):
        X = sl.gen_curves(L, N, 'gauss', rng); idx = rng.integers(0, N, (200, N)); Sh, _ = sl.cov_stack(X[None]); Sb, _ = sl.cov_stack(X[idx])
        lam, V = sl.eig_desc(Sh[0]); lamb, Vb = sl.eig_desc(Sb); V = V[:, :4]; Vb = Vb[:, :, :4]; sg = np.sign(np.einsum('bij,ij->bj', Vb, V)); sg[sg == 0] = 1; Vb = Vb * sg[:, None, :]
        for k in (2, 3):
            gap = -np.diff(lam[:k + 1]); gapb = -np.diff(lamb[:, :k + 1], axis=1); gt = float((gap / gapb.std(0, ddof=1)).min())
            pc, pr = sl.s_pvalues(V[:, :k], Vb[:, :, :k], gt, 1)
            for a in lv:
                tot += 2; bad += (sl.s_certify(V[:, :k], Vb[:, :, :k], gt, a) != (pc <= a)) + (sl.s_reject(V[:, :k], Vb[:, :, :k], a) != (pr <= a))
            for h in sl.SPACINGS:
                g = sl.lag_for(p, h)
                if (k - 1) * g >= p - 2 or g == 1: continue
                grid = list(np.linspace(0.002, 0.6, 60)); pc, pr = sl.s_pvalues(V[:, :k], Vb[:, :, :k], gt, g); dc, dr = sl.s_pvalues(V[:, :k], Vb[:, :, :k], gt, g, levels=grid)
                for a, x, y in zip(grid, dc, dr): mtot += 2; mono += (x != (pc <= a + 1e-4)) + (y != (pr <= a + 1e-4))
print(f'1. native sign-change decisions: {bad} differences in {tot} comparisons')
print(f'2. subgrid sign-change tests, decision at a level against p-value <= level: {mono} differences in {mtot}')

# 3. same data and seeds as the saved v2 (eigenvector tests) and v1 (oscillation tests) replicates
import json, os, zlib
def rerun(ID, cfg, reps, osc):
    Sigma, t, w = sl.make_design(cfg['design'], cfg['p'], cfg['scheme']); p = cfg['p']; L = np.linalg.cholesky(Sigma + 1e-9 * np.eye(p))
    sets = sl.Sets(p, full3=cfg['o3_full'] and p <= 48 and osc); out = []
    for r in reps:
        rng = np.random.default_rng([zlib.crc32(ID.encode()), r]); X = sl.gen_curves(L, cfg['N'], cfg['dist'], rng); M = sl.gen_mask(cfg['scheme'], cfg['N'], p, rng)
        out.append(sl.analyze(X, cfg['B'], rng, sets, M=M, w=w, o3_full=cfg['o3_full'], osc=osc))
    return out
V2 = os.environ.get('V2_RESULTS', '../raw/study2/results'); V1 = os.environ.get('V1_RESULTS', '../raw/study1/results')
nd = nt = 0
for ID in ['res-ou-p24-N300', 'res-cheb_flat-p12-N1000']:
    f = f'{V2}/out_{ID}.json'
    if not os.path.exists(f): print('   (v2 file missing:', f, ')'); continue
    st = json.load(open(f)); new = rerun(ID, st['cfg'], [0, 1], False)
    for a, b in zip(st['rep'][:2], new):
        for k in ('k2', 'k3'):
            for key, v in a[k].items():
                if key in ('S_confirm', 'S_rule_out'):
                    pk = 'S_conf_p' if key == 'S_confirm' else 'S_ro_p'
                    for i, lev in enumerate(st['levels']): nt += 1; nd += (v[i] != (b[k][pk] <= lev))
                else: nt += 1; nd += (abs(v - b[k][key]) > 1e-3)
print(f'3a. eigenvector tests against saved v2 replicates: {nd} differences in {nt} values')
nd = nt = 0
import glob
for ID in ['reg-ou-p12-N300-g', 'reg-tilt-p12-N1000-g']:
    fs = glob.glob(f'{V1}/out_{ID}.json')
    if not fs: print('   (v1 file missing for', ID, ')'); continue
    st = json.load(open(fs[0])); new = rerun(ID, st['cfg'], [0, 1], True)
    for a, b in zip(st['rep'][:2], new):
        for o in ('O2_full', 'O2_dyadic', 'O3_dyadic', 'O3_full'):
            if o in a:
                for i, lev in enumerate(st['levels']): nt += 1; nd += (a[o][i] != b[o][list(sl.LEVELS).index(lev)])
print(f'3b. oscillation tests against saved v1 replicates: {nd} differences in {nt} values')
