"""Scenario table for the v3 run: the nested class report (interval on the ordinal scale) at each resolution.
Every test runs on the same data sets: sign-change and Chebyshev (confirm and rule out) on the native grid and at the
spacings h = 1, 2, 4 (h/11 of the domain), and the oscillation rule-out (orders 2 and 3).
ID format:  <arm>-<design>-p<p>-N<N>[-<scheme or dist>]     e.g.  res-ou-p48-N1000,  tie-tie12_0.05-p24-N3000,  obs-ou-p24-N1000-mcar30
Arm 'res': the 18 designs of v1 and v2, regular grid, Gaussian.
Arm 'tie': designed Chebyshev eigenvectors with nearly tied eigenvalues (as in v2).
Arm 'obs': observation schemes on 24 points: t6 curves, 10% and 30% missing at random, contiguous gaps, unequal grid.
Order 3 of the oscillation test on the full constraint set for p <= 24, on the dyadic subset for every p."""
DESIGNS = ['se', 'matern32', 'ou', 'ou_nug', 'greens', 'ar2_0.1', 'mcos0.1', 'mcos0.2', 'oumix', 'ar2_0.3', 'setrend', 'tilt', 'wiggle',
           'cheb_int', 'cheb_flat', 'cheb_dip0.5', 'cheb_dip2', 'periodic']
TIES = [f'tie12_{d}' for d in (0.02, 0.05, 0.1, 0.2, 0.5)] + [f'tie23_{d}' for d in (0.02, 0.05, 0.1, 0.2, 0.5)]
SUB = ['greens', 'ou', 'se', 'mcos0.2', 'oumix', 'setrend', 'tilt', 'cheb_dip0.5']          # v1 side-arm designs
KERN = ['se', 'matern32', 'ou', 'mcos0.2', 'oumix', 'setrend', 'tilt', 'periodic']           # designs defined on any grid (unequal grid)
B = 500
SCENARIOS = {}
def add(arm, design, p, N, R, dist='gauss', scheme='regular'):
    tag = '' if (dist == 'gauss' and scheme == 'regular') else '-' + (dist if dist != 'gauss' else scheme)
    SCENARIOS[f'{arm}-{design}-p{p}-N{N}{tag}'] = dict(design=design, p=p, N=N, dist=dist, scheme=scheme, R=R, B=B, o3_full=p <= 24, osc=True)
for d in DESIGNS:
    for p in (12, 24, 48, 96):
        for N in (300, 1000, 3000): add('res', d, p, N, 500 if p == 96 else 1000)
for d in TIES:
    for p in (12, 24, 48):
        for N in (300, 1000, 3000): add('tie', d, p, N, 1000)
for N in (300, 1000, 3000):
    for d in SUB:
        add('obs', d, 24, N, 1000, dist='t6')
        for sch in ('mcar10', 'mcar30', 'gap'): add('obs', d, 24, N, 1000, scheme=sch)
    for d in KERN: add('obs', d, 24, N, 1000, scheme='unequal')

def est_sec(c):
    """Seconds per replicate on one core of the development machine, B = 500 (v1 timings for the full replicate including
    the oscillation tests, plus about 10% for the sign-change tests at three spacings). The cluster is about 2.2 times slower."""
    p, n = c['p'], c['N'] / 1000; miss = c['scheme'] not in ('regular', 'unequal')
    if p <= 12: s = 0.4 + 0.2 * n
    elif p <= 24: s = 1.5 + 0.6 * n + (0.5 * n if miss else 0)
    elif p <= 48: s = 4 + 1.5 * n
    else: s = 22 + 5 * n
    return 1.1 * s
