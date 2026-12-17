"""Scenario table. Each scenario = one cell (design, grid size p, curves N, distribution, observation scheme).
ID format:  <scheme>-<design>-p<p>-N<N>-<dist>      e.g.  reg-ou-p24-N1000-g
Fields: design, p, N, dist ('gauss' | 't6'), scheme ('regular' | 'unequal' | 'mcar10' | 'mcar30' | 'gap'),
        R (replicates), B (bootstrap resamples), o3_full (also run the order-3 test on the full set)."""
NULL_O = ['se', 'matern32', 'ou', 'ou_nug', 'greens', 'ar2_0.1']                     # oscillatory (or oscillatory + nugget)
ALT = ['mcos0.1', 'mcos0.2', 'oumix', 'ar2_0.3', 'setrend', 'tilt', 'wiggle', 'cheb_int', 'cheb_flat', 'cheb_dip0.5', 'cheb_dip2', 'periodic']
ALL = NULL_O + ALT
SUB = ['greens', 'ou', 'se', 'mcos0.2', 'oumix', 'setrend', 'tilt', 'cheb_dip0.5']     # subset for the side arms
KERN = ['se', 'matern32', 'ou', 'mcos0.2', 'oumix', 'setrend', 'tilt', 'periodic']     # designs defined on any grid
B = 500
SCENARIOS = {}
def add(scheme, design, p, N, dist='gauss', R=1000, o3_full=True):
    tag = {'regular': 'reg', 'unequal': 'uneq'}.get(scheme, scheme)
    SCENARIOS[f"{tag}-{design}-p{p}-N{N}-{'g' if dist == 'gauss' else dist}"] = dict(design=design, p=p, N=N, dist=dist, scheme=scheme, R=R, B=B, o3_full=o3_full)

# A. core: regular grid, Gaussian, both constraint sets, orders 2 and 3
for d in ALL:
    for N in (300, 1000, 3000):
        add('regular', d, 12, N); add('regular', d, 24, N); add('regular', d, 48, N, R=500)
# B. small samples
for d in ALL:
    for p in (12, 24): add('regular', d, p, 100)
# C. fine grid: order 2 on both sets, order 3 on the dyadic set only
for d in ['se', 'matern32', 'ou', 'greens', 'mcos0.2', 'oumix', 'setrend', 'tilt', 'cheb_int', 'cheb_dip0.5']:
    for N in (1000, 3000): add('regular', d, 96, N, R=300, o3_full=False)
# D. heavy tails (elliptical t with 6 degrees of freedom)
for d in SUB:
    for N in (300, 1000, 3000): add('regular', d, 24, N, dist='t6')
# E. unequally spaced grid, quadrature weights in the eigenproblem
for d in KERN:
    for N in (300, 1000, 3000):
        add('unequal', d, 24, N); add('unequal', d, 48, N, R=500, o3_full=False)
# F. missing values: 10% and 30% at random, and contiguous gaps
for d in SUB:
    for N in (300, 1000, 3000):
        for sch in ('mcar10', 'mcar30', 'gap'): add(sch, d, 24, N)
for d in ['greens', 'ou', 'mcos0.2', 'setrend']:
    for N in (1000, 3000):
        for sch in ('mcar30', 'gap'): add(sch, d, 48, N, R=500, o3_full=False)

def est_sec(c):
    """Rough seconds per replicate on one core (measured at B = 500 on the development machine)."""
    p, n = c['p'], c['N'] / 1000; miss = c['scheme'] not in ('regular', 'unequal')
    if p <= 12: return 0.4 + 0.2 * n
    if p <= 24: return 1.5 + 0.6 * n + (0.5 * n if miss else 0)
    if p <= 48: return (36 if c['o3_full'] else 4) + 1.5 * n + (2 * n if miss else 0)
    return 22 + 5 * n
