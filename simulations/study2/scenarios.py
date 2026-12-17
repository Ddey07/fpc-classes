"""Scenario table for the confirmatory run (v2): eigenvector tests only (sign-change and Chebyshev), regular grid, Gaussian.
ID format:  <arm>-<design>-p<p>-N<N>      e.g.  res-ou-p48-N1000,  tie-tie12_0.05-p24-N3000
Arm 'res': Chebyshev confirmation at a resolution set in units of time (spacing h/11 of the domain, h = 1, 2, 4), all designs.
Arm 'tie': designed Chebyshev eigenvectors with near-tied eigenvalues (lambda_1 = (1+d) lambda_2, or lambda_2 = (1+d) lambda_3),
           to calibrate the eigengap condition for the two rule-out tests.
Fields: design, p, N, dist, scheme, R, B, o3_full, osc (False: the oscillation tests are not run)."""
DESIGNS = ['se', 'matern32', 'ou', 'ou_nug', 'greens', 'ar2_0.1', 'mcos0.1', 'mcos0.2', 'oumix', 'ar2_0.3', 'setrend', 'tilt', 'wiggle',
           'cheb_int', 'cheb_flat', 'cheb_dip0.5', 'cheb_dip2', 'periodic']
TIES = [f'tie12_{d}' for d in (0.02, 0.05, 0.1, 0.2, 0.5)] + [f'tie23_{d}' for d in (0.02, 0.05, 0.1, 0.2, 0.5)]
B = 500
SCENARIOS = {}
def add(arm, design, p, N, R):
    SCENARIOS[f'{arm}-{design}-p{p}-N{N}'] = dict(design=design, p=p, N=N, dist='gauss', scheme='regular', R=R, B=B, o3_full=False, osc=False)
for d in DESIGNS:
    for p in (12, 24, 48, 96):
        for N in (300, 1000, 3000): add('res', d, p, N, 500 if p == 96 else 1000)
for d in TIES:
    for p in (12, 24, 48):
        for N in (300, 1000, 3000): add('tie', d, p, N, 1000)

def est_sec(c):
    """Seconds per replicate on one core of the development machine (B = 500, eigenvector tests only; measured).
    The cluster is about 2.2 times slower."""
    a, b = {12: (0.015, 0.12), 24: (0.05, 0.27), 48: (0.12, 0.86), 96: (0.35, 3.6)}[c['p']]
    return a + b * c['N'] / 1000
