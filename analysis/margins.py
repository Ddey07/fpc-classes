"""margins.py -- oscillation margin theta_min of common kernels (Supplementary Table S1).

Order-two margin on the full constraint set, two components, a 24 hour domain with 12, 24 and 48 equally spaced points,
and the sample size N = 2.25 / {-log(1 - theta_min^2)} (about 2.25 / theta_min^2 for small margins) that Theorem 1(c)
requires for power 0.8 of any confirmation test at level 0.05.
Usage (from analysis/): python3 margins.py   (seconds)
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'simulations', 'study4'))
import simlib as sl

KERNELS = {
    'OU (Markov)': lambda h, l: np.exp(-h / l),
    'Matern 3/2': lambda h, l: (1 + np.sqrt(3) * h / l) * np.exp(-np.sqrt(3) * h / l),
    'Matern 5/2': lambda h, l: (1 + np.sqrt(5) * h / l + 5 * h ** 2 / (3 * l ** 2)) * np.exp(-np.sqrt(5) * h / l),
    'Squared exponential': lambda h, l: np.exp(-h ** 2 / (2 * l ** 2)),
}

if __name__ == '__main__':
    for name, k in KERNELS.items():
        cells = []
        for length in (3.0, 12.0, 48.0):
            th = []
            for p in (12, 24, 48):
                t = np.linspace(0, 24, p); S = k(np.abs(t[:, None] - t[None, :]), length)
                th.append(float(sl.pivots12(S, sl.Sets(p, full3=False)).min()))
            lo, hi = min(th), max(th)
            if hi <= 0: cells.append('0 (boundary)'); continue
            n = lambda x: 2.25 / -np.log1p(-x ** 2)
            cells.append(f'{lo:.2g} to {hi:.2g} (N ~ {n(hi):.2g} to {n(lo):.2g})')
        print(f'{name:20s} | ' + ' | '.join(cells))
