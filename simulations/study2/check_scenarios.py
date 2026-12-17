"""Build every scenario once (design, Cholesky factor, true classes) and write truth_table.csv. Run before submitting."""
import csv, time, numpy as np, simlib as sl
from scenarios import SCENARIOS
rows = []; cache = {}; t0 = time.time()
for ID, c in SCENARIOS.items():
    key = (c['design'], c['p'], 'unequal' if c['scheme'] == 'unequal' else 'regular')
    if key not in cache:
        S, t, w = sl.make_design(c['design'], c['p'], key[2]); np.linalg.cholesky(S + 1e-9 * np.eye(c['p'])); tr = sl.truth(S, w, sl.Sets(c['p'], full3=c['p'] <= 48))
        cache[key] = dict(design=key[0], p=key[1], grid=key[2], class_k2=tr['k2']['L'], class_k3=tr['k3']['L'], S2=tr['k2']['S'], C2=tr['k2']['C'], O2=tr['k2']['O'], S3=tr['k3']['S'], C3=tr['k3']['C'], O3=tr['k3']['O'],
                          **{f'pop_{k}': (None if v is None else round(v, 4)) for k, v in tr['pop'].items()}, **{f'm_{k}': v for k, v in tr['m'].items()},
                          cheb_min_k2=round(tr['k2']['cheb_min'][-1], 4), cheb_min_k3=round(min(tr['k3']['cheb_min'][1:]), 4), min_eig_corr=f"{tr['min_eig_corr']:.1e}")
rows = list(cache.values()); w_ = csv.DictWriter(open('truth_table.csv', 'w', newline=''), fieldnames=list(rows[0])); w_.writeheader(); w_.writerows(rows)
print(f'{len(SCENARIOS)} scenarios, {len(rows)} distinct (design, p, grid) combinations built in {time.time() - t0:.0f} s -> truth_table.csv')
