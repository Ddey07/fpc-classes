"""Build every scenario once (design, Cholesky factor, true classes at each resolution) and write truth_table.csv.
Also lists every nesting violation (C(h) without S(h), O without C(h)): those (design, p, k, h) cells are forks and are
reported separately by analyze_v3.py. Run before submitting."""
import csv, time, numpy as np, simlib as sl
from scenarios import SCENARIOS
rows = []; cache = {}; t0 = time.time(); viol = []
for ID, c in SCENARIOS.items():
    key = (c['design'], c['p'], 'unequal' if c['scheme'] == 'unequal' else 'regular')
    if key in cache: continue
    S, t, w = sl.make_design(c['design'], c['p'], key[2]); np.linalg.cholesky(S + 1e-9 * np.eye(c['p'])); tr = sl.truth(S, w, sl.Sets(c['p'], full3=c['p'] <= 24))
    row = dict(design=key[0], p=key[1], grid=key[2])
    for k in (2, 3):
        T = tr[f'k{k}']; row[f'L_k{k}'] = T['L']
        for h in sorted(T['L_h']): row[f'L_k{k}_h{h}'] = T['L_h'][h]
        row[f'nest_k{k}'] = '; '.join(T['nest_violations'])
        viol += [(key, k, v) for v in T['nest_violations']]
    row.update({f'pop_{o}': (None if v is None else round(v, 4)) for o, v in tr['pop'].items()}); cache[key] = row
rows = list(cache.values()); keys = []
for r in rows:
    for k in r:
        if k not in keys: keys.append(k)
w_ = csv.DictWriter(open('truth_table.csv', 'w', newline=''), fieldnames=keys); w_.writeheader(); w_.writerows(rows)
print(f'{len(SCENARIOS)} scenarios, {len(rows)} distinct (design, p, grid) combinations built in {time.time() - t0:.0f} s -> truth_table.csv')
print(f'{len(viol)} nesting violations (class codes: 0 outside S(h), 1 S(h) minus C(h), 2 C(h) minus O, 3 O, -1 C(h) without S(h)):')
for v in viol: print('  ', v)
