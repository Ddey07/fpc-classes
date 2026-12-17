"""Analysis of the confirmatory run v2.   python analyze_v2.py <folder with results/out_*.json> [gap threshold, default 3]
Rates at 0.05. 'raw' = rule-out tests as run; 'gap' = a rule-out rejection counts only if the smallest eigengap t-statistic > threshold."""
import sys, json, glob, os
import numpy as np
from scipy.stats import norm

D = sys.argv[1]; G = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
Z, ZH = norm.ppf(0.95), norm.ppf(0.975); TOL = 1e-8; HS = (1, 2, 4)
rows = []
for f in sorted(glob.glob(os.path.join(D, 'results', 'out_*.json'))):
    st = json.load(open(f)); c, tr, rep = st['cfg'], st['truth'], st['rep']; n = len(rep)
    for k in (2, 3):
        K = f'k{k}'; T = tr[K]; gt = np.array([x[K]['gap_t'] for x in rep]); ok = gt > G
        r = dict(id=st['id'], arm=st['id'].split('-')[0], design=c['design'], p=c['p'], N=c['N'], k=k, n=n, S=T['S'], relgap=min(T['rel_gaps']), gap_med=float(np.median(gt)), withheld=float(np.mean(~ok)))
        Sc = np.array([x[K]['S_confirm'][2] for x in rep]); So = np.array([x[K]['S_rule_out'][2] for x in rep]); Soh = np.array([x[K]['S_rule_out'][1] for x in rep])
        r['S_confirm'] = Sc.mean(); r['S_ro_raw'] = So.mean(); r['S_ro_gap'] = (So & ok).mean()
        for h in HS:
            if f'C_h{h}' not in rep[0][K]: continue
            m = T['cheb_min_h'][str(h)]; r[f'true{h}'] = m > TOL; r[f'clos{h}'] = m >= -TOL
            ct = np.array([x[K][f'C_h{h}'] for x in rep]); cro = np.array([x[K][f'Cro_h{h}'] for x in rep]) <= 0.05
            r[f'conf{h}'] = float(np.mean((ct > Z) & (gt > Z))); r[f'ro_raw{h}'] = cro.mean(); r[f'ro_gap{h}'] = (cro & ok).mean()
            L = 0 if not T['S'] else (2 if m > TOL else 1)
            for rule, g in (('raw', np.ones(n, bool)), ('gap', ok)):
                s0 = ~Sc; s1 = ~((Soh & g) | ((ct > ZH) & (gt > ZH))); s2 = ~(cro & g); S_ = np.vstack([s0, s1, s2]).T
                r[f'cov{h}_{rule}'] = float(S_[:, L].mean()); r[f'size{h}_{rule}'] = float(S_.sum(1).mean()); r[f'exact{h}_{rule}'] = float(np.mean(S_[:, L] & (S_.sum(1) == 1)))
            r[f'L{h}'] = L
        rows.append(r)
se = lambda n: np.sqrt(0.05 * 0.95 / n); out = {}
print(f'{len(rows) // 2} scenarios, gap threshold {G}\n')

# ---------- 1. rule-out tests: level, raw and with the eigengap condition
print('1. Rule-out tests on true nulls (raw -> with eigengap condition): largest rate, cells above 0.05 + 2 se')
lv = {}
for name, null, raw, gap in [('S rule-out', lambda r: r['S'], 'S_ro_raw', 'S_ro_gap')] + [(f'C rule-out h{h}', (lambda h: lambda r: r.get(f'clos{h}', False))(h), f'ro_raw{h}', f'ro_gap{h}') for h in HS]:
    for arm in ('tie', 'res', 'all'):
        nl = [r for r in rows if null(r) and (arm == 'all' or r['arm'] == arm) and raw in r]
        if not nl: continue
        a = [(r['id'], r['k'], round(r[raw], 3)) for r in nl if r[raw] > 0.05 + 2 * se(r['n'])]; b = [(r['id'], r['k'], round(r[gap], 3)) for r in nl if r[gap] > 0.05 + 2 * se(r['n'])]
        lv[f'{name} {arm}'] = dict(n=len(nl), max_raw=round(max(r[raw] for r in nl), 4), max_gap=round(max(r[gap] for r in nl), 4), above_raw=len(a), above_gap=len(b), list_gap=b[:8])
        print(f"  {name:14s} {arm:4s}: {len(nl):3d} cells | max raw {lv[f'{name} {arm}']['max_raw']:.3f} ({len(a)} above) -> gap {lv[f'{name} {arm}']['max_gap']:.3f} ({len(b)} above) {b[:4]}")
out['rule_out_level'] = lv
print('\n  tie arm: Chebyshev rule-out (spacing h = 1) by relative gap and N, k = 2 (raw -> gap; share withheld):')
for d in sorted({r['design'] for r in rows if r['arm'] == 'tie'}, key=lambda s: (s[:5], float(s[6:]))):
    cells = []
    for N in (300, 1000, 3000):
        v = [r for r in rows if r['design'] == d and r['N'] == N and r['k'] == 2]
        cells.append(f"N{N}: {max(x['ro_raw1'] for x in v):.3f}->{max(x['ro_gap1'] for x in v):.3f} ({np.mean([x['withheld'] for x in v]):.2f})")
    print(f"    {d:11s} rel gap {min(r['relgap'] for r in rows if r['design'] == d):.3f}  " + '  '.join(cells))

# ---------- 2. confirm tests: level and power by spacing
print('\n2. Chebyshev confirm by spacing h/11 of the domain')
for h in HS:
    nl = [r for r in rows if r['arm'] == 'res' and f'true{h}' in r and not r[f'true{h}']]
    w = max(nl, key=lambda r: r[f'conf{h}']); print(f"  level, h={h}: {len(nl)} null cells, max {w[f'conf{h}']:.3f} ({w['id']} k={w['k']}), above 0.05 + 2 se: {sum(r[f'conf{h}'] > .05 + 2 * se(r['n']) for r in nl)}")
pw = {}
print('  power (mean over designs with the property at that spacing; number of designs):')
for k in (2, 3):
    for h in HS:
        cells = []
        for p in (12, 24, 48, 96):
            for N in (300, 1000, 3000):
                v = [r[f'conf{h}'] for r in rows if r['arm'] == 'res' and r['k'] == k and r['p'] == p and r['N'] == N and r.get(f'true{h}')]
                if v: pw[f'k{k}_h{h}_p{p}_N{N}'] = (round(float(np.mean(v)), 3), len(v)); cells.append(f'{np.mean(v):.2f}')
                else: cells.append('  - ')
        print(f'    k={k} h={h}:  p12 ' + '/'.join(cells[0:3]) + '   p24 ' + '/'.join(cells[3:6]) + '   p48 ' + '/'.join(cells[6:9]) + '   p96 ' + '/'.join(cells[9:12]) + '   (N = 300/1000/3000)')
out['confirm_power'] = pw
print('\n  by design, N = 1000 and 3000, k = 2 (h = 1 | 2 | 4), p = 12 / 24 / 48 / 96:')
for d in sorted({r['design'] for r in rows if r['arm'] == 'res'}):
    for N in (1000, 3000):
        cells = []
        for p in (12, 24, 48, 96):
            v = [r for r in rows if r['design'] == d and r['p'] == p and r['N'] == N and r['k'] == 2 and r['arm'] == 'res']
            cells.append(' '.join((f"{v[0][f'conf{h}']:.2f}" if v[0].get(f'true{h}') else ' -- ') for h in HS) if v else '')
        print(f'    {d:12s} N={N:5d}  ' + '  |  '.join(cells))

# ---------- 3. class set
print('\n3. 95% class set over {outside S, S minus C(h), C(h)}, with the eigengap condition')
cv = {}
for h in HS:
    for rule in ('raw', 'gap'):
        rr = [r for r in rows if f'cov{h}_{rule}' in r]; bad = [r for r in rr if r[f'cov{h}_{rule}'] < 0.95 - 2 * se(r['n'])]
        cv[f'h{h}_{rule}'] = dict(min=round(min(r[f'cov{h}_{rule}'] for r in rr), 4), below=len(bad), list=[(r['id'], r['k'], round(r[f'cov{h}_{rule}'], 3)) for r in bad][:6])
    print(f"  h={h}: coverage min raw {cv[f'h{h}_raw']['min']:.3f} ({cv[f'h{h}_raw']['below']} below) -> gap {cv[f'h{h}_gap']['min']:.3f} ({cv[f'h{h}_gap']['below']} below) {cv[f'h{h}_gap']['list'][:3]}")
print('  mean set size | share of data sets left with exactly the true class, res arm, N = 1000 / 3000, by true class at that spacing:')
for k in (2, 3):
    for h in HS:
        cells = []
        for L in (0, 1, 2):
            for N in (1000, 3000):
                v = [r for r in rows if r['arm'] == 'res' and r['k'] == k and r['N'] == N and r.get(f'L{h}') == L]
                if v: cells.append(f"class {L} N{N}: {np.mean([x[f'size{h}_gap'] for x in v]):.2f} | {np.mean([x[f'exact{h}_gap'] for x in v]):.2f}")
        print(f'    k={k} h={h}: ' + ';  '.join(cells))
out['coverage'] = cv
json.dump(dict(rows=rows, **out), open(os.path.join(D, 'analysis_v2.json'), 'w'), indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
