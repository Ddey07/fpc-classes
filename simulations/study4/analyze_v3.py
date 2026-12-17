"""Report of the v3 run: the nested class report at each resolution, and the size of every test.
      python analyze_v3.py [results folder, default results]     -> summary_v3.csv, tests_v3.csv, summary_v3.md

Ordinal scale at resolution r (r = nat: native grid, C at lag 1; r = h1, h2, h4: spacing h/11 of the domain, S and C both at
that spacing): 0 outside S(r), 1 S(r) minus C(r), 2 C(r) minus O, 3 O. Nesting O in C(r) in S(r) holds in every design
(check_scenarios.py).

Tests, as p-values or rejections (alpha = 0.05 throughout):
  S confirm   S_conf_p (eigengap included)          S rule out  S_ro_p, counted only if t_gap > 3
  C confirm   1 - Phi(min(C_t, t_gap))               C rule out  C_ro, counted only if t_gap > 3
  O rule out  full or dyadic set, each at a/2 (dyadic alone at a when the full set was not run)
Procedures, each giving a contiguous interval [l, u]:
  P1   fixed sequences. l: confirm S (a), then confirm C (a/2). u: rule out O (a), then C (a), then S (a/2).
  P1n  as P1 with a at every step (no split; the joint exit from S minus C is then not controlled in general).
  P2   borrowing. l = 2 if confirm C (a/2), else 1 if confirm S (a/2), else 0. u as P1.
  PCT  class percentages of the 15 Dec deck (Bonferroni over the two tests of each region). Kept regions; reported as their hull.
"""
import sys, os, json, glob, csv
import numpy as np
from scipy.stats import norm

A = 0.05; RES = ('nat', 'h1', 'h2', 'h4'); PROCS = ('P1', 'P1n', 'P2', 'PCT')
folder = sys.argv[1] if len(sys.argv) > 1 else 'results'

def tests(st, k, res):
    """Arrays over replicates: p-values of the four eigenvector tests and a function for the O rule-out at level a."""
    K = f'k{k}'; rep = [r for r in st['rep'] if K in r]; lv = list(st['levels'])
    e = [r[K] for r in rep]; gt = np.array([x['gap_t'] for x in e])
    if res == 'nat': cs, sc, sr, cr = 'C_t1', 'S_conf_p', 'S_ro_p', 'C_ro1'
    else: h = res[1:]; cs, sc, sr, cr = f'C_h{h}', f'S_conf_p_h{h}', f'S_ro_p_h{h}', f'Cro_h{h}'
    if cs not in e[0] or sc not in e[0]: return None
    p_cc = norm.sf(np.minimum(np.array([x[cs] for x in e]), gt)); p_sc = np.array([x[sc] for x in e])
    ok = gt > 3; p_sr = np.where(ok, np.array([x[sr] for x in e]), 1.0); p_cr = np.where(ok, np.array([x[cr] for x in e]), 1.0)
    full, dy = f'O{k}_full', f'O{k}_dyadic'; Of = np.array([r[full] for r in rep]) if full in rep[0] else None; Od = np.array([r[dy] for r in rep])
    def ro_O(a): return (Of[:, lv.index(a / 2)] | Od[:, lv.index(a / 2)]) if Of is not None else Od[:, lv.index(a)]
    return dict(cc=p_cc, sc=p_sc, sr=p_sr, cr=p_cr, ro_O=ro_O, n=len(rep))

def intervals(T, a=A):
    cc, sc, sr, cr, ro = T['cc'], T['sc'], T['sr'], T['cr'], T['ro_O']; out = {}
    up = lambda bS: np.where(ro(a), np.where(cr <= a, np.where(sr <= bS, 0, 1), 2), 3)
    out['P1'] = (np.where(sc <= a, np.where(cc <= a / 2, 2, 1), 0), up(a / 2))
    out['P1n'] = (np.where(sc <= a, np.where(cc <= a, 2, 1), 0), up(a))
    out['P2'] = (np.where(cc <= a / 2, 2, np.where(sc <= a / 2, 1, 0)), up(a / 2))
    keep = np.column_stack([~((sc <= a / 2) | (cc <= a / 2)), ~((sr <= a / 2) | (cc <= a / 2)), ~((cr <= a / 2) | (sr <= a / 2)), ~ro(a)])
    anyk = keep.any(1); lo = np.where(anyk, np.argmax(keep, 1), 0); hi = np.where(anyk, 3 - np.argmax(keep[:, ::-1], 1), -1)
    out['PCT'] = (lo, hi, keep)
    return out

rows, trows = [], []
files = sorted(f for f in glob.glob(os.path.join(folder, 'out_*.json')) if '_s' not in os.path.basename(f).replace('out_', '', 1).split('-')[-1])
for f in files:
    st = json.load(open(f)); c = st['cfg']; ID = st['id']; arm = ID.split('-')[0]
    base = dict(id=ID, arm=arm, design=c['design'], p=c['p'], N=c['N'], dist=c['dist'], scheme=c['scheme'])
    for k in (2, 3):
        Tr = st['truth'][f'k{k}']
        for res in RES:
            T = tests(st, k, res)
            if T is None: continue
            L = Tr['L'] if res == 'nat' else Tr['L_h'].get(res[1:])
            if L is None or L < 0: continue                                       # resolution not available, or a fork (none expected)
            se_n = np.sqrt(A * (1 - A) / T['n'])
            # size of each test against its own null (rejection rates at A, only where the null holds)
            tr = dict(base, k=k, res=res, L=L, n=T['n'])
            tr['S_confirm'] = float(np.mean(T['sc'] <= A)); tr['S_rule_out'] = float(np.mean(T['sr'] <= A)); tr['C_confirm'] = float(np.mean(T['cc'] <= A))
            tr['C_rule_out'] = float(np.mean(T['cr'] <= A)); tr['O_rule_out'] = float(np.mean(T['ro_O'](A)))
            tr['null_S_confirm'] = int(L == 0); tr['null_S_rule_out'] = int(L >= 1); tr['null_C_confirm'] = int(L <= 1); tr['null_C_rule_out'] = int(L >= 2); tr['null_O_rule_out'] = int(L == 3)
            tr['exit_S_minus_C_split'] = float(np.mean((T['cc'] <= A / 2) | (T['sr'] <= A / 2))) if L == 1 else None
            tr['exit_S_minus_C_nosplit'] = float(np.mean((T['cc'] <= A) | (T['sr'] <= A))) if L == 1 else None
            tr['se'] = float(se_n); trows.append(tr)
            for proc, val in intervals(T).items():
                lo, hi = val[0], val[1]; cov = (lo <= L) & (L <= hi); conflict = lo > hi
                r = dict(base, k=k, res=res, L=L, proc=proc, n=T['n'], cover=float(cov.mean()), width=float(np.where(conflict, 0, hi - lo + 1).mean()),
                         exact=float(((lo == L) & (hi == L)).mean()), lower=float(lo.mean()), upper=float(np.where(conflict, lo, hi).mean()),
                         conflict=float(conflict.mean()), P_l_ge1=float((lo >= 1).mean()), P_l_ge2=float((lo >= 2).mean()), P_u_le2=float((hi <= 2).mean()))
                if proc == 'PCT':
                    keep = val[2]; nk = keep.sum(1); r['set_size'] = float(nk.mean()); r['set_cover'] = float(keep[:, L].mean())
                    r['noncontig'] = float((keep.any(1) & (hi - lo + 1 > nk)).mean()); r['empty'] = float((nk == 0).mean())
                rows.append(r)
if not rows: print('no merged results in', folder); sys.exit(1)

def write(name, rr):
    keys = []
    for r in rr:
        for k_ in r:
            if k_ not in keys: keys.append(k_)
    w = csv.DictWriter(open(name, 'w', newline=''), fieldnames=keys); w.writeheader(); w.writerows(rr)
write('summary_v3.csv', rows); write('tests_v3.csv', trows)

# ---------------- markdown report
L_ = []; P = L_.append
P(f'# v3 summary: {len({r["id"] for r in rows})} scenarios\n\nalpha = 0.05. Full tables: summary_v3.csv (intervals), tests_v3.csv (tests). Truth codes: 0 outside S(r), 1 S(r) minus C(r), 2 C(r) minus O, 3 O.\n')
P('## 1. Coverage of the interval (minimum over scenarios; count below 0.95 - 2 se)\n\n| k | resolution | ' + ' | '.join(PROCS) + ' |\n|---|---|' + '---|' * len(PROCS))
for k in (2, 3):
    for res in RES:
        cells = []
        for proc in PROCS:
            x = [r for r in rows if r['k'] == k and r['res'] == res and r['proc'] == proc]
            if not x: cells.append(''); continue
            m = min(x, key=lambda r: r['cover']); nb = sum(r['cover'] < 0.95 - 2 * np.sqrt(0.0475 / r['n']) for r in x)
            cells.append(f'{m["cover"]:.3f} ({nb})')
        P(f'| {k} | {res} | ' + ' | '.join(cells) + ' |')
P('\nScenario with the lowest coverage, per procedure and k (all resolutions):\n')
for k in (2, 3):
    for proc in PROCS:
        x = [r for r in rows if r['k'] == k and r['proc'] == proc]
        if x: m = min(x, key=lambda r: r['cover']); P(f'- k = {k}, {proc}: {m["cover"]:.3f} at {m["id"]}, {m["res"]}, truth {m["L"]}')
P('\n## 2. Informativeness at N = 3000, regular grid (res and tie arms): mean width | share with only the true class | mean lower end\n')
P('| k | resolution | truth | scenarios | ' + ' | '.join(PROCS) + ' |\n|---|---|---|---|' + '---|' * len(PROCS))
for k in (2, 3):
    for res in RES:
        for Lv in range(4):
            cells = []; ns = 0
            for proc in PROCS:
                x = [r for r in rows if r['k'] == k and r['res'] == res and r['proc'] == proc and r['L'] == Lv and r['N'] == 3000 and r['arm'] in ('res', 'tie')]
                ns = len(x)
                cells.append(f'{np.mean([r["width"] for r in x]):.2f} \\| {np.mean([r["exact"] for r in x]):.2f} \\| {np.mean([r["lower"] for r in x]):.2f}' if x else '')
            if ns: P(f'| {k} | {res} | {Lv} | {ns} | ' + ' | '.join(cells) + ' |')
P('\n## 3. Size of each test against its own null (largest rejection rate at 0.05; count above 0.05 + 2 se)\n')
P('| k | resolution | S confirm | S rule out | C confirm | C rule out | O rule out | exit from S minus C, split | no split |\n|---|---|---|---|---|---|---|---|---|')
for k in (2, 3):
    for res in RES:
        x = [t for t in trows if t['k'] == k and t['res'] == res]
        if not x: continue
        cells = []
        for tn in ('S_confirm', 'S_rule_out', 'C_confirm', 'C_rule_out', 'O_rule_out'):
            y = [t for t in x if t[f'null_{tn}']]
            if not y: cells.append('no null'); continue
            m = max(y, key=lambda t: t[tn]); nb = sum(t[tn] > A + 2 * t['se'] for t in y); cells.append(f'{m[tn]:.3f} ({nb})')
        for tn in ('exit_S_minus_C_split', 'exit_S_minus_C_nosplit'):
            y = [t for t in x if t[tn] is not None]; cells.append(f'{max(t[tn] for t in y):.3f} ({sum(t[tn] > A + 2 * t["se"] for t in y)})' if y else 'no null')
        P(f'| {k} | {res} | ' + ' | '.join(cells) + ' |')
P('\nLargest size per test (all resolutions), with the scenario:\n')
for k in (2, 3):
    for tn in ('S_confirm', 'S_rule_out', 'C_confirm', 'C_rule_out', 'O_rule_out'):
        y = [t for t in trows if t['k'] == k and t[f'null_{tn}']]
        if y: m = max(y, key=lambda t: t[tn]); P(f'- k = {k}, {tn}: {m[tn]:.3f} at {m["id"]}, {m["res"]}, truth {m["L"]}')
P('\n## 4. Class percentages: non-contiguous or empty sets (largest share over scenarios)\n')
for k in (2, 3):
    x = [r for r in rows if r['k'] == k and r['proc'] == 'PCT']
    if x: P(f'- k = {k}: non-contiguous {max(r["noncontig"] for r in x):.3f}, empty {max(r["empty"] for r in x):.3f}; P1 conflicts (l > u) {max(r["conflict"] for r in rows if r["k"] == k and r["proc"] == "P1"):.3f}')
P('\n## 5. Observation schemes (obs arm), P1 at each resolution: minimum coverage and mean width\n')
for sch in sorted({(r['dist'], r['scheme']) for r in rows if r['arm'] == 'obs'}):
    x = [r for r in rows if r['arm'] == 'obs' and (r['dist'], r['scheme']) == sch and r['proc'] == 'P1']
    P(f'- {sch[0] if sch[0] != "gauss" else sch[1]}: min coverage {min(r["cover"] for r in x):.3f}, mean width {np.mean([r["width"] for r in x]):.2f}')
open('summary_v3.md', 'w').write('\n'.join(L_) + '\n')
print(f'{len({r["id"] for r in rows})} scenarios -> summary_v3.csv ({len(rows)} rows), tests_v3.csv ({len(trows)} rows), summary_v3.md')
