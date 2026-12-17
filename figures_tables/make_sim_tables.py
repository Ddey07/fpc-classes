"""make_sim_tables.py -- LaTeX tables of size and power of the supplement (Tables S3, S5 to S9, S11, S12).
Run from figures_tables/. Reads ../simulations/summaries/study1/summary.csv and ../simulations/summaries/study2/analysis_v2.json.
Writes ../output/tables/*.tex"""
import csv, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); SUM = os.path.join(HERE, '..', 'simulations', 'summaries')
OUT = os.path.join(HERE, '..', 'output', 'tables'); os.makedirs(OUT, exist_ok=True)
V1 = list(csv.DictReader(open(os.path.join(SUM, 'study1', 'summary.csv'))))
V2 = json.load(open(os.path.join(SUM, 'study2', 'analysis_v2.json')))['rows']
HRS = {1: '2.2', 2: '4.4', 4: '8.7'}
NAME = {'se': 'Squared exponential', 'matern32': "Mat\\'ern 3/2", 'ou': 'OU', 'ou_nug': 'OU plus nugget', 'greens': "Green's matrix",
        'ar2_0.1': 'AR(2), angle 0.1', 'ar2_0.3': 'AR(2), angle 0.3', 'mcos0.1': "Mat\\'ern plus cosine, 0.1", 'mcos0.2': "Mat\\'ern plus cosine, 0.2",
        'oumix': 'OU mixture', 'setrend': 'SE plus trend', 'tilt': 'Level and tilt', 'wiggle': 'Level, tilt, and wiggle', 'cheb_int': 'Designed, interior',
        'cheb_flat': 'Designed, flat step', 'cheb_dip0.5': 'Designed, dip 0.5', 'cheb_dip2': 'Designed, dip 2', 'periodic': 'Periodic'}
ORDER = list(NAME)
f2 = lambda x: '--' if x is None else f'{x:.2f}'
f3 = lambda x: f'{x:.3f}'
num = lambda s: None if s in ('', 'None') else float(s)

def write(name, txt):
    open(f'{OUT}/{name}.tex', 'w').write(txt); print('wrote', name)

# ------------------------------------------------------------------ size table (main text)
rows = []
def add(test, vals):
    vals = [v for v in vals if v is not None]
    rows.append((test, len(vals), max(vals), float(np.mean(vals))))
res = [r for r in V2 if r['arm'] == 'res']
add('Sign-change, confirmation', [r['S_confirm'] for r in res if not r['S']])
add('Sign-change, rule-out', [r['S_ro_gap'] for r in V2 if r['S']])
for h in (1, 2, 4):
    add(f'Chebyshev, confirmation, {HRS[h]} h', [r[f'conf{h}'] for r in res if f'true{h}' in r and not r[f'true{h}']])
for h in (1, 2, 4):
    add(f'Chebyshev, rule-out, {HRS[h]} h', [r[f'ro_gap{h}'] for r in V2 if r.get(f'clos{h}')])
for k in (2, 3):
    for key, lab in (('full', 'full set'), ('dyadic', 'dyadic subset')):
        add(f'Oscillatory, order {k}, {lab}', [num(x[f'O{k}_{key}']) for x in V1 if x[f'null_O{k}_{"full" if key == "full" else "dyadic"}'] == '1'])
    add(f'Oscillatory, order {k}, combined', [num(x[f'O{k}_either']) for x in V1 if x[f'null_O{k}_full'] == '1' and x[f'null_O{k}_dyadic'] == '1'])
t = ['\\begin{tabular}{lrrr}', '\\toprule', 'Test & Null scenarios & Largest rate & Mean rate \\\\', '\\midrule']
t += [f'{a} & {b} & {f3(c)} & {f3(d)} \\\\' for a, b, c, d in rows]
t += ['\\bottomrule', '\\end{tabular}']
write('tab_size', '\n'.join(t))

# ------------------------------------------------------------------ Chebyshev confirmation: mean power (main) and by design (supplement)
t = ['\\begin{tabular}{llllll}', '\\toprule', '$k$ & Spacing (h) & 12 points & 24 points & 48 points & 96 points \\\\', '\\midrule']
for k in (2, 3):
    for h in (1, 2, 4):
        cells = []
        for p in (12, 24, 48, 96):
            c = []
            for N in (300, 1000, 3000):
                v = [r[f'conf{h}'] for r in res if r['k'] == k and r['p'] == p and r['N'] == N and r.get(f'true{h}')]
                c.append(f'{np.mean(v):.2f}' if v else '--')
            cells.append(' / '.join(c))
        t.append(f'{k} & {HRS[h]} & ' + ' & '.join(cells) + ' \\\\')
    if k == 2: t.append('\\addlinespace')
t += ['\\bottomrule', '\\end{tabular}']
write('tab_cheb_mean', '\n'.join(t))
for k in (2, 3):
    t = ['\\begin{tabular}{llllll}', '\\toprule', 'Design & Spacing (h) & 12 points & 24 points & 48 points & 96 points \\\\', '\\midrule']
    for d in ORDER:
        for h in (1, 2, 4):
            cells, any_ = [], False
            for p in (12, 24, 48, 96):
                c = []
                for N in (300, 1000, 3000):
                    v = [r for r in res if r['design'] == d and r['k'] == k and r['p'] == p and r['N'] == N]
                    if not v or f'true{h}' not in v[0]: c.append('--'); continue
                    x = v[0][f'conf{h}']; any_ = True
                    c.append(f'{x:.2f}' if v[0][f'true{h}'] else f'({x:.2f})')
                cells.append(' / '.join(c))
            if any_: t.append(f'{NAME[d] if h == 1 else ""} & {HRS[h]} & ' + ' & '.join(cells) + ' \\\\')
    t += ['\\bottomrule', '\\end{tabular}']
    write(f'tab_cheb_design_k{k}', '\n'.join(t))

# ------------------------------------------------------------------ oscillation rule-out by design (main: combined test, regular Gaussian)
reg = [x for x in V1 if x['scheme'] == 'regular' and x['dist'] == 'gauss']
def cell(d, p, N, k, key='either'):
    v = [x for x in reg if x['design'] == d and x['p'] == str(p) and x['N'] == str(N)]
    if not v: return None, None
    x = v[0]; val = num(x[f'O{k}_{key}'])
    nul = (x[f'null_O{k}_dyadic'] == '1') if key == 'dyadic' else (x[f'null_O{k}_full'] == '1' and x[f'null_O{k}_dyadic'] == '1')
    return val, nul
for k in (2, 3):
    t = ['\\begin{tabular}{lccccccccccccc}', '\\toprule',
         '& \\multicolumn{4}{c}{12 points} & \\multicolumn{4}{c}{24 points} & \\multicolumn{3}{c}{48 points} & \\multicolumn{2}{c}{96 points} \\\\',
         '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-12}\\cmidrule(lr){13-14}',
         'Design & 100 & 300 & 1000 & 3000 & 100 & 300 & 1000 & 3000 & 300 & 1000 & 3000 & 1000 & 3000 \\\\', '\\midrule']
    for d in ORDER:
        cs = []
        for p, Ns in ((12, (100, 300, 1000, 3000)), (24, (100, 300, 1000, 3000)), (48, (300, 1000, 3000)), (96, (1000, 3000))):
            for N in Ns:
                key = 'either' if not (k == 3 and p == 96) else 'dyadic'
                val, nul = cell(d, p, N, k, key)
                cs.append('' if val is None else (f'({val:.2f})' if nul else f'{val:.2f}'))
        if any(cs): t.append(f'{NAME[d]} & ' + ' & '.join(cs) + ' \\\\')
    t += ['\\bottomrule', '\\end{tabular}']
    write(f'tab_osc_design_k{k}', '\n'.join(t))

# ------------------------------------------------------------------ sign-change confirmation by design (main); rule-out in the supplement
hdr = ['\\toprule', '& & \\multicolumn{2}{c}{12 points} & \\multicolumn{2}{c}{24 points} & \\multicolumn{2}{c}{48 points} & \\multicolumn{2}{c}{96 points} \\\\',
       '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}',
       'Design & $k$ & 1000 & 3000 & 1000 & 3000 & 1000 & 3000 & 1000 & 3000 \\\\', '\\midrule']
for kind, key, inclass in (('confirm', 'S_confirm', True), ('ruleout', 'S_ro_gap', False)):
    t = ['\\begin{tabular}{llcccccccc}'] + hdr
    for d in ORDER:
        for k in (2, 3):
            cells, show = [], False
            for p in (12, 24, 48, 96):
                v = {r['N']: r for r in res if r['design'] == d and r['k'] == k and r['p'] == p}
                for N in (1000, 3000):
                    if N not in v: cells.append('--'); continue
                    x = v[N][key]; alt = (v[N]['S'] == inclass)
                    show |= alt
                    cells.append(f'{x:.2f}' if alt else f'({x:.2f})')
            if kind == 'confirm' or show:
                t.append(f'{NAME[d] if k == 2 or kind == "ruleout" else ""} & {k} & ' + ' & '.join(cells) + ' \\\\')
    t += ['\\bottomrule', '\\end{tabular}']
    write(f'tab_sign_{kind}', '\n'.join(t))

# ------------------------------------------------------------------ supplement: full vs dyadic, observation schemes
t = ['\\begin{tabular}{lrrrrrr}', '\\toprule', 'Order & Alternatives & Full & Dyadic & Combined & Full better by $>0.1$ & Dyadic better by $>0.1$ \\\\', '\\midrule']
for k in (2, 3):
    a = [x for x in V1 if x[f'null_O{k}_full'] == '0' and num(x[f'O{k}_full']) is not None and num(x[f'O{k}_dyadic']) is not None and num(x[f'O{k}_either']) is not None]
    F = np.array([num(x[f'O{k}_full']) for x in a]); Dd = np.array([num(x[f'O{k}_dyadic']) for x in a]); E = np.array([num(x[f'O{k}_either']) for x in a])
    t.append(f'{k} & {len(a)} & {F.mean():.2f} & {Dd.mean():.2f} & {E.mean():.2f} & {int((F - Dd > .1).sum())} & {int((Dd - F > .1).sum())} \\\\')
t += ['\\bottomrule', '\\end{tabular}']
write('tab_osc_fulldyadic', '\n'.join(t))

base = {(x['design'], x['p'], x['N']): x for x in V1 if x['scheme'] == 'regular' and x['dist'] == 'gauss'}
t = ['\\begin{tabular}{lrrrrr}', '\\toprule', 'Scheme & Scenarios & Order 2, full & Order 2, dyadic & Order 3, dyadic & Largest null rate \\\\', '\\midrule']
for sch, lab, dist in (('regular', 'Heavy tails ($t_6$)', 't6'), ('mcar10', '10\\% missing at random', 'gauss'), ('mcar30', '30\\% missing at random', 'gauss'), ('gap', 'Contiguous gaps', 'gauss'), ('unequal', 'Unequal grid', 'gauss')):
    v = [x for x in V1 if x['scheme'] == sch and x['dist'] == dist]
    diffs = {key: [] for key in ('O2_full', 'O2_dyadic', 'O3_dyadic')}
    for x in v:
        b = base.get((x['design'], x['p'], x['N']))
        if b is None or x['null_O2_full'] == '1': continue
        for key in diffs:
            if num(x[key]) is not None and num(b[key]) is not None: diffs[key].append(num(x[key]) - num(b[key]))
    nulls = [num(x[f]) for x in v for f, n in (('O2_full', 'null_O2_full'), ('O2_dyadic', 'null_O2_dyadic'), ('O3_dyadic', 'null_O3_dyadic')) if x[n] == '1' and num(x[f]) is not None]
    dd = [f'{np.mean(diffs[k_]):+.2f}' if diffs[k_] else '--' for k_ in diffs]
    t.append(f'{lab} & {len(v)} & ' + ' & '.join(dd) + f' & {max(nulls):.3f} \\\\')
t += ['\\bottomrule', '\\end{tabular}']
write('tab_osc_schemes', '\n'.join(t))

# ------------------------------------------------------------------ sign-change confirmation and rule-out in one table with two panels (main text)
def body(name):
    L = open(f'{OUT}/{name}.tex').read().split('\n'); i = L.index('\\midrule'); j = L.index('\\bottomrule'); return L[:i], L[i + 1:j]
head, conf = body('tab_sign_confirm'); _, ro = body('tab_sign_ruleout')
t = head + ['\\midrule', '\\multicolumn{10}{l}{\\textit{(a) Confirmation test. Null hypothesis: outside $\\Sk$. Power for designs in $\\Sk$, size in parentheses}} \\\\', '\\addlinespace[2pt]'] + conf + \
    ['\\midrule', '\\multicolumn{10}{l}{\\textit{(b) Rule-out test. Null hypothesis: in $\\Sk$. Power for designs outside $\\Sk$, size in parentheses}} \\\\', '\\addlinespace[2pt]'] + ro + ['\\bottomrule', '\\end{tabular}']
write('tab_sign', '\n'.join(t))
