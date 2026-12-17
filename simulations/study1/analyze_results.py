"""Analysis of the cluster run.   python analyze_results.py <folder with results/out_*.json>   -> tables.json (+ printed summary)
Rates are rejection rates at 0.05 unless stated. 'either' = full set or dyadic subset, each at 0.025."""
import sys, json, glob, os
import numpy as np
from scipy.stats import norm

D = sys.argv[1] if len(sys.argv) > 1 else 'results_2026-11-19'
LV = [0.01, 0.025, 0.05, 0.10]; IA, IH = 2, 1; Z, ZH = norm.ppf(0.95), norm.ppf(0.975); TOL = 1e-8
OSC = ['O2_full', 'O2_dyadic', 'O3_full', 'O3_dyadic']

def arm(c):
    if c['dist'] != 'gauss': return 'D heavy tails'
    if c['scheme'] == 'unequal': return 'E unequal grid'
    if c['scheme'] != 'regular': return 'F missing values'
    if c['p'] == 96: return 'C p = 96'
    if c['N'] == 100: return 'B N = 100'
    return 'A core'

rows = []
for f in sorted(glob.glob(os.path.join(D, 'results', 'out_*.json'))):
    st = json.load(open(f)); c, tr, rep = st['cfg'], st['truth'], st['rep']; n = len(rep)
    r = dict(id=st['id'], arm=arm(c), design=c['design'], p=c['p'], N=c['N'], dist=c['dist'], scheme=c['scheme'], reps=n,
             sec=float(np.mean([sum(x['sec']) for x in rep])), undefined=float(np.mean([x.get('bad', 0) for x in rep])), undefined_boot=max(x.get('bad_boot', 0) for x in rep))
    for o in OSC:
        if o in rep[0]:
            r[f'null_{o}'] = tr['pop'][o] >= -TOL; r[f'pop_{o}'] = tr['pop'][o]
            r[o] = np.mean([x[o][IA] for x in rep]); r[o + '@0.01'] = np.mean([x[o][0] for x in rep]); r[o + '@0.10'] = np.mean([x[o][3] for x in rep])
    for k in (2, 3):
        f_, d_ = f'O{k}_full', f'O{k}_dyadic'
        if f_ in rep[0]: r[f'O{k}_either'] = np.mean([x[f_][IH] or x[d_][IH] for x in rep]); r[f'null_O{k}_either'] = r[f'null_{f_}']
    for k in (2, 3):
        T = tr[f'k{k}']; K = f'k{k}'; r[f'class{k}'] = T['L']
        r[f'S{k}'] = T['S']; r[f'C{k}'] = T['C']; r[f'Cclos{k}'] = min(T['cheb_min']) >= -TOL
        r[f'S{k}_confirm'] = np.mean([x[K]['S_confirm'][IA] for x in rep]); r[f'S{k}_rule_out'] = np.mean([x[K]['S_rule_out'][IA] for x in rep])
        r[f'C{k}_rule_out'] = np.mean([x[K]['C_rule_out_p'] <= 0.05 for x in rep])
        for g in (1, 2, 4):
            if f'C_t{g}' in rep[0][K] and str(g) in T['cheb_min_lag']:
                r[f'C{k}_confirm_lag{g}'] = np.mean([x[K][f'C_t{g}'] > Z and x[K]['gap_t'] > Z for x in rep])
                r[f'Cpos{k}_lag{g}'] = T['cheb_min_lag'][str(g)] > TOL
        # 95% class set: class j stands unless excluded (as in merge_shards.summarize); truth for the oscillatory column = diagonal-free set
        for o in [f'O{k}_full', f'O{k}_dyadic']:
            if o not in rep[0]: continue
            def standing(x):
                return [not x[K]['S_confirm'][IA], not (x[K]['S_rule_out'][IH] or (x[K]['C_t1'] > ZH and x[K]['gap_t'] > ZH)), x[K]['C_rule_out_p'] > 0.05, not x[o][IA]]
            pf = tr['pop'][f'O{k}_full']; L = 3 if (T['L'] == 2 and pf is not None and pf >= -TOL) else T['L']        # oscillatory up to diagonal error counts as oscillatory
            sts = [standing(x) for x in rep]; r[f'cover{k}_{o[3:]}'] = np.mean([s[L] for s in sts]); r[f'size{k}_{o[3:]}'] = np.mean([sum(s) for s in sts])
            r[f'only_true{k}_{o[3:]}'] = np.mean([s[L] and sum(s) == 1 for s in sts])
    rows.append(r)

def se(r): return np.sqrt(0.05 * 0.95 / r['reps'])
out = {}
print(f'{len(rows)} scenarios, {sum(r["reps"] for r in rows)} replicates\n')

# ---------- 1. level of the oscillation tests
print('1. Oscillation tests, true nulls (population statistic >= 0 on that constraint set)')
lev = {}
for o in OSC + ['O2_either', 'O3_either']:
    nl = [r for r in rows if r.get(f'null_{o}')]
    if not nl: continue
    worst = max(nl, key=lambda r: r[o] - 0.05 - 2 * se(r)); over = [r for r in nl if r[o] > 0.05 + 2 * se(r)]
    lev[o] = dict(n_null=len(nl), max=round(max(r[o] for r in nl), 4), mean=round(float(np.mean([r[o] for r in nl])), 4), n_above_2se=len(over),
                  worst=(worst['id'], round(worst[o], 4)), above=[(r['id'], round(r[o], 4), r['reps']) for r in sorted(over, key=lambda r: -r[o])][:12],
                  max_at_0p01=round(max(r[o + '@0.01'] for r in nl), 4) if o + '@0.01' in nl[0] else None, max_at_0p10=round(max(r[o + '@0.10'] for r in nl), 4) if o + '@0.10' in nl[0] else None)
    print(f"  {o:10s} null scenarios {len(nl):3d} | max {lev[o]['max']:.3f} mean {lev[o]['mean']:.3f} | above 0.05 + 2 se: {len(over)} | at 0.01: max {lev[o]['max_at_0p01']} | at 0.10: max {lev[o]['max_at_0p10']}")
    for a in lev[o]['above']: print('       ', a)
out['level_osc'] = lev
by_arm = {}
for a in sorted({r['arm'] for r in rows}):
    by_arm[a] = {o: (lambda nl: (len(nl), round(max([r[o] for r in nl]), 3)) if nl else None)([r for r in rows if r['arm'] == a and r.get(f'null_{o}')]) for o in OSC + ['O2_either', 'O3_either']}
print('  by arm (null scenarios, max rate):'); [print('   ', a, v) for a, v in by_arm.items()]; out['level_osc_by_arm'] = by_arm

# ---------- 2. level of the eigenvector tests
print('\n2. Eigenvector tests, true nulls')
lev2 = {}
for k in (2, 3):
    tests = {f'S{k}_confirm': lambda r: not r[f'S{k}'], f'S{k}_rule_out': lambda r: r[f'S{k}'], f'C{k}_rule_out': lambda r: r[f'Cclos{k}']}
    for g in (1, 2, 4): tests[f'C{k}_confirm_lag{g}'] = (lambda g: lambda r: (f'Cpos{k}_lag{g}' in r) and not r[f'Cpos{k}_lag{g}'])(g)
    for t, isnull in tests.items():
        nl = [r for r in rows if t in r and isnull(r)]
        if not nl: print(f'  {t:18s} no null scenarios'); continue
        over = [r for r in nl if r[t] > 0.05 + 2 * se(r)]; w = max(nl, key=lambda r: r[t])
        lev2[t] = dict(n_null=len(nl), max=round(w[t], 4), worst=w['id'], n_above_2se=len(over), above=[(r['id'], round(r[t], 4)) for r in sorted(over, key=lambda r: -r[t])][:10])
        print(f"  {t:18s} null scenarios {len(nl):3d} | max {w[t]:.3f} ({w['id']}) | above 0.05 + 2 se: {len(over)}")
        for a in lev2[t]['above'][:6]: print('       ', a)
out['level_eig'] = lev2

# ---------- 3. power, full against dyadic
print('\n3. Oscillation tests, alternatives (population statistic < 0 on the full set)')
pw = {}
for k in (2, 3):
    f_, d_, e_ = f'O{k}_full', f'O{k}_dyadic', f'O{k}_either'
    alt = [r for r in rows if f_ in r and not r[f'null_{f_}']]
    blind = [r for r in alt if r[f'null_{d_}']]
    win_f = [r for r in alt if r[f_] > r[d_] + 0.1]; win_d = [r for r in alt if r[d_] > r[f_] + 0.1]
    pw[k] = dict(n_alt=len(alt), mean_full=round(float(np.mean([r[f_] for r in alt])), 3), mean_dyadic=round(float(np.mean([r[d_] for r in alt])), 3), mean_either=round(float(np.mean([r[e_] for r in alt])), 3),
                 mean_best=round(float(np.mean([max(r[f_], r[d_]) for r in alt])), 3), full_better_by_0p1=len(win_f), dyadic_better_by_0p1=len(win_d),
                 either_vs_best_min=round(float(min(r[e_] - max(r[f_], r[d_]) for r in alt)), 3), either_vs_best_mean=round(float(np.mean([r[e_] - max(r[f_], r[d_]) for r in alt])), 3),
                 dyadic_blind=[r['id'] for r in blind])
    print(f"  order {k}: {len(alt)} alternatives | mean power full {pw[k]['mean_full']}, dyadic {pw[k]['mean_dyadic']}, either {pw[k]['mean_either']}, better of the two {pw[k]['mean_best']}")
    print(f"           full better by > 0.1 in {len(win_f)}, dyadic better by > 0.1 in {len(win_d)}; either minus better-of-two: mean {pw[k]['either_vs_best_mean']}, worst {pw[k]['either_vs_best_min']}")
    print(f"           alternatives invisible to the dyadic set: {len(blind)}", sorted({r['design'] + ' p' + str(r['p']) for r in blind}))
out['power'] = pw
# per design, core arm, N = 1000 and 3000
print('\n  core arm, order 2 / order 3 power (full | dyadic | either) by design and p, N = 3000:')
tab = {}
for r in sorted([r for r in rows if r['arm'] in ('A core', 'C p = 96') and r['N'] == 3000], key=lambda r: (r['design'], r['p'])):
    s2 = f"{r['O2_full']:.2f} | {r['O2_dyadic']:.2f} | {r['O2_either']:.2f}"; s3 = (f"{r['O3_full']:.2f} | " if 'O3_full' in r else '  -  | ') + f"{r['O3_dyadic']:.2f}" + (f" | {r['O3_either']:.2f}" if 'O3_either' in r else '')
    tab[r['id']] = dict(null2=r['null_O2_full'], null3=r['null_O3_dyadic'], o2=s2, o3=s3)
    print(f"    {r['design']:12s} p={r['p']:3d} class {r['class2']}/{r['class3']} {'NULL' if r['null_O2_full'] else '    '}  O2 {s2}   O3 {s3}")
out['power_core_N3000'] = tab

# ---------- 4. class report
print('\n4. 95% class set: coverage (truth in set) and mean size (1 to 4 classes)')
cov = {}
for k in (2, 3):
    for s in ('full', 'dyadic'):
        key = f'cover{k}_{s}'; rr = [r for r in rows if key in r]
        bad = [r for r in rr if r[key] < 0.95 - 2 * np.sqrt(.05 * .95 / r['reps'])]
        cov[key] = dict(n=len(rr), min=round(min(r[key] for r in rr), 4), worst=min(rr, key=lambda r: r[key])['id'], n_below=len(bad), below=[(r['id'], round(r[key], 3)) for r in sorted(bad, key=lambda r: r[key])][:10],
                        mean_size=round(float(np.mean([r[f'size{k}_{s}'] for r in rr])), 2), share_exact=round(float(np.mean([r[f'only_true{k}_{s}'] for r in rr])), 3))
        print(f"  k={k} {s:6s}: min coverage {cov[key]['min']:.3f} ({cov[key]['worst']}), below 0.95 - 2 se: {len(bad)} | mean set size {cov[key]['mean_size']} | share of data sets with exactly the true class {cov[key]['share_exact']}")
        for b in cov[key]['below'][:5]: print('       ', b)
for k in (2, 3):
    print(f'  k={k}, full set, N = 3000, core arm: mean set size by true class:', {L: round(float(np.mean([r[f'size{k}_full'] for r in rows if r['arm'] == 'A core' and r['N'] == 3000 and r[f'class{k}'] == L and f'size{k}_full' in r])), 2) for L in range(4) if any(r[f'class{k}'] == L and r['arm'] == 'A core' for r in rows)})
out['coverage'] = cov

# ---------- 5. observation schemes against the regular grid
print('\n5. Missing values and heavy tails against the matching regular, Gaussian scenario (power: rate minus regular rate)')
idx = {(r['design'], r['p'], r['N'], r['dist'], r['scheme']): r for r in rows}; obs = {}
for sch in ('mcar10', 'mcar30', 'gap', 't6'):
    pairs = [(r, idx.get((r['design'], r['p'], r['N'], 'gauss', 'regular'))) for r in rows if (r['scheme'] == sch if sch != 't6' else r['dist'] == 't6')]
    pairs = [(a, b) for a, b in pairs if b is not None]; d = {}
    for t in ['O2_full', 'O2_dyadic', 'O3_dyadic', 'S2_confirm', 'C2_rule_out', 'C2_confirm_lag4']:
        alt = [(a, b) for a, b in pairs if t in a and t in b and not (a.get(f'null_{t}', False) if t.startswith('O') else False)]
        if alt: d[t] = round(float(np.mean([a[t] - b[t] for a, b in alt])), 3)
    d['undefined_blocks_per_rep_max'] = round(max(a['undefined'] for a, b in pairs), 2); d['undefined_boot_share_max'] = max(a['undefined_boot'] for a, b in pairs); d['n_pairs'] = len(pairs)
    obs[sch] = d; print(f'  {sch:7s}', d)
out['observation'] = obs
print('\n  unequal grid (E), oscillation tests and eigenvector tests by design (N = 3000):')
for r in sorted([r for r in rows if r['arm'] == 'E unequal grid' and r['N'] == 3000], key=lambda r: (r['p'], r['design'])):
    print(f"    {r['design']:9s} p={r['p']} class {r['class2']}/{r['class3']} null {int(r['null_O2_full'])} | O2 full {r['O2_full']:.2f} dy {r['O2_dyadic']:.2f} | S2 conf {r['S2_confirm']:.2f} | C2 out {r['C2_rule_out']:.2f} conf lag1/2/4 {r.get('C2_confirm_lag1', 0):.2f}/{r.get('C2_confirm_lag2', 0):.2f}/{r.get('C2_confirm_lag4', 0):.2f}")

# ---------- 6. time
print('\n6. Seconds per replicate on the cluster (B = 500), median by p:')
tm = {}
for p in (12, 24, 48, 96):
    for o3 in (True, False):
        v = [r['sec'] for r in rows if r['p'] == p and ('O3_full' in r) == o3 and r['scheme'] == 'regular']
        if v: tm[f'p{p}_{"o3full" if o3 else "dyadic_only"}'] = round(float(np.median(v)), 1)
print('  ', tm); out['seconds'] = tm
json.dump(dict(rows=rows, **out), open(os.path.join(os.path.dirname(D.rstrip('/')) or '.', 'analysis_tables.json'), 'w'), indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
