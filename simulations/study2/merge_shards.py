"""Merge sharded checkpoints and report (v2: eigenvector tests only).
      python merge_shards.py <ID>      merge results/out_<ID>_s*.json (+ results/out_<ID>.json) -> results/out_<ID>.json, print the report
      python merge_shards.py --all     every scenario with checkpoints; writes summary.csv and summary.md
Rates at level 0.05. Rule-out tests are reported as run ('raw') and with the eigengap condition ('gap'): a rule-out
rejection counts only if the smallest eigengap t-statistic of the first k+1 eigenvalues exceeds GAP_T."""
import sys, os, json, glob, csv
import numpy as np
from scipy.stats import norm
from scenarios import SCENARIOS
GAP_T = 3.0; TOL = 1e-8

def merge(ID):
    base = f'results/out_{ID}.json'; files = sorted(glob.glob(f'results/out_{ID}_s*.json')) + ([base] if os.path.exists(base) else [])
    if not files: return None
    recs, st0, machines = {}, None, []
    for f in files:
        st = json.load(open(f)); st0 = st0 or st
        for m in [st.get('machine')] + st.get('machines', []):
            if m and m not in machines: machines.append(m)
        for r in st['rep']: recs[r['rep_id']] = r
    st = dict(id=ID, cfg=st0['cfg'], levels=st0['levels'], truth=st0['truth'], machines=machines, rep=[recs[k] for k in sorted(recs)])
    json.dump(st, open(base, 'w')); return st

def summarize(st, alpha=0.05):
    lv = st['levels']; ia, ih = lv.index(alpha), lv.index(alpha / 2); rep = st['rep']; tr = st['truth']; c = st['cfg']; z, zh = norm.ppf(1 - alpha), norm.ppf(1 - alpha / 2)
    row = dict(id=st['id'], design=c['design'], p=c['p'], N=c['N'], reps=len(rep), sec=round(float(np.mean([sum(r['sec']) for r in rep])), 2))
    rate = lambda f: round(float(np.mean([bool(f(r)) for r in rep])), 4)
    for k in (2, 3):
        K = f'k{k}'; T = tr[K]; ok = lambda r: r[K]['gap_t'] > GAP_T
        row[f'class{k}'] = T['L']; row[f'S{k}'] = int(T['S']); row[f'relgap_min{k}'] = round(min(T['rel_gaps']), 4); row[f'gap_t_median{k}'] = round(float(np.median([r[K]['gap_t'] for r in rep])), 2)
        row[f'S{k}_confirm'] = rate(lambda r: r[K]['S_confirm'][ia])
        row[f'S{k}_rule_out_raw'] = rate(lambda r: r[K]['S_rule_out'][ia]); row[f'S{k}_rule_out_gap'] = rate(lambda r: r[K]['S_rule_out'][ia] and ok(r))
        for h in (1, 2, 4):
            if f'C_h{h}' not in rep[0][K]: continue
            row[f'C{k}_h{h}_true'] = int(T['cheb_min_h'][str(h)] > TOL); row[f'C{k}_h{h}_closure'] = int(T['cheb_min_h'][str(h)] >= -TOL)
            row[f'C{k}_h{h}_confirm'] = rate(lambda r: r[K][f'C_h{h}'] > z and r[K]['gap_t'] > z)
            row[f'C{k}_h{h}_rule_out_raw'] = rate(lambda r: r[K][f'Cro_h{h}'] <= alpha); row[f'C{k}_h{h}_rule_out_gap'] = rate(lambda r: r[K][f'Cro_h{h}'] <= alpha and ok(r))
            # 95% class set over {outside S_k, S_k minus C_k(h), C_k(h)} (oscillation not tested in this run)
            L = 0 if not T['S'] else (2 if T['cheb_min_h'][str(h)] > TOL else 1)
            for rule in ('raw', 'gap'):
                g = (lambda r: True) if rule == 'raw' else ok
                def stand(r):
                    return [not r[K]['S_confirm'][ia], not ((r[K]['S_rule_out'][ih] and g(r)) or (r[K][f'C_h{h}'] > zh and r[K]['gap_t'] > zh)), not (r[K][f'Cro_h{h}'] <= alpha and g(r))]
                sts = [stand(r) for r in rep]
                row[f'cover{k}_h{h}_{rule}'] = round(float(np.mean([s[L] for s in sts])), 4); row[f'size{k}_h{h}_{rule}'] = round(float(np.mean([sum(s) for s in sts])), 3)
    return row

if __name__ == '__main__':
    if len(sys.argv) < 2: print(__doc__); sys.exit(1)
    ids = list(SCENARIOS) if sys.argv[1] == '--all' else [sys.argv[1]]; rows = []
    for ID in ids:
        st = merge(ID)
        if st is None or not st['rep']: continue
        rows.append(summarize(st))
        if len(ids) == 1: print(json.dumps(rows[-1], indent=1))
    if not rows: print('no checkpoints found'); sys.exit(1)
    if len(ids) > 1:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys: keys.append(k)
        wri = csv.DictWriter(open('summary.csv', 'w', newline=''), fieldnames=keys); wri.writeheader(); wri.writerows(rows)
        done = sum(r['reps'] >= SCENARIOS[r['id']]['R'] for r in rows)
        cols = ['id', 'reps', 'class2', 'class3', 'C2_h1_confirm', 'C2_h2_confirm', 'C2_h4_confirm', 'C3_h4_confirm', 'C2_h1_rule_out_raw', 'C2_h1_rule_out_gap', 'S2_rule_out_raw', 'S2_rule_out_gap', 'cover2_h1_gap', 'cover3_h1_gap']
        with open('summary.md', 'w') as f:
            f.write(f'# v2 summary: {len(rows)} of {len(SCENARIOS)} scenarios have results, {done} complete\n\nRates at 0.05; full table in summary.csv.\n\n| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
            for r in rows: f.write('| ' + ' | '.join(str(r.get(k, '')) for k in cols) + ' |\n')
        print(f'{len(rows)} scenarios merged ({done} complete) -> summary.csv, summary.md')
