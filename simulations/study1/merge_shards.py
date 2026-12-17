"""Merge sharded checkpoints and report.
      python merge_shards.py <ID>      merge results/out_<ID>_s*.json (+ any results/out_<ID>.json) -> results/out_<ID>.json, print the report line
      python merge_shards.py --all     every scenario with checkpoints; writes summary.csv and summary.md
Safe on partial shard sets: run it any time for the pooled state so far."""
import sys, os, json, glob, csv
import numpy as np
from scipy.stats import norm
from scenarios import SCENARIOS

def merge(ID):
    base = f'results/out_{ID}.json'; files = sorted(glob.glob(f'results/out_{ID}_s*.json')) + ([base] if os.path.exists(base) else [])
    if not files: return None
    recs, st0, machines = {}, None, []
    for f in files:
        st = json.load(open(f)); st0 = st0 or st; m = st.get('machine')
        if m and m not in machines: machines.append(m)
        for m_ in st.get('machines', []):
            if m_ not in machines: machines.append(m_)
        for r in st['rep']: recs[r['rep_id']] = r
    st = dict(id=ID, cfg=st0['cfg'], levels=st0['levels'], truth=st0['truth'], machines=machines, rep=[recs[k] for k in sorted(recs)])
    json.dump(st, open(base, 'w')); return st

def summarize(st, alpha=0.05):
    """Rejection rates at level alpha, and coverage of the 95% class set."""
    lv = st['levels']; ia, ih = lv.index(alpha), lv.index(alpha / 2); rep = st['rep']; tr = st['truth']; c = st['cfg']; n = len(rep); z, zh = norm.ppf(1 - alpha), norm.ppf(1 - alpha / 2)
    row = dict(id=st['id'], design=c['design'], p=c['p'], N=c['N'], dist=c['dist'], scheme=c['scheme'], reps=n, sec=round(float(np.mean([sum(r['sec']) for r in rep])), 2))
    rate = lambda f: round(float(np.mean([f(r) for r in rep])), 4)
    for o in ('O2_full', 'O2_dyadic', 'O3_full', 'O3_dyadic'):
        if o in rep[0]:
            row[f'pop_{o}'] = round(tr['pop'][o], 4); row[f'null_{o}'] = int(tr['pop'][o] >= -1e-9); row[o] = rate(lambda r: r[o][ia])
    for k in (2, 3):
        if 'O3_full' in rep[0] or k == 2: row[f'O{k}_either'] = rate(lambda r: r[f'O{k}_full'][ih] or r[f'O{k}_dyadic'][ih])
    for k in (2, 3):
        T = tr[f'k{k}']; row[f'class_k{k}'] = T['L']; K = f'k{k}'
        row[f'S{k}_confirm'] = rate(lambda r: r[K]['S_confirm'][ia]); row[f'S{k}_rule_out'] = rate(lambda r: r[K]['S_rule_out'][ia]); row[f'C{k}_rule_out'] = rate(lambda r: r[K]['C_rule_out_p'] <= alpha)
        for lag in (1, 2, 4):
            if f'C_t{lag}' in rep[0][K]: row[f'C{k}_confirm_lag{lag}'] = rate(lambda r: r[K][f'C_t{lag}'] > z and r[K]['gap_t'] > z)
        for o in ([f'O{k}_full'] if f'O{k}_full' in rep[0] else []) + [f'O{k}_dyadic']:
            def standing(r):
                s0 = not r[K]['S_confirm'][ia]; s1 = not (r[K]['S_rule_out'][ih] or (r[K]['C_t1'] > zh and r[K]['gap_t'] > zh)); s2 = r[K]['C_rule_out_p'] > alpha; s3 = not r[o][ia]
                return [s0, s1, s2, s3]
            row[f'cover_k{k}_{o[3:]}'] = rate(lambda r: standing(r)[T['L']]); row[f'setsize_k{k}_{o[3:]}'] = round(float(np.mean([sum(standing(r)) for r in rep])), 2)
    row['undefined_blocks_per_rep'] = round(float(np.mean([r.get('bad', 0) for r in rep])), 2); row['undefined_boot_share_max'] = max(r.get('bad_boot', 0) for r in rep); return row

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
        with open('summary.md', 'w') as f:
            f.write(f'# Simulation summary: {len(rows)} of {len(SCENARIOS)} scenarios have results, {done} complete\n\nRejection rates at 0.05; full table in summary.csv.\n\n')
            cols = ['id', 'reps', 'class_k2', 'class_k3', 'null_O2_full', 'O2_full', 'O2_dyadic', 'O2_either', 'O3_full', 'O3_dyadic', 'C2_rule_out', 'C2_confirm_lag1', 'S2_confirm', 'cover_k2_full', 'cover_k3_dyadic']
            f.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
            for r in rows: f.write('| ' + ' | '.join(str(r.get(k, '')) for k in cols) + ' |\n')
        print(f'{len(rows)} scenarios merged ({done} complete) -> summary.csv, summary.md')
