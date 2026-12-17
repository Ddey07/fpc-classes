"""Merge sharded checkpoints.
      python merge_shards.py <ID>      results/out_<ID>_s*.json (+ results/out_<ID>.json) -> results/out_<ID>.json
      python merge_shards.py --all     every scenario with checkpoints, then prints how many are complete
Safe on partial shard sets. The report itself is written by analyze_v3.py."""
import sys, os, json, glob
from scenarios import SCENARIOS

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
    tmp = base + '.tmp'; json.dump(st, open(tmp, 'w')); os.replace(tmp, base); return st

if __name__ == '__main__':
    if len(sys.argv) < 2: print(__doc__); sys.exit(1)
    ids = list(SCENARIOS) if sys.argv[1] == '--all' else [sys.argv[1]]; n = done = 0
    for ID in ids:
        st = merge(ID)
        if st is None: continue
        n += 1; done += len(st['rep']) >= SCENARIOS[ID]['R']
        if len(ids) == 1: print(f'{ID}: {len(st["rep"])} of {SCENARIOS[ID]["R"]} replicates merged')
    if len(ids) > 1: print(f'{n} scenarios merged ({done} complete of {len(SCENARIOS)})')
