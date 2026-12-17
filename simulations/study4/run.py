"""Run one scenario of the v3 study (checkpointed).   Usage:
      python run.py <ID>                      all replicates of the scenario
      python run.py <ID> <R>                  the first R replicates
      python run.py <ID> <R> <SHARD> <NSHARD> only replicate indices r == SHARD (mod NSHARD)
Rerunning the same command resumes from the checkpoint (out_<ID>.json or out_<ID>_s<SHARD>.json).
Seeds derive from the scenario ID and the REPLICATE INDEX, so sharded results are identical to a sequential run.
Combine shards with `python merge_shards.py <ID>` (works on partial shards)."""
import sys, os, json, time, zlib
import numpy as np
import simlib as sl
from scenarios import SCENARIOS

if len(sys.argv) < 2 or sys.argv[1] not in SCENARIOS:
    print(__doc__); print(f'{len(SCENARIOS)} scenarios, e.g.', list(SCENARIOS)[:3]); sys.exit(1)
ID = sys.argv[1]; cfg = SCENARIOS[ID]; R = int(sys.argv[2]) if len(sys.argv) > 2 else cfg['R']
if len(sys.argv) > 4: shard, nshard = int(sys.argv[3]), int(sys.argv[4]); rep_ids = [r for r in range(R) if r % nshard == shard]; out = f'out_{ID}_s{shard}.json'
else: rep_ids = list(range(R)); out = f'out_{ID}.json'
os.makedirs('results', exist_ok=True); out = os.path.join('results', out)

Sigma, t, w = sl.make_design(cfg['design'], cfg['p'], cfg['scheme']); p = cfg['p']
sets = sl.Sets(p, full3=cfg['o3_full'] and p <= 48 and cfg.get('osc', True)); L = np.linalg.cholesky(Sigma + 1e-9 * np.eye(p))
st = json.load(open(out)) if os.path.exists(out) else dict(id=ID, cfg=cfg, levels=list(sl.LEVELS), truth=sl.truth(Sigma, w, sets), machine=sl.machine(), rep=[])
done = {r['rep_id'] for r in st['rep']}; todo = [r for r in rep_ids if r not in done]
print(f'{ID}: {len(done)} replicates in checkpoint, {len(todo)} to run -> {out}', flush=True)
def save():
    tmp = out + '.tmp'; json.dump(st, open(tmp, 'w')); os.replace(tmp, out)
last = time.time(); base = zlib.crc32(ID.encode())
for n_, r in enumerate(todo):
    rng = np.random.default_rng([base, r]); X = sl.gen_curves(L, cfg['N'], cfg['dist'], rng); M = sl.gen_mask(cfg['scheme'], cfg['N'], p, rng)
    rec = sl.analyze(X, cfg['B'], rng, sets, M=M, w=w, o3_full=cfg['o3_full'], osc=cfg.get('osc', True)); rec['rep_id'] = r; st['rep'].append(rec)
    if time.time() - last > 120: save(); last = time.time(); print(f'  {n_ + 1}/{len(todo)} done, {sum(rec["sec"]):.1f} s for the last replicate', flush=True)
save(); print(f'{ID}: finished, {len(st["rep"])} replicates in {out}', flush=True)
