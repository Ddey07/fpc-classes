"""Split the shard manifest into NB blocks of about equal work for Grace (one 48-core node per block).
Longest-processing-time rule on est_sec; each block file lists its shards longest first.
      python make_grace_blocks.py [NB, default 12]     -> cluster/grace_blocks/block_01.txt ...
Each line: ID R SHARD NSHARD (as in cluster/manifest_shards.txt)."""
import sys, os, heapq
from scenarios import SCENARIOS, est_sec
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 12
lines = [l.split() for l in open('cluster/manifest_shards.txt') if l.strip()]
work = sorted(((est_sec(SCENARIOS[i]) * len(range(int(s), int(r), int(n))), (i, r, s, n)) for i, r, s, n in lines), reverse=True)
heap = [(0.0, b) for b in range(NB)]; blocks = [[] for _ in range(NB)]
for w, ln in work:
    t, b = heapq.heappop(heap); blocks[b].append((w, ln)); heapq.heappush(heap, (t + w, b))
os.makedirs('cluster/grace_blocks', exist_ok=True)
for f in os.listdir('cluster/grace_blocks'): os.remove(os.path.join('cluster/grace_blocks', f))
for b, bl in enumerate(blocks):
    open(f'cluster/grace_blocks/block_{b + 1:02d}.txt', 'w').write('\n'.join(' '.join(ln) for _, ln in bl) + '\n')
tot = [sum(w for w, _ in bl) / 3600 for bl in blocks]; mx = max(w for w, _ in work) / 3600
print(f'{len(lines)} shards in {NB} blocks: {min(tot):.0f} to {max(tot):.0f} core-hours per block (development speed); longest shard {mx:.1f} h')
print(f'set  #SBATCH --array=1-{NB}  in cluster/grace_sims.sbatch')
