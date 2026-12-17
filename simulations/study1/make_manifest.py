"""Write cluster/manifest_shards.txt (one line per array task: ID R SHARD NSHARD) and print the size of the job.
      python make_manifest.py [target hours per shard, default 2]"""
import sys, math
from scenarios import SCENARIOS, est_sec
target = float(sys.argv[1]) * 3600 if len(sys.argv) > 1 else 7200.0; lines = []; tot = 0.0
for ID, c in SCENARIOS.items():
    sec = est_sec(c) * c['R']; tot += sec; ns = max(1, math.ceil(sec / target))
    lines += [f'{ID} {c["R"]} {s} {ns}' for s in range(ns)]
open('cluster/manifest_shards.txt', 'w').write('\n'.join(lines) + '\n')
print(f'{len(SCENARIOS)} scenarios, {sum(c["R"] for c in SCENARIOS.values())} replicates, {len(lines)} array tasks, about {tot / 3600:.0f} core-hours (development-machine speed)')
print(f'set  #SBATCH --array=1-{len(lines)}%60  in cluster/submit_sims_sharded.sh')
