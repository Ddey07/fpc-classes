# Running the class-test simulation study on the SLURM cluster (Slurm)

Everything here is plain Python with numpy and scipy. Statistical results do not depend on the node; each
checkpoint stores a `machine` record. Per-replicate times are recorded (`sec`) for scheduling only.

## Workflow

```bash
# 0) copy simulations/study1 to cluster scratch, then, on a login node:
cd study1                               # the copied folder
bash cluster/setup_env.sh              # one-time venv (~/fpc_env): numpy, scipy
module load Python/3.11.5-GCCcore-13.2.0 && source ~/fpc_env/bin/activate   # every new shell
python check_scenarios.py              # builds all 378 scenarios once, writes truth_table.csv (about 15 s)

# 1) sanity gate: one small scenario, 20 replicates, a few minutes on one core
srun --partition=medium --cpus-per-task=1 --mem=8G --time=00:20:00 bash -c \
  'module load Python/3.11.5-GCCcore-13.2.0 && source ~/fpc_env/bin/activate && python run.py reg-greens-p24-N1000-g 20 && python merge_shards.py reg-greens-p24-N1000-g'
#    expect: O2_full, O2_dyadic, O3_full, O3_dyadic all near 0 (a true null), class_k2 = class_k3 = 3

# 2) the whole study: 514 single-core array tasks, at most 60 at a time
mkdir -p logs
sbatch cluster/submit_sims_sharded.sh

# 3) pooled state at any time (works on partial results):
python merge_shards.py --all           # -> results/out_<ID>.json, summary.csv, summary.md

# 4) resubmit until done -- everything is checkpointed every two minutes:
sbatch cluster/submit_sims_sharded.sh  # finished shards exit in seconds; unfinished ones resume

# 5) pull results back (a few MB in total):
rsync -av 'cluster:.../cluster_sim/results/out_*-g.json' 'cluster:.../cluster_sim/results/out_*-t6.json' results/
rsync -av 'cluster:.../cluster_sim/summary.*' .
```

## Size of the job

378 scenarios, 317,000 replicates, 514 array tasks, about 530 core-hours at the speed of the development
machine. The manifest splits each scenario into shards of about two hours. The slowest tasks are the
48-point scenarios with the order-3 test on the full set (about 36 s per replicate) and the 96-point
scenarios (about 25 s per replicate). Memory: under 4 GB everywhere; 8 GB is requested.

## Staying inside the cluster-usage policy

The submit script is throttled (`%60` after the array range caps concurrent tasks; queued tasks cost
nothing) and self-queueing (`--dependency=singleton`: a resubmission with the same job name waits until the
previous submission drains). One core per task; OMP/MKL/OpenBLAS are pinned to one thread.

## Changing the study

Edit `scenarios.py`, then `python make_manifest.py` (rewrites `cluster/manifest_shards.txt` and prints the
`--array` range to put in the submit script), then `python check_scenarios.py`.

## Files

| File | Purpose |
|---|---|
| `simlib.py` | designs, true classes, observation schemes, all tests (self-contained) |
| `scenarios.py` | the scenario table and the per-replicate time model |
| `run.py` | runs one scenario or one shard, checkpointed |
| `merge_shards.py` | pools shards, writes `summary.csv` / `summary.md` |
| `make_manifest.py` | writes `cluster/manifest_shards.txt` |
| `check_scenarios.py` | builds every scenario once, writes `truth_table.csv` |
| `check_lib.py` | checks `simlib.py` against the earlier validated code in `../code` (local use only) |
| `DESIGN.md` | the study design |

## Monitoring (read-only) and cancelling

```bash
squeue -u $USER --name=fpc_shards                      # running and pending tasks
ls results/out_*_s*.json | wc -l                       # shard checkpoints written so far
sacct -u $USER --name=fpc_shards -S today -X -o JobID%18,State,Elapsed | grep -v -E "COMPLETED|RUNNING|PENDING|JobID|---"   # failures only
```
Cancel only by job name, after checking: `scontrol show job <id>`, then `scancel --name=fpc_shards`.
