# Study 4 on Grace (Texas A&M HPRC)

Same code and results as the generic Slurm route (`README.md`); only the job layout differs. Grace allocates whole 48-core nodes
well, so each job is one node running 48 shards at a time: 12 jobs (`cluster/grace_blocks/block_01.txt` ... `block_12.txt`,
balanced by estimated run time). Everything lives in scratch (home is 10 GB). Login nodes allow at most 8 cores: run only the
setup and the light checks there.

```bash
# on your computer
scp -r fpc-classes/simulations/study4 grace:/scratch/user/$USER/fpc_sim_v3

# on Grace (login node)
cd /scratch/user/$USER/fpc_sim_v3
bash cluster/grace_setup_env.sh                # once, about 2 min: Python 3.11.5 venv with numpy and scipy in scratch
source cluster/grace_env.sh
python check_scenarios.py                      # about 20 s; must say "0 nesting violations"
mkdir -p logs && sbatch cluster/grace_sims.sbatch     # 12 node jobs, about 2 to 3 hours each, about 1,500 SUs

# progress
squeue -u $USER -o '%.12i %.10j %.8T %.10M %R'
grep -h FAILED logs/grace_*.out                # empty if every shard ran
python merge_shards.py --all                   # pooled state at any time; at the end "426 scenarios merged (426 complete of 426)"

# when done
python analyze_v3.py                           # summary_v3.md, summary_v3.csv, tests_v3.csv
tar czf ~/fpc_results_v3.tgz --exclude='*_s[0-9]*.json' results summary_v3.md summary_v3.csv tests_v3.csv truth_table.csv

# on your computer
scp grace:~/fpc_results_v3.tgz ~/Downloads/
```
Resubmitting `sbatch cluster/grace_sims.sbatch` is safe: finished shards exit at once and unfinished ones resume from their
checkpoint. One block only: `sbatch --array=5 cluster/grace_sims.sbatch`. A failed shard is named in `logs/grace_*.out`; its
own log is `logs/<ID>_s<SHARD>.log`. Cancel with `scancel --name=fpc_v3`.
If the queue for whole nodes is long, smaller jobs start sooner: rebuild with `python make_grace_blocks.py 24`, then set
`--array=1-24`, `--cpus-per-task=24` and `--mem=180G` in `cluster/grace_sims.sbatch`.
