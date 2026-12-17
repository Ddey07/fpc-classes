# Study 4 on a Slurm cluster

Uses the environment built for v1 (`~/fpc_env`); nothing to install. Runs in its own folder (`~/fpc_sim_v3`), job name `fpc_v3`.

```bash
# on your computer
scp -r fpc-classes/simulations/study4 <user>@<cluster>:~/fpc_sim_v3

# on the cluster (login node)
cd ~/fpc_sim_v3
module load Python/3.11.5-GCCcore-13.2.0 && source ~/fpc_env/bin/activate
python check_scenarios.py                      # about 20 s; writes truth_table.csv, must report 0 nesting violations
python run.py res-tilt-p12-N1000 5             # optional smoke test, a few seconds; then: rm results/out_res-tilt-p12-N1000.json
mkdir -p logs
sbatch cluster/submit_sims_sharded.sh          # 544 tasks, at most 60 at a time, about 22 hours

# progress, and when done
squeue -u $USER --name=fpc_v3 | head
python merge_shards.py --all                   # should end with "426 scenarios merged (426 complete of 426)"
python analyze_v3.py                           # summary_v3.md, summary_v3.csv, tests_v3.csv
tar czf fpc_results_v3.tgz --exclude='*_s[0-9]*.json' results summary_v3.md summary_v3.csv tests_v3.csv truth_table.csv

# on your computer
scp <user>@<cluster>:~/fpc_sim_v3/fpc_results_v3.tgz ~/Downloads/
```
Resubmitting is safe (finished shards exit at once; unfinished ones resume). Cancel only with `scancel --name=fpc_v3`.
For a quick `srun` test add `--ntasks=1`, otherwise srun starts two copies.
The p = 96 tasks need about 3.7 GB of memory (order-2 oscillation set); 8G per task is set.
