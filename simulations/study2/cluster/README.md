# Study 2 on a Slurm cluster

Uses the environment built for v1 (`~/fpc_env`); nothing to install. Runs in its own folder (`~/fpc_sim_v2`), job name `fpc_v2`.

```bash
# on your computer
scp -r fpc-classes/simulations/study2 <user>@<cluster>:~/fpc_sim_v2

# on the cluster (login node)
cd ~/fpc_sim_v2
module load Python/3.11.5-GCCcore-13.2.0 && source ~/fpc_env/bin/activate
python check_scenarios.py                      # about 20 s; writes truth_table.csv
mkdir -p logs
sbatch cluster/submit_sims_sharded.sh          # 306 tasks, at most 60 at a time, about 4 hours

# progress, and when done
squeue -u $USER --name=fpc_v2 | head
python merge_shards.py --all                   # should end with "306 scenarios merged (306 complete)"
tar czf fpc_results_v2.tgz --exclude='*_s[0-9]*.json' results summary.csv summary.md truth_table.csv    # merged files only

# on your computer
scp <user>@<cluster>:~/fpc_sim_v2/fpc_results_v2.tgz ~/Downloads/
```
Resubmitting is safe (finished shards exit at once; unfinished ones resume). Cancel only with `scancel --name=fpc_v2`.
For a quick `srun` test add `--ntasks=1`, otherwise srun starts two copies.
