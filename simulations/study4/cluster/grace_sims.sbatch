#!/bin/bash
# =============================================================================
# grace_sims.sbatch -- v3 run on Grace (TAMU HPRC). One array task = one 48-core node = one block of shards
# (cluster/grace_blocks/block_XX.txt, built by make_grace_blocks.py), run 48 at a time, longest first.
# Submit FROM /scratch/user/$USER/fpc_sim_v3:   mkdir -p logs && sbatch cluster/grace_sims.sbatch
# 12 blocks of about 48 core-hours each: about 2 to 3 hours of wall time per node, about 1,500 SUs in total.
# Every shard checkpoints to results/out_<ID>_s<SHARD>.json every two minutes; resubmitting resumes
# (finished shards exit at once). To rerun one block: sbatch --array=5 cluster/grace_sims.sbatch
# Memory: the p = 96 shards need about 3.7 GB each; 48 at once fit in 360G.
# =============================================================================
#SBATCH --job-name=fpc_v3
#SBATCH --partition=medium
#SBATCH --array=1-12
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=360G
#SBATCH --time=12:00:00
#SBATCH --output=logs/grace_%A_%a.out
#SBATCH --error=logs/grace_%A_%a.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"; mkdir -p logs results
source cluster/grace_env.sh
B=$(printf "cluster/grace_blocks/block_%02d.txt" "$SLURM_ARRAY_TASK_ID")
echo "block $B: $(wc -l < "$B") shards on $(hostname), $SLURM_CPUS_PER_TASK cores, $(date)"
# one python process per shard; its log goes to logs/<ID>_s<SHARD>.log
awk '{print $1, $2, $3, $4}' "$B" | xargs -P "$SLURM_CPUS_PER_TASK" -L 1 sh -c 'python run.py "$0" "$1" "$2" "$3" > "logs/${0}_s${2}.log" 2>&1 || echo "FAILED $0 shard $2"'
echo "block $B done $(date)"
