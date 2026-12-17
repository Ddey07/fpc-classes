#!/bin/bash
# =============================================================================
# submit_sims_sharded.sh -- v3 run (nested class report: all tests on the same data, sign-change and Chebyshev at each spacing, oscillation rule-out), replicate-level parallelism.
# One array task = one shard of one scenario (one line of cluster/manifest_shards.txt:
#   ID  R  SHARD  NSHARD).   426 scenarios -> 544 tasks, about 1,300 core-hours on arseven.
# Submit FROM the fpc_sim_v3 directory:   mkdir -p logs && sbatch cluster/submit_sims_sharded.sh
#
# Shard seeds derive from the scenario ID and the REPLICATE INDEX, so results are identical
# to a sequential run. Each shard checkpoints to results/out_<ID>_s<SHARD>.json every two
# minutes; a task killed at the time limit loses at most two minutes -- resubmit to resume
# (finished shards exit in seconds; singleton dependency queues the resubmission behind the
# current one). Pooled state at any time:
#   python merge_shards.py --all      # writes results/out_<ID>.json, summary.csv, summary.md
#
# %CONCURRENCY: 544 single-core tasks at %60 = at most 60 cores in flight (about 22 hours of wall
# time at %60; the longest task is about 4.5 hours).
# If the manifest is regenerated (python make_manifest.py), update --array to its line count.
# =============================================================================
#SBATCH --job-name=fpc_v3
#SBATCH --partition=medium
#SBATCH --array=1-544%60
#SBATCH --dependency=singleton
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
## NOTE: logs/ MUST exist before submission (slurmd opens the output file before the
## script body runs; a missing dir = instant JobLaunchFailure for every task).
## Run once from the submit dir:  mkdir -p logs
#SBATCH --output=logs/v3_%A_%a.out
#SBATCH --error=logs/v3_%A_%a.err

set -euo pipefail
mkdir -p logs results
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

module load Python/3.11.5-GCCcore-13.2.0     # required before the venv on arseven
source "$HOME/fpc_env/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" cluster/manifest_shards.txt)
ID=$(echo "$LINE" | awk '{print $1}')
R=$(echo "$LINE" | awk '{print $2}')
SHARD=$(echo "$LINE" | awk '{print $3}')
NSHARD=$(echo "$LINE" | awk '{print $4}')

echo "Task ${SLURM_ARRAY_TASK_ID}: ${ID} shard ${SHARD}/${NSHARD} (R=${R}) on $(hostname) $(date)"
python run.py "$ID" "$R" "$SHARD" "$NSHARD"
echo "Task ${SLURM_ARRAY_TASK_ID} (${ID} s${SHARD}) done $(date)"
