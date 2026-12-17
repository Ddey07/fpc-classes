# grace_env.sh -- sourced by the Grace job script and by hand:  source cluster/grace_env.sh
# Python 3.11.5 needs its toolchain first; the venv lives in scratch (home is 10 GB).
module purge >/dev/null 2>&1
module load GCCcore/13.2.0 Python/3.11.5 >/dev/null 2>&1 || module load Python/3.11.5
export FPC_VENV=/scratch/user/$USER/fpc_env
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPYCACHEPREFIX=/scratch/user/$USER/cache/pycache
if [ -f "$FPC_VENV/bin/activate" ]; then source "$FPC_VENV/bin/activate"; else echo "[grace_env] venv missing: run  bash cluster/grace_setup_env.sh"; fi
