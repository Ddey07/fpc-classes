#!/bin/bash
# One-time setup on a Grace LOGIN node (needs internet for pip; about 2 minutes):  bash cluster/grace_setup_env.sh
set -eo pipefail
module purge >/dev/null 2>&1; module load GCCcore/13.2.0 Python/3.11.5 >/dev/null 2>&1 || module load Python/3.11.5
python --version
V=/scratch/user/$USER/fpc_env
[ -f "$V/bin/activate" ] || python -m venv "$V"
source "$V/bin/activate"; export PIP_CACHE_DIR=/scratch/user/$USER/cache/pip
pip install -q --upgrade pip && pip install -q numpy scipy
python -c "import numpy, scipy; print('numpy', numpy.__version__, '| scipy', scipy.__version__)"
echo "environment OK -> $V"
