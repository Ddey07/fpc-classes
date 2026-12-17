#!/bin/bash
# =============================================================================
# setup_env.sh -- ONE-TIME environment build for the class-test simulations.
# Run on a login node:  bash cluster/setup_env.sh
# Needs python >= 3.9 with numpy >= 1.24 and scipy >= 1.10.
# =============================================================================
set -euo pipefail

# Arseven: the venv python needs this module in EVERY shell (and in the job script), otherwise it fails with
# "libpython3.11.so.1.0: cannot open shared object file".
module load Python/3.11.5-GCCcore-13.2.0

PY=$(command -v python3 || command -v python)
echo "using $PY  ($($PY --version 2>&1))"

ENV="$HOME/fpc_env"
$PY -m venv "$ENV"
source "$ENV/bin/activate"
pip install --upgrade pip -q
pip install -q numpy scipy

python - <<'PYEOF'
import numpy, scipy
print("numpy", numpy.__version__, "| scipy", scipy.__version__)
PYEOF
echo "environment OK -> $ENV  (the submit script sources it automatically)"
