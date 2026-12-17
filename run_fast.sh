#!/usr/bin/env bash
# run_fast.sh -- data preparation, data analyses, study 3, figures and tables (see README.md, "Quick route").
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
echo "== data";      (cd data/nhanes && Rscript prep_nhanes.R); (cd data/cgm && $PY prep_cgm.py)
                     (cd data/bbk && $PY prep_bbk.py);        (cd data/fed && Rscript prep_fed.R)
echo "== analyses";  (cd analysis && $PY data_analysis.py && $PY interior.py && $PY margins.py && $PY counterexample.py)
echo "== study 3";   $PY simulations/study3/spacing_curve.py
echo "== figures and tables"
(cd figures_tables && $PY paper_figs.py && $PY fig_motivation.py && $PY fig_ladder.py && $PY make_sim_tables.py && $PY text_tables.py)
echo "done: output/figures, output/tables, output/*.json"
