#!/usr/bin/env bash
# Full pipeline: feature sets already exist in core/, so this runs
#   experiments (write cache) -> analysis (tables) -> figures.
# Config: PSGREEN_ROOT (data root, default /home/max/training),
#         PSGREEN_FIGDIR (figure output, default $PSGREEN_ROOT/figures).
set -euo pipefail

export PSGREEN_ROOT="${PSGREEN_ROOT:-/home/max/training}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"     # replication/
# Pick an interpreter that can import pylibs: the original venv, else python3.
PY="${PY:-$PSGREEN_ROOT/.venv/bin/python}"
[ -x "$PY" ] || PY="python3"

echo "== data root: $PSGREEN_ROOT   interpreter: $PY =="
cd "$HERE"

echo "== E1-E3 + ID-F1 experiments (writes \$PSGREEN_ROOT/cache) =="
"$PY" experiments/e1_null.py
"$PY" experiments/e2_selection.py
"$PY" experiments/e2_all_extra.py
"$PY" experiments/e3_diversity.py
"$PY" experiments/e3_adaptive.py
"$PY" experiments/m7_idf1.py
"$PY" experiments/m2_idf1.py
"$PY" experiments/m1_idf1.py

echo "== analysis (writes \$PSGREEN_ROOT/results) =="
"$PY" analysis/sanity.py
"$PY" analysis/e4_slope.py
"$PY" analysis/make_outputs.py

echo "== figures (writes \$PSGREEN_FIGDIR) =="
"$PY" figures/results_figures_2x3.py
"$PY" figures/idf1_m7.py
"$PY" figures/idf1_m2.py
"$PY" figures/idf1_m1.py
"$PY" figures/idf1_pooled.py
"$PY" figures/adaptive_k_scatter.py

echo "== done =="
