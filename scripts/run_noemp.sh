#!/bin/bash
# Robustness 2026-11-26: LASSO without labor variables (spec N). Writes only N files; B results untouched.
# Usage: bash scripts/run_noemp.sh   (run inside tmux; logs in data/B_inter/logs/noemp_*.log)
cd "$(dirname "$0")/.."
PY=~/miniforge3/envs/mapuche-allotments/bin/python
L=data/B_inter/logs
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "start $(date)" > $L/noemp_status.log
for y in 1992 2002 2017 2024; do   # sequential: metrics.csv is read-modify-write
  $PY -u -m scripts.data_processing.03_first_stage --year $y --spec N >> $L/noemp_03.log 2>&1 || { echo "03 $y FAILED" >> $L/noemp_status.log; exit 1; }
  echo "03 $y done $(date +%H:%M)" >> $L/noemp_status.log
done
for y in 1992 2002 2017 2024; do
  ( $PY -u -m scripts.data_processing.04_simulate_poverty --year $y --spec N > $L/noemp_04_$y.log 2>&1 \
      && echo "04 $y done $(date +%H:%M)" || echo "04 $y FAILED" ) >> $L/noemp_status.log &
done
wait
$PY -u -m scripts.analysis.figure_poverty_by_people N > $L/noemp_people.log 2>&1 && echo "people done" >> $L/noemp_status.log || echo "people FAILED" >> $L/noemp_status.log
$PY -u -m scripts.analysis.table_model_performance --specs N > $L/noemp_perf.log 2>&1 && echo "perf done" >> $L/noemp_status.log || echo "perf FAILED" >> $L/noemp_status.log
$PY -u -m scripts.analysis.exploratory.compare_noemp > $L/noemp_compare.log 2>&1 && echo "compare done -> data/B_inter/models/compare_noemp.md" >> $L/noemp_status.log || echo "compare FAILED" >> $L/noemp_status.log
echo "end $(date)" >> $L/noemp_status.log
