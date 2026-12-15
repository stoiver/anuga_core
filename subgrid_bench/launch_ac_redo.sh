#!/bin/bash
# the six lake cases of launch_ac.sh lost to a broken rebuild (2026-12-15)
cd /home/steve/Projects/anuga_core_subgrid/subgrid_bench
source ~/miniforge3/etc/profile.d/conda.sh; conda activate anuga_subgrid_env_3.14; export OMP_NUM_THREADS=4 MIXED_ALPHA_CONNECT=1
rm -f results_sheet/FINISHED_AC_REDO
(
for sh in 190 195; do python lake_rest.py planar --hours 24 --out results_sheet/lake_rest_ac.jsonl --slope 0.001 --shore $sh 2>&1 | tail -1; done
for sh in 180 187.5 190 195; do python lake_rest.py planar --hours 24 --out results_sheet/lake_rest_ac.jsonl --slope 0.001 --ditches --shore $sh 2>&1 | tail -1; done
) > results_sheet/log_ac_redo.txt 2>&1
touch results_sheet/FINISHED_AC_REDO
