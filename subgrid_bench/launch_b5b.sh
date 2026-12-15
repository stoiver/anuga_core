#!/bin/bash
# launch_b5b.sh (2026-12-15): Branch 5 bench, harder cases: steeper (S0 0.035), rain 100 mm/h with the inflow, a pool at the foot (tailwater 2 m). CPU, OMP 8, two at a time.
cd ~/Projects/anuga_core_subgrid/subgrid_bench; source ~/miniforge3/etc/profile.d/conda.sh; conda activate anuga_subgrid_env_3.14; export OMP_NUM_THREADS=8
B="--profile compound --floor 16 --chan-depth 0.3 --fp-width 40 --fp-slope 0.02 --side 0.25 --q 5 15 35 --hold 1200 --inflow-wide --fall-area 0.2"
run() { n=$1; shift; echo "$(date '+%F %T') start $n" >> results_steep/progress_b5.txt; python steep_valley.py "$@" --name $n > results_steep/log_$n.txt 2>&1; echo "$(date '+%F %T') exit $? $n" >> results_steep/progress_b5.txt; }
for case in "s35:--s0 0.035" "rain:--rain 100" "tail:--tailwater 2.0"; do
  k=${case%%:*}; X=${case#*:}
  run b5${k}_ref std fine --fine-half 45 --fine-area 1.0 $B $X &
  ( run b5${k}_fall_free16 subfall free --row 16 $B $X; run b5${k}_pvalley_free16 planar free --row 16 --plane valley $B $X; run b5${k}_pvalley_free22 planar free --row 22 --plane valley $B $X )
  wait
done
touch results_steep/FINISHED_b5b
