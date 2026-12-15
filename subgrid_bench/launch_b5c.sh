#!/bin/bash
# launch_b5c.sh (2026-12-15): Branch 5 bench with a 4 m embankment at y 55 (pool held by its crest), and a lake at rest behind it.
cd ~/Projects/anuga_core_subgrid/subgrid_bench; source ~/miniforge3/etc/profile.d/conda.sh; conda activate anuga_subgrid_env_3.14; export OMP_NUM_THREADS=8
B="--profile compound --floor 16 --chan-depth 0.3 --fp-width 40 --fp-slope 0.02 --side 0.25 --inflow-wide --fall-area 0.2 --dam 4 --state --hold 3600"
run() { n=$1; shift; echo "$(date '+%F %T') start $n" >> results_steep/progress_b5.txt; python steep_valley.py "$@" --name $n > results_steep/log_$n.txt 2>&1; echo "$(date '+%F %T') exit $? $n" >> results_steep/progress_b5.txt; }
run b5dam_ref std fine --fine-half 45 --fine-area 1.0 $B --q 5 15 35 &
( run b5dam_fall_free16 subfall free --row 16 $B --q 5 15 35; run b5dam_pvalley_free16 planar free --row 16 --plane valley $B --q 5 15 35; run b5dam_pvalley_free22 planar free --row 22 --plane valley $B --q 5 15 35
  )
wait
touch results_steep/FINISHED_b5c
