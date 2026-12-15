#!/bin/bash
# launch_b5.sh (2026-12-15): Towradgi Branch 5 compound creek on the steep-valley bench. CPU build, OMP 8.
cd ~/Projects/anuga_core_subgrid/subgrid_bench; source ~/miniforge3/etc/profile.d/conda.sh; conda activate anuga_subgrid_env_3.14; export OMP_NUM_THREADS=8
C="--profile compound --floor 16 --chan-depth 0.3 --fp-width 40 --fp-slope 0.02 --side 0.25 --q 5 15 35 --hold 1200 --inflow-wide"
run() { n=$1; shift; echo "$(date '+%F %T') start $n" >> results_steep/progress_b5.txt; python steep_valley.py "$@" $C --name $n > results_steep/log_$n.txt 2>&1; echo "$(date '+%F %T') exit $? $n" >> results_steep/progress_b5.txt; }
run b5_sub_free16 sub free --row 16 &
run b5_fall_free16 subfall free --row 16 --fall-area 0.2
wait
run b5_sub_free22 sub free --row 22 &
run b5_fall_free22 subfall free --row 22 --fall-area 0.2
wait
run b5_ref std fine --fine-half 45 --fine-area 1.0
touch results_steep/FINISHED_b5
