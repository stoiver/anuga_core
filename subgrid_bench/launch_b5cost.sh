#!/bin/bash
# launch_b5cost.sh (2026-12-15): Branch 5 bench, accuracy against cost. Stream fall (the Towradgi recipe), standard ANUGA
# and planar cells (valley plane, MIXED_ALPHA_CONNECT=1, 512 storage samples as timed on Towradgi) over a range of free
# meshes, against b5_ref. Same-mesh pairs at 5 m and 3.5 m give the cost per cell-step of each solver. CPU, OMP 8, two at a time.
cd ~/Projects/anuga_core_subgrid/subgrid_bench; source ~/miniforge3/etc/profile.d/conda.sh; conda activate anuga_subgrid_env_3.14; export OMP_NUM_THREADS=8
B="--profile compound --floor 16 --chan-depth 0.3 --fp-width 40 --fp-slope 0.02 --side 0.25 --q 5 15 35 --hold 1200 --inflow-wide"
P=results_steep/progress_b5cost.txt
run() { n=$1; shift; echo "$(date '+%F %T') start $n" >> $P; python steep_valley.py "$@" $B --name $n > results_steep/log_$n.txt 2>&1; echo "$(date '+%F %T') exit $? $n" >> $P; }
pl() { n=$1; shift; echo "$(date '+%F %T') start $n" >> $P; MIXED_ALPHA_CONNECT=1 TILT_OVER=16 python steep_valley.py planar "$@" --plane valley $B --name $n > results_steep/log_$n.txt 2>&1; echo "$(date '+%F %T') exit $? $n" >> $P; }
( run b5c_fall_free30 subfall free --row 30 --fall-area 0.2; run b5c_fall_free11 subfall free --row 11 --fall-area 0.2
  run b5c_fall_free8 subfall free --row 8 --fall-area 0.2; run b5c_fall_free5 subfall free --row 5 --fall-area 0.2
  run b5c_fall_free3.5 subfall free --row 3.5 --fall-area 0.2 ) &
( pl b5c_pv512_free30 free --row 30; pl b5c_pv512_free22 free --row 22; pl b5c_pv512_free16 free --row 16; pl b5c_pv512_free5 free --row 5 )
wait
( run b5c_std_free16 std free --row 16; run b5c_std_free11 std free --row 11; run b5c_std_free8 std free --row 8 ) &
( run b5c_std_free5 std free --row 5; run b5c_std_free3.5 std free --row 3.5 )
wait
touch results_steep/FINISHED_b5cost
