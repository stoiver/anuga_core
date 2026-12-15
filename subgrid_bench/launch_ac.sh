#!/bin/bash
# launch_ac.sh (2026-12-15): before the GPU port. A: the planar test ladder with MIXED_ALPHA_CONNECT=1 (slopes, valley, 16 lake cases at 24 h),
# against the records slope_wm_default.jsonl, lake_rest_wm_default.jsonl, results_valley/wm_kcf1_ts0_a500. B: the Branch 5 set with 512 storage samples a cell (TILT_OVER=8).
cd /home/steve/Projects/anuga_core_subgrid/subgrid_bench
source ~/miniforge3/etc/profile.d/conda.sh; conda activate anuga_subgrid_env_3.14; export OMP_NUM_THREADS=4
rm -f results_sheet/FINISHED_AC_A results_sheet/FINISHED_AC_B
(
export MIXED_ALPHA_CONNECT=1
C="mixed 25 --standard none --planar --tensor --tensor-full --split-across --edge-breaks --edge-nsub 8 --out results_sheet/slope_ac.jsonl"
python sheet_slope.py $C --q 0.6 2>&1 | grep "steady"
python sheet_slope.py $C --q 3.4 2>&1 | grep "steady"
python sheet_slope.py $C --heights 25 --ditches --q 0.6 2>&1 | grep "steady"
python sheet_slope.py $C --heights 25 --ditches --q 0.6 --start-depth 18.3 2>&1 | grep "steady"
python sheet_slope.py $C --heights 25 --ditches --q 3.4 2>&1 | grep "steady"
python sheet_slope.py $C --heights 25 --ditches --q 3.4 --start-depth 51.8 2>&1 | grep "steady"
python valley_mixed.py --kind planar --planar-cells ground --area 500 --name ac_kcf1_ts0_a500 2>&1 | tail -2
for d in "" "--ditches"; do for sh in 180 187.5 190 195; do
  python lake_rest.py planar --hours 24 --out results_sheet/lake_rest_ac.jsonl --slope 0.001 $d --shore $sh 2>&1 | tail -1
done; done
touch results_sheet/FINISHED_AC_A
) > results_sheet/log_ac_a.txt 2>&1 &
(
export MIXED_ALPHA_CONNECT=1
for d in "" "--ditches"; do for sh in 180 187.5 190 195; do
  python lake_rest.py planar --hours 24 --out results_sheet/lake_rest_ac.jsonl --slope 0.01 $d --shore $sh 2>&1 | tail -1
done; done
export TILT_OVER=8
B="--profile compound --floor 16 --chan-depth 0.3 --fp-width 40 --fp-slope 0.02 --side 0.25 --inflow-wide --fall-area 0.2 --plane valley"
for r in 16 22; do
  python steep_valley.py planar free --row $r $B --q 5 15 35 --hold 1200 --name b5_pv8_free$r
  python steep_valley.py planar free --row $r $B --q 5 15 35 --hold 1200 --s0 0.035 --name b5s35_pv8_free$r
  python steep_valley.py planar free --row $r $B --q 5 15 35 --hold 1200 --rain 100 --name b5rain_pv8_free$r
  python steep_valley.py planar free --row $r $B --q 5 15 35 --hold 3600 --dam 4 --state --name b5dam_pv8_free$r
  TILT_OVER=0 python steep_valley.py planar free --row $r $B --q 5 15 35 --hold 3600 --dam 4 --state --name b5dam_pvac4096_free$r
done
touch results_sheet/FINISHED_AC_B
) > results_sheet/log_ac_b.txt 2>&1 &
wait
