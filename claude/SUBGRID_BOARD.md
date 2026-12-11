# Subgrid algorithm: working board

Kept by the `subgrid-coordinator` agent (`.claude/agents/subgrid-coordinator.md`). Short and current. The long
report is `claude/SUBGRID_STATUS.md`. Earlier boards, with every table and the full log:
`claude/SUBGRID_BOARD_ARCHIVE_2026-12-11.md` (bench wide floor, mechanism, subK, dry marks, Branch 5, under-read
map, the Towradgi run table) and `claude/SUBGRID_BOARD_ARCHIVE_2026-12-07.md`. Synthetic bench tests and the
public Towradgi case only: no figures from the two licensed real catchments here.

Last updated: 2026-12-11 19:45 AEDT.

## Now

**Direction.** Paper's claim: lowland rivers and floodplains (Stephen, 2026-12-06). Steep ground is future
work with Towradgi (public, 1998 flood) as test bed. **Next direction (Stephen, 2026-12-10): culvert and bridge
blockage** fitted to the flood marks and gauge with a fast subgrid Towradgi (subJ, 18,112 cells, 27 min on the
GPU against 1.9 h for the supplied model). No kernel or production change is proposed; any needs Stephen's yes.

**Towradgi scores** (gitignored `subgrid_bench/results_towradgi/`; `score_all.py`; 48 marks, modelled minus
surveyed; Pioneer Rd gauge recorded peak 4.32 m at 11.25 h, 3.3 m at 10.76 h):

| run | cells | evolve s | marks mean / mean abs / rms | within 0.3 | dry | gauge peak |
|---|---|---|---|---|---|---|
| supplied | 256,688 | 6,794 | -0.160 / 0.309 / 0.366 | 28 | 1 | 4.09 |
| std_x0p5_enq (enquiry points matched) | 505,112 | 17,037 | -0.196 / 0.346 / 0.416 | 25 | 1 | 4.09 |
| std_zone2_enq (main creek 4.6 to 5.6 km at 2 m2) | 289,206 | 11,103 | -0.152 / 0.291 / 0.357 | 26 | 1 | 4.09 |
| std_zone1_enq (same zone at 1 m2) | 321,677 | 22,429 | -0.176 / 0.317 / 0.388 | 25 | 0 | 4.06 |
| subJ (subgrid, stream fall from 0.2 ha, `--inverts baseline`) | 18,112 | 1,607 | -0.406 / 0.473 / 0.569 | 16 | 11 | 4.07 |
| subK (subJ, upper creek on 20 m2 standard cells) | 28,061 | 4,301 | -0.405 / 0.464 / 0.568 | 18 | 11 | 4.09 |

**Main creek 4.9 to 5.4 km: the reference was not converged** (`trace_main_Z1.txt`, `reach_rating_Z1.txt`,
`zone_mesh.py`). Level at matched flow minus supplied, 25 / 50 / 75% rising:

| run | cell on the section, m2 | Q4a (5.10 km) | Q4e (5.00 km) |
|---|---|---|---|
| std_x3_enq | 16 | +0.33 +0.41 +0.40 | +0.36 +0.37 +0.39 |
| std_x2_enq | 12 | +0.21 +0.19 +0.18 | +0.15 +0.16 +0.19 |
| supplied | 5 | 0 | 0 |
| std_x0p5_enq | 3 | -0.23 -0.27 -0.26 | -0.18 -0.20 -0.21 |
| std_zone2_enq | 1.25 | -0.43 -0.45 -0.45 | -0.31 -0.31 -0.31 |
| std_zone1_enq | 0.64 | -0.52 -0.55 -0.54 | -0.36 -0.38 -0.39 |
| subJ | 156 | -0.52 -0.46 -0.44 | -0.42 -0.43 -0.46 |

- Steps shrink (Q4a -0.18 then -0.10; Q4e -0.11 then -0.07): the first sign of convergence. The standard run
  is now at or below subJ at 5.05 to 5.175 and 5.30 km. **subJ's main-creek deficit was mostly the reference.**
- Still open: subJ 0.21 to 0.30 m below zone1 at 4.925 to 5.025 km (just above the 4.87 km constriction).
- Real subJ differences (standard runs agree with each other): Meadow St pool 4.60 to 4.85 km, 0.1 to 0.2 m
  low; above 5.5 km about 0.1 m low; 5.325 to 5.45 km 0.06 to 0.22 m low. Matching the enquiry points fixes
  only the Meadow St pool in x0.5 (-0.12 to -0.19 becomes -0.03 to -0.07).
- Not traced: zone1's marks and gauge moved a little against zone2 though only the zone was refined.

**Blockage sensitivity with subJ** (2026-12-10; `tow_subgrid.py --block LABEL=fraction`, `blk_analyse.txt`;
supplied blockage is 0 everywhere; bias = subJ minus supplied at the same marks):

| structure | blockage | peak flow m3/s | gauge peak | largest mark changes | bias there | identifiable |
|---|---|---|---|---|---|---|
| Princes Hwy bridge | 25 / 50% | 122.7 to 106.0 / 81.2 | 0.00 | +0.35 +0.25 +0.16 / +0.68 +0.50 +0.38 | -0.05 to -0.29 | marginal / yes |
| Pioneer Rd bridge | 25 / 50% | 121.4 to 102.2 / 84.7 | +0.09 / +0.17 | +0.14 +0.09 / +0.27 +0.17 | -0.05 to -0.17 | gauge / yes |
| Towradgi Meadow St culvert | 50 / 100% | 23.3 to 12.4 / 0 | 0.00 | +0.11 / +0.22 (one mark) | -0.16 | no |
| Railway bridge | 25 / 50% | 201.4 to 199.6 / 194.2 | -0.02 | -0.04 / -0.14 (downstream side) | -0.12 to -0.33 | no |
| Branch 5 Collins St culverts | 50 / 100% | 2.0 to 1.1 / 0 | 0.00 | none (perched, flow goes over the road) | | no |

No run moves the mean mark error by more than 0.03 m: blockage at these five does not explain subJ's -0.41.

**Standard model against subJ at 50% blockage** (2026-12-11; `std_x1_princes50`, `std_x1_pioneer50` on the
supplied mesh; `scores_table_stdblk.txt`). subJ responds like the standard model at both bridges:
flow through the bridge 117.9 to 79.5 (standard) against 122.7 to 81.2 (subJ) at Princes Hwy, 127.5 to 89.6
against 121.4 to 84.7 at Pioneer Rd; mark changes correlate 0.93 and 0.98 (rms difference 0.046 and 0.015 m).
Pioneer gauge +0.22 (4.09 to 4.31) against +0.17: **subJ gives about 80% of the gauge response.** Princes
marks: 12 +0.63 / +0.68, 13 +0.55 / +0.50, but **14 +0.14 / +0.38 and 11 +0.13 / -0.08 disagree** (being
traced). The standard run with Pioneer at 50% matches the recorded peak but is early (3.3 m at 10.53 h).

**Blockage fit, Princes Hwy x Pioneer Rd** (2026-12-11; 3 x 3 with subJ at 0 / 25 / 50%, `fit_analyse.py`,
`fit_analyse.txt`, `fit_surface.png`; misfit = rms of 7 marks (12 to 14 at Princes, 0 and 5 to 7 at Pioneer)
and the gauge peak error). The two bridges act independently in subJ: the Princes marks do not move with
Pioneer, nor the gauge with Princes.

| reading | smallest misfit | at Princes / Pioneer | within 0.02 m of it |
|---|---|---|---|
| subJ itself | 0.386 (0.487 unblocked) | 17% / 50% | Princes 0 to 38%, Pioneer 38 to 50% |
| supplied + subJ's change (surrogate) | 0.314 (0.399 unblocked) | 0% / 50% | Princes 0 to 15%, Pioneer 36 to 50% |

Pioneer sits on the edge of the grid in both: the fit says 50% or more, not 50%. The Princes value differs
because subJ is 0.15 to 0.33 m low at marks 12 to 14 unblocked, where the supplied model is within 0.12 m:
**subJ's own bias is fitted as Princes blockage.** No combination moves subJ's 48-mark mean past -0.362.

**Confirming standard run, `std_x1_fit_p17_q50`** (supplied mesh, subJ's fitted values; blockage 0.17 and 0.5
seen in the structure logs; `scores_table_fitconfirm.txt`):

| run | marks mean / mean abs / rms | within 0.3 | Princes marks rms (mean) | Pioneer marks rms (mean) | gauge peak, 3.3 m at |
|---|---|---|---|---|---|
| supplied | -0.160 / 0.309 / 0.366 | 28 | 0.091 (-0.02) | 0.547 (-0.51) | 4.09, 10.67 h |
| std_x1_pioneer50 | -0.145 / 0.296 / 0.351 | 28 | 0.091 (-0.02) | 0.416 (-0.32) | 4.31, 10.53 h |
| std_x1_fit_p17_q50 | -0.135 / 0.298 / 0.352 | 28 | 0.187 (+0.11) | 0.418 (-0.32) | 4.31, 10.53 h |
| surrogate at 17 / 50% | -0.140 / 0.303 / 0.360 | 27 | 0.202 (+0.15) | 0.440 (-0.36) | |

- **The surrogate predicts the standard run**: rms difference 0.054 m over the 7 marks, 0.031 over all 48;
  largest 0.15 at mark 11 (read on different ground in the two models).
- **The Princes 17% is not confirmed**: it doubles the Princes marks' error in the standard model and changes
  nothing else against Pioneer 50% alone. The standard model's fit is Princes 0%, Pioneer 50% or more, as
  the surrogate said. Fit with the surrogate, not with subJ's own misfit.
- Gauge on every yieldstep (180 s): peak 4.35 at 11.15 h against the recorded 4.32 at 11.25 h; still early on
  the rise (3.3 m at 10.53 h against 10.76 h, 15 min frames), and the gauge rms worsens 0.31 to 0.46.
- Pioneer marks 6 and 7 stay 0.54 and 0.61 m low at 50%: not a blockage of this bridge.

**Structure table** (`compare_structures.py`): upstream and downstream were labelled the wrong way round at the
Railway, Pioneer Rd and N Distributor bridges (the supplied model mounds at the outlet end on 5 m2 cells);
fixed 2026-12-11. The operator's flow and direction were never affected.

**Steep creeks, as left 2026-12-10** (detail in the 2026-12-11 archive). Mechanism: the mass flux's
level-jump term carries 20 to 63% of the outflow free of friction; closure deficit / depth = 0.39 G^1.33
gives steep-reach means only. Mixed cells on the bench -0.04 to -0.07 with pools exact; subK fixes Q4c,
overshoots Q4b (+0.09 to +0.14) at 2.7x cost. Dry marks: 11 in subJ (5 level deficit, 3 one-level reading,
2 supplied bed, 1 marginal). Branch 5 gap is a rough steep reach (n 0.15), not the culverts.

**Bench prototype (`subgrid_bench/mixed_cells.py`, `mixed_flux.c`), parked since 2026-12-06 behind Towradgi.**
Defaults: the variable-tilt cell is the planar cell (`--planar`; 2026-12-04); `--kc-floor 1` with the grouped
pass and `--wall-mirror normal` (2026-12-05); `--tilt-store 2` (2026-12-06). Off by default: `--tilt-sheet`,

## Runs in progress

None. The GPU is idle.

## Queue / open items

1. Blockage fit: done and confirmed 2026-12-11 (above). Open: Pioneer above 50% (the fit is at the grid
   edge) against the early rise at the gauge; Pioneer marks 6 and 7.
2. Princes Hwy marks 11 and 14: why subJ and the standard model respond differently (existing output).
3. Main creek: subJ's residual at 4.925 to 5.025 km; whether the standard level has settled (steps -0.10 and
   -0.07 m at 0.64 m2). A finer zone would cost over 12 h.
4. Steep rough reaches: Q4b overshoot on 12 m2 first-order standard cells; whether refine-and-standard
   carries elsewhere at an acceptable cost; the closure needs another term for flat deep reaches and pools;
   pool below Collins St 0.2 to 0.36 m low, control not traced; edge-level kernel change stepped back from,
   not dropped.
5. Early delivery in subgrid cells: would need a storage or travel-time term (a design change); not proposed.
6. Bench, parked: see the archive, queue 1 to 6. Real-terrain tests once the algorithm is settled (local only).

## Test ladder and reference figures (bench)

- **Bare slope** (`sheet_slope.py`, 166 cells): Manning 18.30 / 51.82 mm at 0.6 / 3.4 L/s/m; default cell 18.298 /
  51.875. With ditches the reference is the backwater curve, 34.13 / 67.39 (`slope_ref_gvf.py`); default 33.931 /
  67.661. The standard solver is not a reference there to 0.5%.
- **Lake at rest** (`lake_rest.py`, 16 cases, 24 h; all-wet case to 96 h): `results_sheet/lake_rest*.jsonl`,
  compare with `results_sheet/lake_cmp.py` against `lake_rest_wm_default.jsonl`.
- **Ditch plane** (`ditch_plane.py`, 2,998 triangles): low rain scored on ditch depth (free ditch 162.1 mm at
  x 37 by the reference, 163 by the backwater curve; default 143.5, 156.6 on 20 m cells), not on the held band
  (the reference's sheet is not converged). 7.2 mm/h: east channel edge fluxes, reference 1.050 / 0.864 / 0.818 /
  0.823 / 0.851 / 0.915 m3/s at y 15 to 162.5; held 34,063 m3.
- **Valley** (`valley_mixed.py --kind planar --planar-cells ground --area 500`, 3,082 cells): record
  `wm_kcf1_ts0_a500`, 55,321 steps. Tolerance (Stephen, 2026-12-06): steps within 10% and gauges within 5 mm
  rms count as the same. `results_valley/compare_valley.py NAME wm_kcf1_ts0_a500`.

## Traps

- Compare like with like: check `summary.json` (mesh, `edge_nsub`, samples, flags, inverts) before one table.
- Towradgi: `Max_quantities*.csv` has no header and its rows are not in cell order (match by position). The
  supplied model gives no culvert inverts and its enquiry points sit 13 m out from the exchange lines, on banks:
  12 of 22 are perched over 1 m, and each mesh lands them on different ground. A dry mark is scored with a level
  under the ground. Sections 50 m above a bridge are in its backwater.
- A size-field mesh has cells from about 0.15 to 1 times the target area; the smallest set the step.
  `relax_passes` breaks the 28 degree limit (lowest 14).
- Meshing: node every crossing with shared exact vertices; nested regions lose resolution once breaklines cut
  them (use a size field); check slivers and save a picture before a long run.
- Stop a queue by killing the queue shell, then the python PID, then the tmux session. Wait on `FINISHED_*`
  files, not `pgrep`. A chain started from a script picks up module edits between runs.
- The valley run is not reproducible to rounding (2 to 9% in steps). A lake test that passes for an hour
  proves little (growth showed after 12 h; the late jump at 84 h).
- The ditch plane's top ditch (y 975) collects a row and a half: leave it out of scores. At 3.6 mm/h the band
  agrees with the reference by cancellation.
- A table of N samples made by grouping bed points is biased high in stage; compare cells at equal samples,
  512 or more a cell on the valley.
- Kernel notes (side discharge rescaling, subface indexing, dry level cells, the boundary flux integral taken
  before the draining limiter) are in the archive's Traps section: read it before editing `mixed_flux.c`.

## Log

- 2026-12-01 to 12-07: mixed-cell prototype to defaults; Towradgi steps 1 to 4; "Let's go with 3"; x0.5
  first taken as converged at the marks; first prune (archive 2026-12-07).
- 2026-12-09: phase 2 and "Try A"; steep-valley and wide-floor benches (one level low by 0.47 of the fall
  across a cell; exit datum and edge levels fail; mixed cells -0.04 to -0.07); subJ -0.406; subK.
- 2026-12-10: dry marks, Branch 5, under-read map; main creek traced; std_x0p5_enq and std_zone2_enq: Q4a
  -0.27 then -0.45 against supplied, subJ -0.46; blockage sensitivity, 10 subJ runs.
- 2026-12-11: std_zone1_enq: Q4a -0.55, Q4e -0.38, steps shrinking; standard blockage check: subJ follows the
  standard model at Princes Hwy and Pioneer Rd (gauge response 80%); structure table labels fixed; second
  prune (archive 2026-12-11); blockage fit 3 x 3 and `std_x1_fit_p17_q50`: surrogate holds to 0.05 m, the
  standard model wants Princes 0%, Pioneer 50% or more.
