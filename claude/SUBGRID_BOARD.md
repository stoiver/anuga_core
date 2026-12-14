# Subgrid algorithm: working board

Kept by the `subgrid-coordinator` agent (`.claude/agents/subgrid-coordinator.md`). Short and current. The long
report is `claude/SUBGRID_STATUS.md`. Earlier boards, with every table and the full log:
`claude/SUBGRID_BOARD_ARCHIVE_2026-12-11.md` (bench wide floor, mechanism, subK, dry marks, Branch 5, under-read
map, the Towradgi run table) and `claude/SUBGRID_BOARD_ARCHIVE_2026-12-07.md`. Synthetic bench tests and the
public Towradgi case only: no figures from the two licensed real catchments here.

Last updated: 2026-12-12 05:00 AEDT.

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
- **Pioneer at 75% with subJ** (`blk_pioneer_75`, 2026-12-11 evening; same arguments as `blk_pioneer_50`):
  gauge peak 4.07 / 4.16 / 4.24 / 4.36 at 0 / 25 / 50 / 75% (recorded 4.32); 3.3 m at 10.59 / 10.56 / 10.51 /
  10.34 h (recorded 10.76); gauge rms 0.31 / 0.31 / 0.33 / 0.58. Surrogate for the standard model at 75%:
  peak 4.38 (4.45 with the x 1.25), Pioneer marks 0, 5, 6, 7 at +0.11 -0.03 -0.50 -0.54 (rms 0.372 against
  0.436 at 50%), misfit of 7 marks and gauge peak 0.27 against 0.31. The marks still pull the fit up, but the
  gauge overshoots and the rise is 0.4 h early: **the gauge bounds Pioneer near 50% for the standard model;
  marks 6 and 7 need something other than this bridge.**

**Three checks, 2026-12-12** (`go_extra.sh`; an Opus review of subgrid against the full model is in the
gitignored `results_towradgi/REVIEW_subgrid_vs_full_2026-12-11.md`, not yet checked line by line):

| run | cells | evolve s | marks minus supplied, mean / rms | marks against surveyed, mean / rms | gauge peak | area over 0.3 m, km2 |
|---|---|---|---|---|---|---|
| supplied | 256,688 | 6,794 | 0 | -0.160 / 0.366 | 4.09 | 0.745 |
| std_x4_enq | 69,308 | 1,086 | +0.075 / 0.195 | -0.085 / 0.338 | 4.09 | 0.822 |
| std_x4_pioneer50 | 69,308 | 1,094 | +0.087 / 0.203 | -0.074 / 0.328 | 4.29 | 0.824 |
| subJ | 18,112 | 1,607 | -0.245 / 0.415 | -0.406 / 0.569 | 4.07 | 0.588 |
| subJ_rep (current script) | 18,112 | 1,609 | identical to subJ | | 4.07 | 0.588 |
| subJ_bn10 (`--building-n-cap 10`) | 18,112 | 1,608 | -0.244 / 0.414 | -0.404 / 0.568 | 4.07 | 0.588 |

- **subJ repeats exactly** (marks and the 60 s gauge series to 4 decimals): the 17:11 edit to `tow_subgrid.py`
  changed nothing, and the 75% run sits with the others.
- **The building friction cap is not the floodplain deficit**: n = 10 against 1 moves no mark by more than
  0.011 m, the area not at all, and the peak water held 721.8 against 722.0 ML (1/n is averaged, so a
  building carries nothing either way). What is
  left of that candidate is the side-by-side averaging itself: a design question.
- **The 69k-cell standard mesh gives the blockage response as well as subJ, in two thirds of the time.**
  Pioneer 50%, mark changes against the supplied mesh's: x4 correlation 0.982, rms difference 0.017 m, gauge
  +0.20 against +0.22; subJ 0.975, 0.015, +0.17. Fitted through the surrogate (supplied plus the
  change) the two are equal, since the bias cancels; x4 is quicker. It is not clean at the fit marks (mark 13
  +0.28 against -0.12 on the supplied mesh) and floods 10% more area. **For fitting blockage today: equal
  response, std_x4 quicker** (Stephen's test, 2026-12-12: subgrid for fitting only if faster than coarse
  standard).
- Two questions kept apart from here (Stephen, 2026-12-12): subgrid against standard ANUGA, model to model;
  and changing the model to fit the observations.

**Scoring read the same way, and subJ's cost** (2026-12-12, existing output; `rescore_consistent.py`):
- Dry marks read at the mark's 1 m ground (the standard runs have 0 or 1 dry, so they barely move): subJ
  -0.406 becomes -0.313 mean, 0.569 becomes 0.458 rms, 20 within 0.3 (was 16). Reading every mark as
  max(level, ground) gives the same. subJ minus supplied -0.245 / 0.415 becomes -0.151 / 0.247 m (mean / rms;
  against std_zone1_enq -0.137 / 0.253). This reading is the kindest possible to a dry mark: **subJ is at
  least 0.15 m low against the supplied model, with 11 marks dry against 1.**
- Extent is not settled. Read as each cell's level over the 1 m bed, the standard runs' area grows steadily
  with cell size (x0.5 1.225, supplied 1.411, x2 1.630, x3 1.745, x4 1.850 km2), so that reading counts thin
  water on sloping cells; the cell-depth reading has the opposite bias. subJ mixes the two (plain cells by
  depth, subgrid cells by level with a connectivity test). No extent ratio, the review's -21% included, holds
  until one rule is chosen and checked against the marks.
- **Time step:** subJ 525,876 steps (mean 0.185 s, 0.147 s at the peak), std_x4 566,223 (0.172 s): about the
  same. The subgrid limit uses the deepest wet subface (`_limit_timestep`, CFL 0.5) and the kernel's
  `domain.radii` (cell 354: 2.36 m, against an inradius of 3.2 m; the first estimate used the inradius and
  wrongly found the off-peak limiter unexplained). With `radii` the still-water estimate matches the run:
  0.184 s at 5 h (recorded 0.179), 0.163 s at 11 h. Step with the worst 1 / 3 / 6 cells not limiting:
  off the peak 0.26 / 0.33 / 0.35 s; at 11 h 0.178 / 0.198 / 0.211 s (Railway cells 2200, 2191 next).
- **Cost a step:** subJ 3.06 ms for 18,112 cells; std_x4 1.93 ms for 69,308.
- **Diagnostic runs, 2026-12-12** (`go_dtdiag.sh`, subJ -3 to 6 h; `--dt-diag` in `tow_subgrid.py` records the
  limiting cells each yieldstep, on the CPU build since the GPU never returns `max_speed`; `dtdiag_cpu/dt_diag.npz`):
  - **The subgrid cap (CFL 0.5) sets every step**: median 0.18 s from 3 to 6 h, where the flux CFL (1.0) would
    allow 0.32 s. CFL 0.5 is there for the conveyance split (partly wet channel cells oscillate at 0.75).
  - **One cell sets 88% of the steps**: cell 354, subgrid, 11 m from the Towradgi Meadow St culvert's exchange
    line, inradius 2.36 m; its speed is the deepest subface's (7 m/s) at a volume depth of 1.1 m. Five other
    subgrid cells set the rest. The off-peak limiter is this cell, not velocity elsewhere.
  - **GPU 3.06 ms a step, CPU (8 threads) 5.79 ms**: the GPU is 1.9 times faster (480 against 909 s).
  - **nsys** (`dtdiag_nsys.nsys-rep`, -3 to 0 h, 39,779 steps): `core_compute_fluxes_subgrid` 1.38 ms a step
    (60% of GPU time), `core_subgrid_storage_update` 0.66 ms (29%; one thread a cell, two serial loops over
    the 64 sub-triangles with a `pow` each, over plain cells too), the rest about 0.3 ms (rate operators: 49
    launches a step at 2 us). Kernel time, not launch overhead, is the cost.
  - **Route 1 (cells 354, 357, 2842 made ordinary) rejected before running** (`--force-plain`, `prep_fp3`):
    the three are the creek's path into the Towradgi Meadow St culvert (lowest ground 14.23 to 14.27 m, culvert
    bed 14.45 m). An ordinary cell takes its mean bed, which raises their shared edges from 14.2-14.4 to
    17.8-18.4 m: a 3.5 to 4 m dam at the inlet. 357 is also an exchange cell. Flooring their sub-beds at the
    invert removes 0.2 m: no gain. Even if 354 alone could go, the step rises about 1.4 times off the peak
    and 1.1 times at it: about 400,000 steps, about 1,200 s on the GPU, still behind std_x4.
  - **Route 2 gated**: 354 is partly wet off the peak (wet fraction 0.39 to 0.50), the case CFL 0.5 exists
    for; 357, 3251, 2843 are 0.94 to 1.00. Its ceiling is the flux limit, about 0.32 s.
  - Routes as first listed (each needs Stephen's go): remove or merge cell 354 and its few
    neighbours (mesh); apply the 0.5 cap only where the split oscillates (design); restructure the storage
    update (kernel: skip plain cells, a thread per sub-triangle) and look at the subface flux kernel.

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

1. Blockage fit: std_x4 grid done 2026-12-13 (Log): Princes 0%, Pioneer 50%. Open: the gauge 0.5-0.9 m high
   before and after the peak (not the bridge, rain losses or the dry start; see the gauge runs); Pioneer marks
   6 and 7 low.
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

### Kernel work 2026-12-12 (commits 287c8222, 673d7f93)

- Subgrid storage update and edge flux reworked on the GPU; rain operators batched into one kernel per run.
- subJ 24 h (RTX 5070 laptop): bitwise identical to subJ_rep (marks, gauge series, pond volumes); evolve 1,609 -> 1,518 s (kernels) -> 1,170 s (with rain batching); 3.06 -> 2.23 ms a step.
- std_x4 rerun with the batching (std_x4_enq2, 2026-12-12): evolve 1,086 -> 818 s, output bitwise identical to std_x4_enq (stage and momentum, all 109 frames). On Towradgi coarse standard is now ~30% cheaper than subJ (1,170 s) and more accurate: use std_x4 for the blockage fitting; the subgrid speed case rests on lowland models (Lismore).
- Tests: CPU fast suite 3,851 pass; test_mode2 and test_tensor_full exit 0 on both builds (GPU test_mode2's legacy-vs-unified roundoff moved at 1e-14 m, cause not traced); new test_gpu_rate_batch passes on both builds.
- Test_GPU_RK3 dam-break (mode 1 vs mode 2, 1.2e-6 m) failed on the GPU build: a real bug, the device not zeroing dry-cell momenta at a yield as the host does, fixed upstream in beabbd37. My first reading (roundoff amplified at the dry front, tolerance raised in 9f79b7a9) was wrong; 9f79b7a9 reverted (a37bc842) and upstream develop merged (00e38cc8): the test passes at 1e-10 on both builds, and the Towradgi 6 h check (k10) is bitwise k9.
- Rain batching opened upstream as PR #559 (anuga-community develop).

### std_x4 blockage grid 2026-12-13 (Princes 0/10/20% x Pioneer 40/50/60%)

- 9 runs of `std_x4_enq` (69,308 cells, GPU, 817-819 s each), `results_towradgi/stdcase/std_x4_fit_pr*_pi*.toml`;
  scored by `score_all.py` (`scores_table_fitx4.txt`), fitted by `fit_x4.py` (`fit_x4.txt`, `fit_x4.png`).
- Princes: 0% best on every measure. Marks 12-14 rms 0.17 / 0.20 / 0.26 m at 0 / 10 / 20% (mean +0.05 -> +0.19);
  it does not move the gauge or the Pioneer marks.
- Pioneer: the gauge peak fixes it near 50% (error -0.05 / -0.01 / +0.05 m at 40 / 50 / 60%). The marks still
  improve to the grid edge (rms 0.37 / 0.35 / 0.33, mean -0.32 / -0.29 / -0.26): 6 and 7 stay low whatever the
  blockage. Combined (7 marks + peak) 0.282 / 0.269 / 0.257 at Princes 0%: the edge minimum is driven by the marks.
- Gauge rms 8-16 h worsens with blockage (0.57 / 0.63 / 0.72): the model is 0.5-0.9 m high at the gauge before and
  after the peak at every blockage (only the peak matches). At 60% the pulse at 9.6 h passes 3.3 m, so the
  "3.3 m crossing" jumps to 9.36 h (an artefact, not a shift of the main rise).
- Recommendation: Princes 0%, Pioneer 50% (gauge peak); more Pioneer blockage buys 0.02 m on the marks at the
  cost of the hydrograph. Pioneer marks 6 and 7 and the first pulse need another explanation.

### Pioneer Rd gauge runs 2026-12-13 (all Princes 0%, std_x4, `results_towradgi`)

- Plots: `fit_x4_gauge_full.png` (from -9 h with rain), `nobr_gauge.png`, `il_gauge.png`, `cl_gauge.png`,
  `warm_gauge.png`; scores in `scores_table_{il,cl,warm}.txt`. Levels in m: (pulse at 9.6 h, at 13 h, peak);
  recorded (2.33, 1.93, 4.32).
- Bridge opened (Pioneer 0%, `std_x4_nobr_pi00_b{1,3,10}`, Boyd `barrels`): 1 barrel (2.98, 2.38, 4.10), 3 barrels
  (2.79, 2.31, 3.63). 10 barrels oscillates 0.5-1 m (the Boyd operator is unstable at that capacity; average
  ~2.6, ~2.0, ~3.2). The bridge sets the peak; the levels before and after the peak barely move.
- Initial loss (`make_il_rain.py`: copies of the rain .tms with the first L mm taken off, `Forcing/Rainfall/HortIL*`):
  20 mm matches the first pulse at 4 h (1.6 against 1.74 m); no effect after 6 h; marks unchanged.
- Continuing loss after 20 mm (2 / 4 / 6 mm/h): gauge rms 0.59 -> 0.51 / 0.44 / 0.39, 9.6 h 3.16 / 3.04 / 2.91,
  but the 48-mark mean -0.075 -> -0.087 / -0.101 / -0.113. The gauge and the marks pull opposite ways.
- Dry start: the 3 m3/s creek inflow needs ~6.5 h to reach the gauge, so with the 3 h burn-in the gauge reach is
  dry until 2.7 h. A 12 h burn-in (`std_x4_warm12_pi50`) gives base flow 0.75 m from -5.5 h (recorded 0.70 m: the
  supplied 3 m3/s is right), but from 3.5 h on the run is identical to the 3 h burn-in. The record rises from
  -1.2 h, before the rain files start (only 4 of 62 gauges rain in the first minute): rain before t = 0 is missing.
- East boundary is a constant stage 0.0 (no tide), so the tailwater cannot explain levels that are too high.
- Open: why the model's response at mid flows is too strong (rain on the grid reaching the creek too fast; channel
  conveyance or storage near the gauge; the gauge record itself).
- Fine baseline against std_x4 at the gauge (`baseline_gauge.png`, both Pioneer 0%): the baseline matches the record
  after the peak (1.92 against 1.93 m at 13 h); std_x4 is 0.45 m high. The coarse lower creek holds the level up.
  Before the peak the baseline is also high (2.79 at 9.6 h): mesh is only part of that.
- Lower creek refined (CreekBanks east of x 307350, Pioneer Rd to the mouth, at 8 m2; all Pioneer 50%, 20 mm loss;
  `sflc_gauge.png`). Levels (9.6 h, peak, 13 h, 15 h); recorded (2.33, 4.32, 1.93, 1.18):
  - std_x4 regions (3.26, 4.31, 2.59, 1.47), 795 s; + lower creek, regions `std_x4_lc8` (3.13, 4.22, 2.22, 1.21), 1,719 s.
  - size field (`lc_mesh.py`, graded, 28 deg, riverwall breaklines): `std_sfx4` 70,944 cells (3.26, 4.38, 2.60, 1.56),
    1,085 s; `std_sfx4lc8` 88,975 cells (3.09, 4.28, 2.16, 1.16), 1,863 s. Refining fixes the gauge after the peak.
  - Marks: a different mesh realisation moves single marks far from the change by up to 0.57 m (31, 18, 43, 12, 14
    between sfx4 and sfx4lc8, all west of x 306800); mark rms 0.319 / 0.354 is mesh noise, not the refinement.
- Mark sampling (`marks_robust.py`): mesh noise between run pairs that differ only by the mesh (40 marks outside the
  lower creek) is 0.12-0.21 m rms by single cell, 0.09-0.15 by linear interpolation of the wet cells' peak stage
  (`lin`), 0.07-0.12 by a 20 m mean (biased +0.05 m: it takes in higher ground). Use `lin`; ~0.1 m is the floor.
- Princes 0/10/20% on `mesh_sfx4lc8` (`princes_check.py`, Pioneer 50%, 20 mm): Princes marks rms (lin) 0.225 /
  0.296 / 0.371 (std_x4: 0.171 / 0.203 / 0.262). Princes 0% holds on both meshes; mark 12 is +0.25 m at 0% on the
  size-field mesh against -0.04 on std_x4 (mesh-sensitive near the bridge). Pioneer marks rms 0.43 on sfx4lc8
  against 0.34 on std_x4: refining the lower creek lowers them, so they no longer back up the 60% edge of the grid.
- Creek inlet: the 3 m3/s `Creek_Inlet_West` sits on the escarpment face inside the rained-on catchment (the
  original script added 20 m3/s "for GPU testing"); about 12% of the event volume, double counted. Queued on
  sfx4lc8: inlet removed, and 0.1 m3/s base flow at the creek head (x 304350, 12 h burn-in), each with the east
  boundary at 0 m and with the tide (`east_tide.csv` from Forcing/Tide/Pioneer.tms, -0.35 to +0.65 m).
  Result (gauge at 4.3 h / 9.6 h / peak / 13 h / 15 h; recorded 1.73 / 2.33 / 4.32 / 1.93 / 1.18): with the inlet
  0.95 / 3.09 / 4.28 / 2.16 / 1.16; without it 0.29 / 2.99 / 4.26 / 2.05 / 1.01. Base flow 0.1 m3/s and the tide
  change nothing at the gauge (the gauge cell sits dry at 0.17 m before the storm in all four runs, so the
  recorded 0.70 m base level is not reproduced by either). Marks unchanged (rms 0.355 cell, 0.336 lin). Gauge rms
  0.49 -> 0.58, all from the dry start and the missing 4 h pulse. Without the inlet the 9.6 h hump is still
  0.66 m high and the tail after 14 h falls 0.2 m low. Evolve 1,633 s without the inlet against 1,863 s with it.
- Losses without the inlet (queued 19:03, `go_loss2.sh`, tmux `loss2`): sfx4lc8, no inlet, tide; IL 0/10/20 mm x
  CL 0/4 mm/h (IL20 CL0 is the noin_tide run above). Plot `plot_loss2.py` -> `loss2_gauge.png`.
  Result (4.3 h / 9.6 h / peak / 13 h / 15 h; recorded 1.73 / 2.33 / 4.32 / 1.93 / 1.18): IL0 1.66 / 2.99 / 4.26 /
  2.05 / 1.01; IL10 0.86 / 2.99 / ...; IL20 0.29 / 2.99 / ...; CL 4 mm/h takes 0.27-0.32 m off 9.6 h and 0.2 m off
  13-15 h (1.82 / 0.80) whatever the IL. IL0 without the inlet recovers the 4 h pulse; IL only touches the first
  pulse. Marks: CL0 rms 0.337 (lin) for every IL, CL4 0.344 (mean -0.095). Gauge rms 0-16 h 0.55 (IL0) to 0.71
  (IL20 CL4), dominated by 0-3.5 h where the model sits at 0.2 m against about 1 m recorded. The record sits
  about 0.5 m above the model at low flow both before the storm and after 14 h: an unmodelled low-flow control or
  datum, so compare the gauge above about 1.5 m only. Choice: no inlet, tide, IL0, CL0. The 9.6 h hump (+0.66 m)
  stays; it is not the inlet, the IL or the bridge (no-bridge runs left 9.6 h nearly unchanged).
- Rainfall check (`rain_check.py` -> `rain_check.png`, no runs): the 49 polygons use 4 rain patterns (scaled per
  polygon). Main pattern (1000 group, 57% of the area, east and centre) has a lull at 9.0-10.0 h (about 2 mm per
  15 min) before the 10.25-11 h burst. The two western escarpment groups (100/101/200, 16%; 600/800/8002/801, 17%)
  rain hard through 9-10 h (20-37 mm per 15 min) and lead the main pattern by 25-30 min in 6-12 h (cross-
  correlation; no lead in 0-6 h, so not a fixed clock offset). 8-10 h depth: 85 mm on the 8 wettest western
  polygons (38% of the area) against 48 mm elsewhere; west of x 306000 353 mm total against 303 mm east. That
  western burst is what builds the 9.6 h hump. Candidates: western rain over-read (single gauges spread over large
  escarpment polygons), forested escarpment losing more than the urban lower catchment, or storm timing.
- Western rain tests (queued 22:36, `go_west.sh`, tmux `west`; `make_west_rain.py`; plot `plot_west.py` ->
  `west_gauge.png`): sfx4lc8, IL0, no inlet, tide; CL 5 and 10 mm/h on the 21 polygons with centroid x < 306000
  only (catchment mean 323 -> 287 / 264 mm), and the 600 group delayed 25 min and the 100 group 30 min.
  Result (4.3 / 7 / 9.6 h / peak / 13 / 15 h; recorded 1.73 / 1.77 / 2.33 / 4.32 / 1.93 / 1.18; gauge rms 4-14 h;
  marks lin mean/rms): all rain 1.66 / 2.10 / 2.99 / 4.26 / 2.05 / 1.01, 0.33, -0.072/0.337. CL5 west 1.29 / 1.80 /
  2.73 / 4.23 / 1.89 / 0.83, 0.27, -0.093/0.343. CL10 west 1.10 / 1.58 / 2.41 / 4.19 / 1.79 / 0.72, 0.32,
  -0.114/0.345. Delayed 1.50 / 1.91 / 2.69 / 4.15 / 2.42 / 1.15, 0.37, -0.120/0.357 (a new bump at 8 h, lower
  peak, recession too high: timing rejected). CL4 everywhere 0.38. Western loss is the better lever: CL5 west
  gives the best gauge fit so far; CL10 west matches 9.6 h but loses the 4 h pulse. The gauge and the marks pull
  opposite ways again, but the marks move only 0.006-0.008 m rms (mesh noise is 0.13), so the gauge decides.
- Base flow into the Pioneer branch (2026-12-14, analysis only: `baseflow_check.py`, `gauge_rating.py`):
  - The whole 7.5 km2 catchment drains past the gauge (main stem). The 0.1 m3/s at x 304350 got only to x 305261
    in 12 h: about 3,200 m3 sat in pits and wet films on the upper branch, none reached the gauge.
  - The DEM holds no pool at the gauge (bed 0.17, spill to the sea 0.17).
  - The record never drops below 0.70 m (-9 h to 62 h) and takes until about 28 h to fall back to it: a floor (a
    pool behind a sill or closed entrance, or the logger floor), not base flow. By the model rating (transect at
    the gauge) 0.70 m with no pool would need about 5 m3/s, impossible for the 8 h dry spell before the storm.
    The tide never exceeds 0.65 m, so a pool perched at 0.70 m would not be tidal, which fits the flat record.
    results.tex (run F) already tested a 0.7 m sill under the bridge and a lagoon perched at 0.7 m: marks moved
    under 0.01 m; the gauge was not compared.
  - Rating at the gauge (CL5 west run): 0.83 m 6.2 m3/s, 1.09 m 8.6, 1.27 m 14, 1.8 m 23, 2.7 m 50, 4.2 m 170.
    The tail gap after 14 h (0.8 against 1.1 m) is about 2.5-3 m3/s, which is what the old 3 m3/s inlet supplied.
  - The CL5 west loss removes 348,000 m3. Returned through a linear reservoir with k = 24 h it gives 0.7 m3/s at
    4.3 h, 1.5 at 9.6 h, 2.1 at 13-16 h and 2.4 at 24 h: the tail's missing flow, little in the 9.6 h hump.
  - Proposed: (1) pool: a 0.70 m sill across the mouth and initial stage 0.70 behind it; (2) delayed return of the
    western loss as a rate over the upstream channel polygons (CreekBanksW0+W1, 0.33 km2), so it starts in the
    channels and does not have to fill pits.
  - The DEM closes the channel at Pioneer Rd (embankment, lowest point 2.94 m): below that all flow goes through
    the Boyd culvert, whose invert comes from the enquiry cells (0.06 / 0.13). `invert_elevations = [0.70, 0.70]`
    (toml-supported) gives a spill level of 0.70 at the gauge; the pool is 280 m of creek, 3,000 m2, 1,100 m3.
- Spring runs (queued 08:09 2026-12-14, `go_spring.sh`, tmux `spring`; inputs `make_spring.py`; plot
  `plot_spring.py` -> `spring_gauge.png`), sfx4lc8, IL0, CL5 west, tide, 12 h burn-in:
  - springs: 0.1 m3/s in total in 7 inlets where channels draining >= 0.15 km2 cross the 50 m contour, split by
    contributing area (34, 23, 15, 12, 6, 5, 4 L/s); the hollows on their flow paths start full
    (`spring/wetstart_*.npy`, 65,000 m3, mostly ponds behind road culverts, about 9 mm over the catchment);
  - + sill: Pioneer culvert invert 0.70, height 2.9 (soffit kept); smoke test held the gauge at 0.70;
  - + delayed return: the CL5 west loss (348,000 m3) through a linear reservoir (k 24 h) as a rate over
    CreekBanksW0+W1 (324,000 m2 of cells); 138,000 m3 returned by 24 h.

**Spin-up queued (2026-12-14 09:13, tmux `spinup`, after the spring batch).** Run 1 (springs + wet start) is done: the springs never reach the gauge (0.17 m = bed, −12 h to 1 h); 4.3 h rises 1.29 → 1.62, nothing changes from 7 h on (16 h still 0.64 against 1.10). So, at Stephen's suggestion, fill the catchment with a storm first: `std_sfx4lc8_spinup` = 100 mm uniform over 0–12 h (no loss) on all 49 polygons, then 36 h of drainage, springs and the 0.70 m sill on, tide held at −0.35 (`make_spinup.py`). `go_stdenq_save.sh` (go_stdenq.sh + `SAVE_FINAL`) saves the final centroid stage to `stdcase/spring/spinup_final.npy`; `std_sfx4lc8_il0clw5_pi50_spun` (= spring_sill, CL5 west) starts from it at −3 h. CPU smoke test of the save passed.

**Spring batch results (2026-12-14 10:28).** Gauge rms 4–14 h / −3–24 h; marks lin mean/rms: CL5 west 0.27/0.49, −0.093/0.343; + springs, wet start 0.21/0.44, same marks; + 0.70 m sill 0.33/**0.25**, −0.089/0.339; + delayed return (k 24 h) 0.37/0.29, −0.085/0.338. The springs never reach the gauge; the sill gives the 0.70 floor and the 15–22 h recession within ~0.07 m (16 h 1.03 vs 1.10), but adds ~0.2 m at 7–13 h (9.6 h 2.92 vs 2.33). The return lifts 16–24 h too much (24 h 1.28 vs 1.02): drop it. 1–3 h still 0.4 m low (0.72 at 1 h vs 1.12). Spin-up started 10:28.

**Spin-up result (2026-12-14 12:02).** The spin-up gauge drains back to a steady 0.73 m from ~27 h (springs over the sill). `std_sfx4lc8_il0clw5_pi50_spun` against spring_sill (partial wet start), recorded in brackets: 1 h 0.80 / 0.72 (1.12), 3 h 1.10 / 0.93 (1.31), 4.3 h **2.20** / 1.85 (1.73), 7 h 2.09 / 2.05 (1.77), from 9.6 h on identical. Gauge rms 4–14 h 0.39 (0.33), −3–24 h 0.26 (0.25); marks lin −0.088/0.339 (unchanged). A full catchment helps the first 3 h a little but makes the 4 h pulse 0.47 m too high: the early-hours deficit is not antecedent storage. `plot_spun.py` → `spun_gauge.png`.

**Pioneer blockage 40% / 60% queued (2026-12-14 12:22, tmux `pio`, `go_pio.sh`)** on the best set (CL5 west, springs, 0.70 m sill, partial wet start); waiter plots `pio_gauge.png` and scores the marks.

**ARR Data Hub losses for Towradgi** (queried at 150.890 E, −34.379 S; saved as `results_towradgi/arr_datahub_towradgi.txt`). Region Illawarra/Shoalhaven. 2026 NSW losses (rural only): storm IL 30 mm at every AEP; CL 1.0 mm/h at 1%, 1.25 at 2%, 1.65 at 5%, 2.0 at 10%, 2.2 at 20%, 2.75 at 50% (use with 75th-percentile preburst for AEP ≤ 10%). The 2016 values were IL 69 mm, CL 3.9 mm/h. Our fitted CL 5 mm/h (west, no IL) is 5× the 1% rural CL, and the gauge's early rise wants IL near 0, not 30.

**Pioneer blockage result (2026-12-14 13:54)**, best set: 40% / 50% / 60% → 9.6 h 2.78 / 2.92 / 3.11 (2.33), peak 4.24 / 4.28 / 4.34 (4.32), 16 h 0.99 / 1.03 / 1.10 (1.10); gauge rms 4–14 h 0.24 / 0.33 / 0.46, −3–24 h **0.21** / 0.25 / 0.33; marks lin rms 0.342 / 0.339 / 0.336. About 0.15 m at 9.6 h per 10% blockage: removing the 0.45 m overshoot would need ~10% blockage and drop the peak to ~4.0. Blockage alone cannot fix the 9.6 h hump; it is too much water in the 8–10 h window.

**Rain check (2026-12-14, `rain_patterns.py`).** All 49 Hort series start at t = 0 (first rain 0.02–0.10 h; nothing before), so the recorded rise from −1 h (0.72 → 0.93 by 0 h) has no rain behind it in the inputs: rain truncated at t = 0 or the 540 min logger shift is off early in the record (the peak timing supports 540). Near the gauge only ~4 mm falls in 0–1 h. No series is a scaled copy of another; depth falls smoothly west to east (386 → 271 mm). The 8–10 h excess sits in three western timing groups: 100/101/200 (120 ha, x < 304,400) ~100–105 mm in 8–10 h, 103/104/1200/300/400 and 600/800/801/8002 ~66–72 mm, the rest 41–52 mm. Consistent with an orographic burst on the escarpment; no input error found, so the 9.6 h hump stays.

**subJ_best queued (2026-12-14 15:52, tmux `subbest`).** Subgrid on the best standard settings: `tow_subgrid.py` (backup `tow_subgrid_before_toml.py`) gains `--toml` (forcing, structures, boundaries from a stdcase TOML; culverts with TOML `invert_elevations` keep them, so the 0.70 m Pioneer sill survives `--inverts baseline`) and `--wetstart` (volume-matched: each 1 m pixel takes its nearest standard centroid's stage, the water above the 1 m bed summed by owner cell fills that cell's ponds first, the rest goes into its tables; 120 ML in both). Run: `--inverts baseline --stream-fall 0.2 --toml stdcase/std_sfx4lc8_il0clw5_pi40_spring_sill.toml --wetstart spring/wetstart_sill070.npy --start -12 --hours 24`. The smoke test shows a short surge at the gauge (0.60 → 1.30 m within 4 min, back to 0.96 by 30 min) from std lake water the coarse cells cannot hold the same way; it drains in the 12 h warm-up. `plot_subbest.py` → `subbest_gauge.png`; marks by `score_all.py`.

**subJ_best result (2026-12-14 16:21).** Evolve 1,732 s for 36 h (12 h warm-up), against std pi40 2,746 s. Gauge settled by −2 h (0.73). Gauge rms −3–24 h: subJ_best **0.20**, std 0.21, old subJ_rep 0.31; 4–14 h 0.27 / 0.24 / 0.34; peak 4.20 / 4.24 / 4.08 (4.32). subJ_best is higher than std in 1–3 h (0.85, 1.22 vs 0.72, 0.90) and lower at 13 h (1.71 vs 2.00). **Marks unchanged by the forcing:** subJ_best −0.425 / rms 0.578 (11 dry), subJ_rep −0.406 / 0.569, std pi40 −0.083 / 0.361. The subgrid's ~0.35 m low bias at the marks is the model, not the forcing: deep marks (≥ 0.5 m) −0.48 against std −0.20; shallow −0.33 against +0.12.
