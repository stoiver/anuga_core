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

**Where subJ_best's mark bias comes from (2026-12-14, `mark_diag.py`, `level_map.py` → `level_map.png`).** Against std pi40 (same forcing):
- At the marks the mean difference is −0.34 m, and almost all of it (−0.33) is the cell's peak level against the std peak surface averaged over the cell; the std surface at the mark sits only +0.01 above its cell average, so the reading point inside the cell is not the issue. Dry marks −0.69 (level −0.49, within-cell +0.20); slope > 0.05 −0.47, flatter −0.22; corr(diff, std surface relief across the cell) −0.58.
- Over all 6,634 std-flooded subgrid cells: −0.42 mean, growing with depth (−0.13 at 0.1–0.3 m to −0.69 above 2 m) and upstream (x < 306,000 −0.7; 306,000–306,800 −0.46; below Pioneer −0.08). Not concentrated at culverts (−0.24 within 30 m of an exchange line, −0.63 beyond 250 m), so not embankments leaking; the map shows it along the upstream channels. Stream fall adds back only 0.02.
- Split: a flat level holding the std volume in each cell sits −0.12 below the std surface (one-level geometry); the other −0.30 is less water: at peak the subgrid cells hold 0.76 of the std volume (0.60–0.65 upstream of x 306,800, 0.90–0.94 below Pioneer). The gauge (same discharge) matches, so the same flow passes the upstream channels shallower: subgrid channel conveyance too high there, or std's too low (lateral flux diffusion costs std ~17% conveyance in narrow channels). The marks favour std.
std_x4_best (best settings on the coarse standard mesh) running 16:32.

**std_x4_best (2026-12-14 16:56)**: best settings on the coarse standard mesh (no STD_MESH). Evolve 1,422 s for 36 h (sfx4lc8 2,746, subJ_best 1,732). Marks lin −0.088 / rms **0.309** (sfx4lc8 0.342; cell 0.340 vs 0.361). Gauge high through the storm: 4.3 h 2.07, 7 h 2.30, 9.6 h 3.04, 13 h 2.44, 20 h 1.97 (sfx4lc8 1.76 / 1.95 / 2.78 / 2.00 / 1.65); rms −3–24 h 0.35 (0.21); pre-storm 0.66 (gauge cell bed 0.49, wet start interpolated onto the coarser mesh). The coarse lower creek is what lc8 refined: x4 is fine for the marks, not for the gauge. `plot_x4best.py` → `x4best_gauge.png`.

**subJ_best_nt (tensor off, 2026-12-14 18:11)**: evolve 1,713 s. Marks −0.463 / rms 0.612 (13 dry) against subJ_best −0.425 / 0.578; gauge rms −3–24 h 0.20, 9.6 h 2.61, 13 h 1.63 (lower than with the tensor). Cell-level deficit against std −0.446 (was −0.418), same depth and upstream pattern. **The tensor is not the cause**: it holds water back slightly; the excess upstream conveyance is in the base scheme.

**What the deficit follows (2026-12-14 evening, `level_map2.py`, existing output, like with like: subJ against the same-era `*_enq` runs)**: subJ cell level minus the std surface averaged over the cell's wet pixels: against std_x4 / x2 / x0p5 / zone1 the mean is about −0.45 / −0.39 / −0.34 / −0.35. A finer reference takes off only about 0.1. What it follows is **the std surface's fall across the subgrid cell** (plane fit over the wet pixels × √area): against x0p5, d = −0.06 − 0.49 × fall (corr −0.80, 6,728 cells); by fall 0–0.1 / 0.1–0.3 / 0.3–0.6 / 0.6–1.2 / >1.2 m: −0.08 / −0.15 / −0.26 / −0.47 / −1.20. By surface slope: under 0.003 −0.07, over 0.03 −0.72. The same law with or without a stream-fall table (−0.44 / −0.51 per m), and strongest off the creek (creek-bank share < 0.05: −0.42 mean, −0.51 per m). This is the bench's one-level law (steep valley: −0.48 of the fall across a cell), i.e. the slope staircase, not channel conveyance. Marks: the 28 in cells with fall under 0.3 m read −0.14 against x0p5; the 12 over 0.6 m read −0.61 (marks 31, 19, 18 at falls of 3.5, 2.2, 1.6 m read −1.3, −2.1, −1.1). My earlier "side-by-side conveyance" reading was wrong.

**Target from here (Stephen, 2026-12-14)**: the subgrid run should match a high-precision standard run on the agreed setup, scored model to model at the 48 marks and on the Pioneer Rd gauge curve. Reference `std_x0p5z1_best`: `zone_mesh.py x0p5z1 1 0.5` (x0p5 resolutions, main creek 4.6–5.6 km at 1 m², 563,850 cells, no angle under 28°, smallest 0.33 m²), the agreed toml, started 19:43 on the GPU. Scoring: `ref_compare.py REF RUN...`. Checked with the 89k run as stand-in reference: std_x4_best −0.02 / rms 0.18, subJ_best −0.34 / 0.49 (11 dry), gauge rms 0.19 / 0.20.

**Reference finished (std_x0p5z1_best, 2026-12-15 04:16)**: evolve 30,741 s (8.5 h), steps about 0.032 s throughout. Against surveyed: marks −0.209 / rms 0.398 (1 dry), gauge peak 4.26 at 11.10 h, 3.3 m at 10.66 h, gauge rms against recorded 0.157 (best of any run). `ref_compare_std_x0p5z1_best.txt`. Against the reference (marks mean / rms, within 0.1, dry; gauge rms):

| run | marks − ref | within 0.1 | dry | gauge rms |
|---|---|---|---|---|
| std 89k (agreed best) | +0.126 / 0.254 | 22 | 2 | 0.170 |
| std_x4_best | +0.105 / 0.226 | 24 | 2 | 0.343 |
| subJ_best | −0.216 / 0.386 | 15 | 11 | 0.138 |
| subJ_best_nt | −0.254 / 0.420 | 13 | 13 | 0.133 |

- The coarse standard meshes sit 0.1 m above the converged run: part of their better fit to the surveyed marks was mesh error.
- subJ_best: lower creek marks 0–7 within −0.04 to −0.11; the gauge is the closest of all runs. The misses are upstream: marks 18, 19 (−1.47, −1.01), 35–39 and 41–46 (−0.35 to −0.73). At the marks the fall law is weaker than over all cells (corr −0.30): fall under 0.3 m −0.16 / 0.26, over 0.6 m −0.40 / 0.63.

**Upstream misses traced (2026-12-15, `upstream_misses.py`, `miss_maps.py` → `miss_map_collins.png`, `miss_map_brooker.png`; `compare_structures.py` now takes `BASE_RUN`)**:
- Against the reference the deficit map of subJ_best is the same as against x0p5: −0.34 mean, −0.07 where the surface slope is under 0.003, −0.71 over 0.03.
- **Brooker St (marks 18, 19; −1.47, −1.01)**: both marks sit in subgrid cells (236 and 130 m2) that span the culvert's outlet drop; the reference surface runs from 22.9 to 25.2 m inside the one cell (fall 1.6 and 2.3 m). The culvert's flow is the same (2.5 against 2.5 m3/s); one level cannot hold that drop. Mesh: the outlet needs small or ordinary cells.
- **Branch 5 creek (marks 35–39, 41–46; −0.35 to −0.73)**: the deficit runs continuously along the creek corridor above and below Collins St (map); the cells hold 0.2–0.45 of the reference's water. At some marks the reference surface over the cell is nearly flat (36: 0.01 m, 41: 0.17, 43: 0.18) yet the cell level is 0.4 low: the low level propagates up the creek as backwater from the steep cells. Collins St culvert passes 1.8 against 6.4 m3/s (head across it 0.35 against 0.79 m: tailwater +0.40, headwater −0.17); Branch 5 N Distributor 5.9 against 0.8.
- **Friction averaging ruled out**: d = −0.062 − 0.476 × fall + 0.013 × log(n arithmetic / n harmonic) over 6,699 cells; at fall under 0.3 m the deficit is −0.08 to −0.16 whatever the contrast or the building share.
- Remaining to explain: the −0.06 to −0.16 at low-fall cells; why branch 5's corridor is low where its own cells are flat.

**Branch 5 bench (2026-12-15; `steep_valley.py --profile compound`, `launch_b5.sh`, `b5_compare.py`, `results_steep/compare_b5.txt`)**: the creek measured from 7 sections between marks 39 and 35: a 16 m channel (n 0.03) 0.3 m deep, banks 1 m, floodplain 40 m each side rising at 0.02 (n 0.15), valley sides 0.25; S0 0.02; inflow steps 5 / 15 / 35 m3/s (normal depth 0.19 / 0.37 / 0.59 m; Branch 5 peak about 35). Reference: fine mesh, 1 m2 within 45 m of the thalweg, 91,384 cells (230 s on the CPU): level across the valley flat to 1 cm, 0.60 m at 35. Coarse cells: free16 (96–255 m2, 439 cells), free22 (235 cells), as Towradgi's branch-5 cells. Run minus reference at 35 m3/s (thalweg / 8 m off / 10 m, volume in the reach):

| solver | free16 | free22 |
|---|---|---|
| one level | −0.13 / −0.11 / −0.10, 0.72 | −0.16 / −0.15 / −0.12, 0.66 |
| stream fall (Towradgi recipe) | −0.02 / −0.09 / −0.09, 0.79 | −0.03 / −0.11 / −0.11, 0.77 |
| fall on the whole floor (`--fall-floor` 0.5 or 2) | +0.10 / +0.08 / +0.12, 1.36 | +0.12 / +0.10 / +0.16, 1.56 |
| mixed (`mixed_rule`) | −0.00 / −0.07 / −0.07, 0.84 | −0.02 / −0.10 / −0.10, 0.78 |
| planar (every cell on its fitted plane) | −0.01 / −0.00 / +0.00, 1.07 | −0.01 / +0.00 / +0.01, 1.07 |

- **The bench reproduces the Towradgi pattern**: with the stream fall the thalweg is right and the banks and floodplain are low (−0.07 to −0.11 at 0.6 m depth, 77–85% of the water). The fall comes out at the stream pixels only; the floodplain in the same cell stands at the cell's one level.
- The whole-floor fall overshoots by as much (as on 2026-12-09). **Planar cells** are within 1 cm out to 10 m, but over-wet the floodplain's edge at 15–20 m (+0.03 to +0.13, partly wet) and cost 31 s against 1 s (6 times the steps, legacy mode).
- **Planar cells, 2026-12-15**: `cross_levels` read a planar cell at its centroid level, flat; it now reads the cell's tilted surface (as `level_points`). Read so, the fitted-plane cell is −0.04 to −0.08 at the thalweg, +0.05 to +0.06 at 20 m, and wets the valley sides at 30–40 m where the reference is dry: its surface is parallel to the ground, which rises across the valley. **`--plane valley`** (every cell planar on a plane falling down the valley only, at the stream's slope, through the cell's fitted ground at the centroid; on a DEM it would be the nearest stream's slope and direction): within ±0.015 m from the thalweg to 20 m on free16 and free22 at all three flows, volume 0.96–1.07, no side wetting, 12,219 steps (stream fall 10,934; fitted plane 18,140). Next: steeper (S0 0.035), rain 100 mm/h, a pool at the foot (`launch_b5b.sh`).
- **Harder cases (`launch_b5b.sh`, `launch_b5c.sh`, `compare_b5s35.txt`, `compare_b5rain.txt`, `compare_b5dam.txt`, `dam_score.py`)**: down-valley planar cells (free16 / free22) against fine references at 35 m3/s, thalweg to 20 m: S0 0.035 within ±0.022 (stream fall −0.10 to −0.14 on the bank); rain 100 mm/h with the inflow within ±0.02, volume 0.92 (the sheet on the sides); lake at rest exact (3e-12 m/s). A tailwater of 6 m is no test here (the set-stage boundary pumps the valley full; the reference never steadies). **Pool held by a 4 m embankment at y 55** (`--dam 4`, 1 h steps; the coarse free mesh needs a breakline on the crest, else the cells straddle it and no pool forms, as Brooker St): flowing reach −0.02, but the pool +0.19 to +0.24 and its head +0.10 to +0.16 (stream fall +0.06 to +0.10). Cause: the cells beside the crest took full tilt from the drop over it (one-sided connection for alpha), so their level at the crest edge is s0 x half a cell low and the weir passes less. **`MIXED_ALPHA_CONNECT=1`** (mixed_cells.py, off by default): for alpha two cells are neighbours only when both full-tilt surfaces stand over the shared edge's lowest bed. Pool +0.06 to +0.10, head +0.01 to +0.06 (equal to stream fall), flowing, steep and rain unchanged to 0.01. The pool residual is shared with stream fall: likely the crest's weir on coarse edges, not traced.
- **Accuracy against cost (2026-12-15; `launch_b5cost.sh`, `b5_cost_score.py`, `results_steep/compare_b5cost.txt`)**:
  - Set-up: the Branch 5 bench against b5_ref (fine mesh, 91,384 cells). Score: the largest |run − ref| of the level from the thalweg to 20 m, at 35 m3/s. CPU, legacy mode, OMP 8.
  - Planar: valley plane, MIXED_ALPHA_CONNECT=1, 512 samples, as timed on Towradgi.
  - Stored runs re-run on HEAD (after the limiter fix) are bit-identical: `b5_fall_free16` and `b5_pvac_free16`.

  | Solver | Cells | Max error, m | Volume | CPU wall, s |
  |---|---|---|---|---|
  | Planar | 128 / 235 / 439 / 4,436 | 0.021 / 0.011 / 0.012 / 0.019 | 0.92–0.97 | 5 / 9 / 18 / 241 |
  | Stream fall | 128 → 9,013 (6 meshes) | 0.123 → 0.037 | 0.75 → 0.91 | 0 → 93 |
  | Standard | 439 → 9,013 (5 meshes) | 0.147 → 0.068 | 1.43 → 1.20, wets the sides | 0 → 6 |

  - **Planar on 235 cells is at the reference's own accuracy (about 1 cm).**
    - Stream fall is 3.4 times worse at 38 times the cells.
    - Standard is 6 times worse at 38 times the cells and still converging slowly. Standard over-holds water (volume 1.2–1.65) and wets the valley sides at 30–40 m where the reference is dry.
  - Cost a cell-step (same mesh, 4,436 cells, CPU): planar 1.45 µs, stream fall 0.22, standard 0.023. That is planar 6.6 times stream fall (Towradgi CPU 6.1, GPU 4.8).
  - On this reach planar wins on cost through far fewer cells, not a cheaper step: 9 s against 6 s for standard on 9,013 cells at 6 times the error.
  - Limits:
    - One steady compound reach on tiny meshes, where wall times are overhead-heavy; the cell-step costs are the portable part.
    - Coarsest planar (128 cells) holds 0.60 of the water at 5 m3/s.
    - At 15 m3/s, `b5c_pv512_free5` is dry at one offset where the reference is wet.
    - Not the Towradgi target (std_x0p5z1_best at the marks and gauge): planar cannot run that set-up yet (structures, ponds, tide, wet start not wired).

- **Towradgi timing (2026-12-15): WITHDRAWN, the mesh was walled off cell by cell.** See "Planar cells on the GPU, 2026-12-15" below for the corrected set-up and numbers.

## Planar cells on the GPU, 2026-12-15

Stephen: "Do the GPU kernel". Done, opt-in: it runs only when a run builds `Mixed_cells` with variable tilt in compute mode unified. Uncommitted.

- **Code.**
  - `anuga/shallow_water/gpu/core_planar.{c,h}` (new):
    - `core_planar_edges` (Mixed_cells.edges_tilt);
    - `core_planar_fluxes` (the parts of mixed_fluxes this configuration uses);
    - `core_planar_storage_update` (Tilt_tables_lean.eta, _conveyance, the operator's _update, tensor_friction).
  - Hooked into `gpu_kernels.c` (Euler step) and `gpu_subgrid.c` (`gpu_subgrid_set_planar`, the storage update, sync, finalize).
  - `sw_domain_gpu_ext.pyx`: `subgrid_set_planar_gpu`, `subgrid_sync_planar_gpu`. `meson.build`: the new source.
  - Bench, `mixed_cells.py`: `_gpu_check`, `_gpu_init`, `gpu_sync`.
  - Bench, `steep_valley.py`: syncs at each yield; no division by zero with `--q 0`.
- **Supported configuration only:**
  - variable tilt, `Tilt_tables_lean` store 2, conveyance floor groups (`--kc-floor` > 0);
  - whole tensor friction with the identity tensor, form paths (with Kd = 0 the 40-step bisection becomes its closed form, to 1e-12);
  - conveyance split by conveyance, draining limiter, either alpha rule;
  - one MPI rank.

  Anything else raises NotImplementedError.
- **Gates (final code).**
  1. **Production unchanged:** test_mode2 passes on the CPU and GPU builds (modes agree to 2e-13 m). test_phase1, test_phase2 and test_tensor_full pass. Fast pytest suite on the CPU build: 3,862 passed, 0 failed.
  2. **Branch 5 free16, 5 then 35 m3/s, against legacy:** the envelope is legacy itself with the inflow perturbed by 1e-11 (0.25 mm mean, 31 mm max in one film cell, cross-section 0.6 mm).

     | Run | Level, mean | Level, max | Cross-section |
     |---|---|---|---|
     | Unified on the CPU | 0.29 mm | 5.8 mm | 0.8 mm |
     | GPU | 0.26 mm | 31 mm | 1.3 mm |

  3. **Dam (`--dam 4`, three one-hour holds):** the GPU equals legacy to the printed digit.
  4. **Still pool at 5 m, an hour on the GPU:** largest speed 1.6e-12 m/s, levels flat to 3e-14 m.
  5. **Towradgi (30 s, no rain, after the call-order fix below).**
     - Production subgrid: GPU = unified on the host = legacy, to 4e-12 m.
     - Planar, unified on the host against legacy: the same 587 steps. Round-off grows smoothly (1e-14 at step 2, 4e-13 at step 13, 1e-9 at step 62) and then spreads through the alpha switching: 0.26 mm mean, 350 cells over 1 mm.
     - Planar, GPU against host: 5 mm mean, 908 cells over 1 mm. Two sources:
       - (a) The draining limiter's donor test (below). It seeds a 1.6 cm jump at step 3 in a pit cell, 17073 (one wet sample in 512).
       - (b) Round-off growing through 0.5 mm films from 5–8 s on.

       With (a) removed by a tolerance, GPU and host agree to 2e-11 for 40 steps (3 s); (b) remains.
- **Bug found and fixed: build-gpu has no header dependencies.** A field removed from `core_planar.h` was not followed by a rebuild of the pyx. The binding wrote the struct with the old layout, and the device read `alpha_connect` as 0. From 10:25 to 10:48 the GPU silently ran the other alpha rule, and the GPU timings of that window were taken with the wrong rule. The bench gates above ran before (09:57) and after (10:49) that window.
- **Towradgi timings.**
  - **Earlier numbers withdrawn.** The first timings (CPU 62 / 32 / 7.2 ms, GPU 3.7 / 14 / 1.8 ms, "planar cells cost no time step", "never tilts") were all wrong. `tow_planar_timing.py` built the mesh from the .sww's per-triangle vertices, so every cell was walled off from its neighbours: no flow between cells, alpha 0 everywhere, mean step 0.181 s. Now the vertices are merged: 9,155 vertices, 54,140 interior edge slots of 54,336.
  - **Set-up:** subJ_best's mesh, 1 m DEM and friction; subJ_best's cell levels at 9 h; rain 60 mm/h; walls; no structures, ponds or tide; all 18,112 cells planar; MIXED_ALPHA_CONNECT=1; 3 min.
  - **The start is violent:** water held by the missing structures drains, and the mean step is 0.035–0.037 s (subJ_best 0.19). About 8,000 cells sit at alpha 0, 2,400 in between and 7,600 at 1 after a minute.

  | Run | ms a step |
  |---|---|
  | Production subgrid, GPU | 1.89 |
  | Production subgrid, CPU (OMP 8) | 5.6 |
  | Planar, 512 samples, GPU | 9.1 |
  | Planar, 512 samples, CPU (legacy, OMP 8) | 35.4 |
  | Planar, 4,096 samples, GPU | 45.8 |

  **Retimed 2026-12-15, 17:00** (`results_towradgi/retime_20261215/`), after the settings fix (tangential upwind now on in every run) and the limiter fix:

  | Run | Steps | ms a step |
  |---|---|---|
  | Production subgrid, GPU | 5,078 | 1.91 |
  | Production subgrid, CPU (legacy, OMP 8) | 5,078 | 5.82 |
  | Planar, 512 samples, GPU | 4,865 | 9.12 |
  | Planar, 512 samples, CPU (legacy, OMP 8) | 4,859 | 35.31 |
  | Planar, 4,096 samples, GPU | 4,857 | 45.31 |

  Within 2–4% of the earlier table, so the earlier ratios stand: on the GPU, planar costs 4.8 times production a step at 512 samples and 24 times at 4,096; the GPU is 3.9 times the CPU for planar and 3.0 times for production.

  Planar's mean step is about 5% longer than production's (0.037 against 0.035 s), so it takes slightly fewer steps. On the GPU planar costs about 4.8 times production a step at 512 samples, and 24 times at 4,096. The kernel profile on the connected mesh is not redone (the old profile was on the walled-off mesh). Sample-major device arrays, an FP32 cube root and teams-per-cell forms gave little or nothing and are not kept. Kept, with answers unchanged: no planar-table conveyance at alpha 0 (its weight is 0), one evaluation at alpha 1, the closed form above.
- **Found and explained: unified ignores flux settings changed after the device interface is built (production, not subgrid).**
  - `set_compute_mode("unified")` builds the device interface at once when the boundaries are already set, and copies `low_froude` into it then. A later `set_low_froude` or `set_tangential_upwind` changes only the Python attribute.
  - `tow_planar_timing.py` set the boundaries first and called `set_tangential_upwind(True)` after `set_compute_mode`. Legacy, whose C struct is built at the first flux, had low_froude 5 (1 | tangential upwind); unified had 1.
  - Symptoms: levels equal after two steps, momentum ±2% with no bias (the tangential term needs a velocity), 2 cm by 30 s.
  - Reproduced on a plain 200 × 100 m ANUGA domain: `set_low_froude(2)` after `set_compute_mode("unified")` leaves momentum 0.16 m2/s off legacy; set before, it agrees exactly.
  - Fixed in the script (set the flux options before `set_compute_mode`). The bench drivers set the boundaries after the flux options, so their interface is built later and they are unaffected. `tow_subgrid.py` (subJ_best) never sets tangential upwind, and its boundaries come later, so it is unaffected too.
  - Legacy had the same gap one step later: its C structure is built at the first flux call, so a setting changed between two evolve calls was missed.
  - **Fixed in ANUGA (2026-12-15, uncommitted):** `Domain._refresh_solver_parameters()` copies the scalar settings again (low_froude, betas, CFL, epsilon, H0, g, minimum height, maximum speed, max and fixed timesteps, velocity extrapolation). It runs at every evolve start and in `set_low_froude` and `set_tangential_upwind`. Unified: new `refresh_scalar_parameters_gpu` in the pyx. Legacy: `update_domain_c_struct`.
  - Test: `test_setting_changed_after_the_c_structure_is_built_takes_effect` (legacy and unified) fails without the fix and passes with it.
  - Checks: fast suite 3,864 passed; the GPU test classes and test_compute_mode passed isolated on the GPU build; test_mode2 passed. Towradgi with the old order (`ORDER=after`): GPU = legacy to 3.6e-12 over 30 s.
  - Worth taking upstream as its own PR.
- **Found: the draining limiter's donor test is discontinuous at zero mass flux (production `core_subgrid_drain_limit`).**
  - An edge with mass flux f0 < 0 takes the cell's phi, otherwise the neighbour's (1 at a boundary), for its mass and momentum flux alike.
  - At a wall the mass flux is zero up to rounding but the momentum flux (the wall's pressure) is large. Planar cell 17073's wall edge: f0 is exactly 0 on the host and -3.5e-15 on the GPU (fused multiply-add). So 1,574 units of x momentum take weight 1 against 0.91.
  - Tested: a slot counts as outflow only when f0 < -1e-12 × the cell's largest |f0|. GPU and host then agree to 2e-11 through step 40.
  - **Fixed in production (2026-12-15):** a slot whose |F0| is at most 1e-12 times the larger of its two cells' largest |F0| is neither outflow nor inflow. It is left out of the outflow total and weighted 1 on both sides. That is symmetric across the edge, so momentum stays conservative; before, an interior edge with F0 exactly 0 took phi_neighbour on one side and phi_k on the other.
  - Checks:
    - Gates (test_mode2 on the CPU and GPU builds, test_phase1, test_phase2, test_tensor_full) and the fast suite (3,865) pass.
    - Production Towradgi, 30 s, legacy: bit-identical to before.
    - Planar, GPU against host: 7e-12 at 0.4 s, 2e-11 at 3 s (was 1.6 cm by step 3). Then 6e-7 at 8 s, and 5 mm mean at 30 s from round-off growth in 0.5 mm films. That is the same at 30 s as before the fix, and of the kind legacy shows against unified on the host (0.26 mm).
- **512 samples against more:**
  - The bench `*_pv8_*` runs were 256 against 2,048 samples (`--samples 32`). They agree within 0.01 m on Branch 5: base, S0 0.035, rain and dam, both meshes.
  - On Towradgi the 3-minute states at 512 and 4,096 differ by about as much as the noise of the violent start, so no answer. A direct check on the tables (level at fixed volumes, alpha 0 and 1) is still to do.
- **MIXED_ALPHA_CONNECT=1 on the old ladder (`launch_ac.sh`):**
  - **Lake cases:** as the default.
  - **Bare slope:** the 0.6 L/s/m case moved slightly (ground depth 17.90 against 18.30 mm; Manning 18.30).
  - **Ditched slope from dry, 0.6 L/s/m:** a different steady state. Mean depth 16.3 against 33.9 mm, ground depth -7.6 against 18.0 mm: the water stays in the ditches and the sheet never forms. Started at 18.3 mm it reaches the default's answer: hysteresis.
  - **Valley against wm_kcf1_ts0_a500:** gauge rms 27/29/46/58/51 against 25/36/39/54/54 mm, so two gauges differ by 7 mm, outside the 5 mm tolerance. Wet area -10.8% against -3.7%.

  So neither rule passes the whole ladder: rule 1 fixes the dam pool but breaks the dry-start ditched sheet. Every GPU gate and timing above used rule 1.
- **Not done for a Towradgi planar run:**
  - structures, ponds (the pond exchange and the planar storage are not combined), tide, wet start;
  - which cells are planar (PLANES=stream: one level off the streams);
  - screening stream slopes (10–90%: 0 to 11%; fitted ground planes up to 166% on the escarpment);
  - the structures read the centroid level, not the tilted surface.

**subJ with stream control lines (2026-12-17, `results_towradgi/ctrl_lines.py`, `tow_subgrid.py --extra-crests`, `go_ctrl.sh`)**: the sills, rims and lips from `stream_controls.py` (Towradgi 5 ha streams) meshed as breaklines on subJ_best's mesh. Kept: inside FineCatchment, ≥ 30 m from structure crest/exchange lines, ≥ 12 m from each other, and 8 m clear of the creek-bank ring and other lines (closer crossings made rosettes down to 0.3 m²): 34 lines (22 sills, 4 rims, 8 lips) of 99 candidates in FineCatchment; mesh 18,288 cells, smallest 14.7 m², no angle under 26.7° (same as base). subJ_best rerun on the current build (subJ_best2) is identical to subJ_best. Against std_x0p5z1_best: marks −0.216 / rms 0.386 → **−0.215 / 0.379** (12 dry vs 11), gauge rms 0.138 → 0.136; evolve 1,782 s vs 1,737. Marks moved only near lines: 35 −0.46 → −0.27, 20 −0.53 → −0.38, 21 +0.21 → +0.02, 37 −0.35 → −0.30, 29 −0.06 → −0.11. The big misses (18, 19, 38, 39) are 140–510 m from any kept line. Structures: median upstream level −0.05, peak flow ratio 0.94, volume ratio 1.01 (subJ_best 1.00). As expected from the fall law: control lines do not touch the one-level staircase deficit.

**Planar cells wired into Towradgi (2026-12-17; Stephen: "yes wire planar cells into the Towradgi model"; `tow_subgrid.py --planar`, `go_planar2.sh`, `go_control.sh`, `planar_map.py`; no ANUGA change)**
- Set-up: every subgrid cell planar (8,126) except the structures' exchange cells and neighbours, their enquiry cells and boundary cells (one level). Planes within 60 m of a 5 ha stream: slope from the drainage distance, direction from the traced stream line (stream_controls_5ha.npz, tangent over +-10 m); else fitted to the ground, slope capped at 0.3. Storage on the real bed (pits in the planar table; ponds kept on one-level cells; the spill-filled bed lost 46.5 ML of pit storage and lifted the gauge 0.4 m). No stream fall on planar cells. Identity tensor (the GPU path's only one), so the baseline is subJ_best_nt. 512 samples a planar cell, MIXED_ALPHA_CONNECT=1. Marks and gauge read from each planar cell's tilted surface every yield (result.npz mark_max, gauge_series gauge_level; ref_compare.py uses them).
- **Bug found and fixed (subP_nt_rowbug):** the mixed kernel pairs subface j with the neighbour's nsub-1-j, so edges must carry rows in order along the edge (edge_rows_breaks). Keeping production's sorted rows (edge_subface_beds) at one-level edges paired lowest with highest: one-level cells at the structures choked (Pioneer Rd inlet 0.97 beside 1.82, Princes Hwy outlet 2 m over its neighbours), gauge rms 0.378. Now every edge takes edge_rows_breaks rows, ordinary cells' flat rows on top.
- **Control subM_nt** (same code path, planar cells only west of 304,500 E, 60 cells) = subJ_best_nt at every mark but 19 (mean −0.235 vs −0.236 without mark 19, gauge rms 0.134 vs 0.133); evolve 2,147 s (subJ_best_nt 1,713).
- **Mark 19 reading:** its pixel lies on the routing cut through the Brooker St embankment (burn), where the model takes no stream fall out, but the old reading (ref_compare from the fall cache) added 1.86 m there. Cell level is 22.1 in every run; the mark is on the road (ground 24.78, ref 25.04). Scores below leave it out.
- **Result against std_x0p5z1_best (marks without 19, mean / rms; within 0.1 from ref_compare; gauge rms; evolve 36 h):** subJ_best_nt −0.236 / 0.392, 13, 0.133, 1,713 s; subM_nt −0.235 / 0.394, 14, 0.134, 2,147 s; **subP_nt −0.175 / 0.335, 25, 0.133, 3,158 s**; std_x4_best +0.111 / 0.226, 24, 0.343, 1,422 s. Planar minus control: 38 +0.78, 39 +0.88, 20 +0.24, 14 +0.22, 25 +0.16, 42 +0.14, 45 +0.13, 22 +0.11, 10 +0.10; worse 21 −0.18, 34 −0.11, 41 −0.11. Still low: 18 (−1.5), 26 (−0.6), 35–37, 41–46 (−0.4 to −0.7).

**Why planar's low marks stay low (2026-12-17, existing output; `results_towradgi/b5_profile_planar.py`, `deficit_map.py`, `b5_building_map.py`, `straddle_check.py`)**
- Within 0.1 m: 25 for subP_nt is ref_compare's exact count (23 was a count of the two-decimal table); mark 19 is outside 0.1 either way.
- Tilt is not it: full tilt (alpha 1) would add at most +0.40 m at a low mark (18), under +0.25 elsewhere, against shortfalls of 0.4-1.5 m. (Alpha at the peak was not saved; `tow_subgrid.py` now saves `mark_alpha`, `mark_cell_level` at each mark's peak, untested.)
- Two kinds. Steep in the cell (18, 26, 42, 46; reference 1-2 m across one cell, the run at its lowest): the Brooker-type outlet drop (2026-12-15), mesh. Reach-wide on Branch 5 (35-37 below Collins St, 41-47 above): along the creek one level, control and planar agree within about 0.1 m (centroid levels, no tilt: compare flat reaches only), 0.2-0.45 m low at 4.48-4.76 km and 0.4-0.65 m at 4.93-5.01 km.
- Below Collins St the reference pool (flat 26.67, 4.61-4.68 km) spills east past the walled pad (a 31-32 m ring in the DEM) and south between buildings; its pass on the 1 m ground is 25.50, so a flowing reach, not a weir. No subgrid cell straddles a barrier there: catchment-wide, 57 cells hold reference water (over 0.1 m) in pieces more than 0.3 m apart, none at a low mark, one 50 m off Branch 5.
- Above Collins St the run has none of the bench's sill fixes: `ctrl_lines.py` dropped the b5dem reach's sills (36 at 5.113 km = the plunge-pool sill, 37 at 4.975 = the lower sill, where the deficit is worst), rim 37 and the drop's lip 65, all on clearance from the base mesh's coarse bank ring (sill 37 runs along it for about 20 m); and `tow_subgrid.py` has no crest raise. On b5dem those (crest lines, crest raise 3, creek planes) took the profile rms 0.18 -> 0.135.
- Possible next experiment (not started; a new mesh to show first): control lines win over the bank ring on Branch 5 (new directory, CLEAR kept, ends trimmed or the ring cut locally), crest raise ported from b5dem, planar run.
