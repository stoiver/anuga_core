# Subgrid algorithm: working board

Kept by the `subgrid-coordinator` agent (`.claude/agents/subgrid-coordinator.md`). Short and current. The long
report is `claude/SUBGRID_STATUS.md`; the board as it stood before the prune of 2026-12-07 (bench items 1 to 16,
every Stephen's call, the full log) is `claude/SUBGRID_BOARD_ARCHIVE_2026-12-07.md`. Synthetic bench tests and
the public Towradgi case only: no figures from the two licensed real catchments here (their results are local
only; see the memory notes and the gitignored result folders).

Last updated: 2026-12-09 11:55 AEDT.

## Now

**Direction (Stephen, 2026-12-06, "Let's go with 3").** The paper's claim is narrowed to lowland rivers and
floodplains, where the gain is shown. Steep ground is future work, with Towradgi (public, observed 1998 flood)
as the test bed for the steep-creek conveyance problem. Phase 2 (any fix) needs Stephen's go. No kernel change
is supported by the evidence so far for the lower creek.

**Phase 2 (Stephen's go 2026-12-09; "Try A" the same day): a stream between two steep slopes inside one
subgrid cell.** Bench only: `subgrid_bench/steep_valley.py` (trapezoid valley 600 x 120 m, floor 4 m, sides 0.2,
fall 0.01 to 0.05, 100 m2 cells against a 69,634-cell standard run good to 0.01 m), scored by `steep_compare.py`,
groups by `steep_groups.py`. Tables and notes: gitignored `results_steep/` (`NOTES_2026-12-09.txt`,
`compare_A_*.txt`, `groups.csv`). **Waiting for Stephen: see queue item 1.** No kernel, C or production change
was made; `mixed_flux.c` is untouched.

- **One level a cell reads low by 0.46 to 0.48 of the fall across the cell** (-0.04 to -0.19 m here, the size
  of Towradgi's upper creeks); volume and front time fall with the same group, fall across the cell over depth.
- **The stream fall, once the stream is found, already removes it:** thalweg level within 0.02 m on rows, 45
  degrees and a free mesh at falls 0.01 and 0.02 (0.04 at 0.05), no trend with fall over depth. Left: volume
  0.67 to 0.98 and the first front up to 30% early at fall 0.05; a reading 0.06 to 0.08 m high in a pool (the
  fall is added back there); hillside rain response early (untouched). **Correction:** the -0.02 to -0.035 m
  remainder reported earlier on 2026-12-09 was a fault of the test (on the level floor the routing found no
  stream in the middle, so the fall was only partly applied).
- **Candidate A, two bench forms, both off by default.** (a) `--stream-frame` (`stream_frame.py`: a level
  offset at each edge, blend by the neighbours' levels): 0.003 to 0.01 m nearer and the first front 20 to 50 s
  nearer than the stream fall alone; lake at rest exact; its blend leaks at 45 degrees (+0.02 m in a pool).
  (b) `planar --plane stream` (the variable-tilt cell with its plane along the thalweg): best on steady inflow
  with the thalweg inside the cells (0.000 to -0.010 m, rms 0.004 to 0.02, fronts within 20 s, pools right),
  but over-holds 0.03 m with the thalweg through mesh nodes, does not settle at fall 0.05 on 45 degrees, and
  fails under rain (1 to 3 times the volume).
- **Towradgi with the stream fall from 0.2 ha (subJ; 24% of the subgrid cells against 9%): no change.** Creek
  level against the supplied model, Q1 to Q4, read without the fall: subI -0.068 / -0.099 / -0.160 / -0.249,
  subJ -0.067 / -0.098 / -0.159 / -0.247; with the fall added back -0.060 / -0.078 / -0.140 / -0.218 and
  -0.052 / -0.063 / -0.131 / -0.202 (the 0.01 to 0.02 m is the reading); with the fall added back only outside
  pools -0.065 / -0.087 / -0.150 / -0.227 and -0.064 / -0.084 / -0.147 / -0.221. Why: the thalweg cells already
  had the fall at 5 ha (71 to 96% of those whose stream rises over 0.1 m, all of the rise taken out) and the
  stream rises little inside a cell there (median 0.00 to 0.12 m), so the bench's error is small on these
  creeks. Routing finds one thalweg (no level-floor fault). `stream_fall_threshold.txt`, `fp_reading_sub*.txt`,
  `scores_table_subJ.txt`, `pool_alpha.py` in `results_towradgi/`.
- **Hand check:** the kernel's flux rebuilt by hand to 4 figures; the kernel reads one row of edge beds for both
  sides, so beds cannot differ by side but levels can. Thalweg through mesh nodes over-holds for every cell.

**Towradgi, as it stands** (all in gitignored `subgrid_bench/results_towradgi/`; the upstream case-study folder
`~/anuga_core/validation_tests/case_studies/towradgi/` is read only). Supplied model: 256,688 cells, DE_ader2,
GPU, 6,804 s. Scores: 48 flood marks (modelled peak minus surveyed), Pioneer Rd gauge (recorded peak 4.32 m at
11.25 h, 3.3 m at 10.76 h), area deeper than 0.3 m. Table: `scores_table.txt` (`score_all.py subI`).

| run | cells | wall s | marks mean / mean abs / rms | within 0.3 / 0.5 | dry | gauge peak, h, 3.3 m h | area km2 | stream pts vs supplied |
|---|---|---|---|---|---|---|---|---|
| supplied | 256,688 | 6,804 | -0.160 / 0.309 / 0.366 | 28 / 39 | 1 | 4.09, 11.25, 10.67 | 0.745 | 0 |
| std_x0p5 | 505,112 | 15,785 | -0.170 / 0.319 / 0.389 | 28 / 34 | 1 | 4.16, 11.25, 10.61 | 0.726 | -0.031 |
| std_x3 (others without matched enquiry points: `scores_table.txt`) | 90,386 | 1,596 | -0.105 / 0.278 / 0.327 | 27 / 41 | 1 | 4.09, 11.25, 10.70 | 0.791 | +0.106 |
| std_x3_enq (enquiry points matched) | 90,386 | 1,538 | -0.111 / 0.276 / 0.324 | 27 / 42 | 1 | 4.07, 11.25, 10.69 | 0.792 | +0.093 |
| std_x2_enq | 132,203 | 2,509 | -0.177 / 0.306 / 0.389 | 25 / 37 | 1 | 4.14, 11.25, 10.68 | 0.776 | +0.038 |
| std_x4_enq | 69,308 | 1,091 | -0.085 / 0.265 / 0.338 | 28 / 41 | 0 | 4.09, 11.25, 10.67 | 0.822 | +0.143 |
| std_sf15_enq | 89,959 | 1,137 | +0.052 / 0.314 / 0.416 | 26 / 40 | 1 | 4.25, 11.25, 10.57 | 0.832 | +0.206 |
| std_sf20_enq | 82,199 | 831 | -0.001 / 0.277 / 0.342 | 31 / 39 | 0 | 4.17, 11.25, 10.62 | 0.861 | +0.300 |
| subI (subgrid, run of record) | 18,112 | 1,724 | -0.408 / 0.472 / 0.569 | 17 / 26 | 11 | 4.07, 11.00, 10.58 | 0.581 | -0.141 |
| subJ (subI with the stream fall from 0.2 ha, 2026-12-09) | 18,112 | 1,714 | -0.406 / 0.473 / 0.569 | 16 / 26 | 11 | 4.07, 11.00, 10.59 | 0.588 | |
| subF (finer subgrid) | 25,736 | 1,854 | -0.390 / 0.452 / 0.544 | 18 / 31 | 10 | 4.14 | | |

- **subI is the subgrid run to compare** (the supplied model's culvert inverts, `--inverts baseline`). subA's
  DEM inverts pass far more through some culverts and make local pools 0.4 m low (`section_q.txt`).
- **Supplied model's own error:** converged to 0.01 m at the marks (x0.5); at the stream points it reads 0.03 m
  high for certain and about 0.11 m by extrapolation (linear in cell edge: x4 +0.149 ... x0.5 -0.031).
- **Subgrid channel level against the supplied model** (`floodplain_diag.txt`): lower creek -0.06 (Q1), -0.08
  (Q2), inside that uncertainty; upper creeks -0.14 (Q3), -0.22 m (Q4): the steep-creek problem, future work.
  Creek and floodplain are low together: not bank exchange.
- **Marks:** reading them from downscaled levels changes nothing (it is the existing reading); dry marks taking
  the nearest wet pixel within 10 m recovers 0.08 m (subA -0.422 to -0.344; supplied -0.163)
  (`mark_downscale.txt`). Most of the rest follows the creek: at the 33 marks wet in both, subI is -0.128 m and the creek beside them
  -0.100 m (`floodplain_diag.txt`, subI block).
- **Discharge** (structure logs, `section_q.txt`): at the four main-stem bridges subI's peak flow is within 6% of
  the supplied model's, 4 to 7 min earlier; volume passed +8 to 20% by 6 h, equal by 24 h. Earlier delivery, same
  peak. Discharge from sww centroid momentum on a line is good on the supplied mesh (3%), poor on subgrid cells.
- **Standard runs and the culverts** (`culvert_enquiry.txt`, `culvert_setup_cmp.txt`): the supplied model gives no inverts and its enquiry points land on banks (12 of 22 perched over 1 m; Meadow St, Towradgi, 3.2 m). Each mesh lands them on different ground: on x3 the Meadow St point sat at 18.72 m and the culvert passed 187 of 749 ML. With enquiry points matched to the supplied model's ground (`go_stdenq.sh`, `std_x3_enq`) it passes 744 ML and the scores barely move (table): the artefact was local, and coarsening the standard mesh by 3 still costs almost nothing in the scores here. 2026-12-08: x2, x4, sf15 and sf20 rerun the same way (`*_enq` rows, same meshes byte for byte): marks move by 0.02 m or less, stream points by 0.01, every structure of 20 ML or more within half to twice the supplied volume except Angel St in sf20 (0.32); the graded-mesh conclusion stands (lower creek +0.33 / +0.46 m beside the marks, gauge rms 0.82 / 0.88 against 0.51).

**Bench prototype (`subgrid_bench/mixed_cells.py`, `mixed_flux.c`), parked since 2026-12-06 behind Towradgi.**
Defaults: the variable-tilt cell is the planar cell (`--planar`; 2026-12-04); `--kc-floor 1` with the grouped
pass and `--wall-mirror normal` (2026-12-05); `--tilt-store 2` (2026-12-06). Off by default: `--tilt-sheet`,
`--edge-cap`, `--ditch-slope` (form 5 is the flag's form). After any kernel change: `python mixed_cells.py
--check`, then the bare slope, before a long run.

## Runs in progress

None. GPU free.

## Queue / open items

1. Phase 2, for Stephen: what next for Towradgi's upper creeks, now that the stream-fall threshold is ruled
   out (below). Not explained: 0.15 to 0.25 m low in Q3, Q4 with a thalweg that rises little inside a cell.
   Candidates not yet tested: storage (subI stores 714 ML at the peak against 845), the culvert pools, cell
   size on the upper creeks (subF moved it 0.00 to 0.02 m). Whether to go on with A: bench form (a) gains
   little, form (b) is not robust. Bench: thalweg through mesh nodes over-holds; no bend or confluence yet.
2. Early delivery in subgrid cells (water on higher ground inside a cell reaches its low point at once): would
   need a storage or travel-time term, a design change; does not alter peak flow; not proposed.
3. Not checked: whether subA's 0.4 m pools vanish in subI (inferred from the structure flows only).
4. Bench, parked: planar cell's late jump on the all-wet lake with ditches (84 h); the level-difference term
   along a ditch at low rain; one-level cells linearly unstable at rest at slope 0.01 with ditches; outlet
   corner cells; rotated ditch plane with the ditch direction from the bed. Detail in the archive, queue 1 to 6.
5. Real-terrain tests once the algorithm is settled; results stay local.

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

- 2026-12-01 to 12-03: mixed-cell prototype; planar cells; lake-at-rest faults; variable-tilt cell passes gates.
- 2026-12-04 to 12-06: variable tilt, floor 1, wall mirror, tilt-store 2 made defaults; ditch-slope forms parked.
- 2026-12-06: Towradgi steps 1 to 4 and diagnostics; "Let's go with 3"; phase 1 (first order, x0.5, where the
  deficit grows).
- 2026-12-07: x0.5 confirms the supplied model's convergence; low_froude check; graded meshes lift the step but
  not for free; mark reading, floodplain and cross-section diagnostics (not reading, not exchange, same peak
  flow); board pruned (archive beside it).
- 2026-12-09: phase 2 go and "Try A"; steep-valley bench: one level low by 0.47 of the fall across a cell;
  stream fall within 0.02 m once routed on a real thalweg (first report's remainder was a test fault);
  stream-frame edge offsets gain 0.003 to 0.01 m; stream-plane planar cell best on steady flow, fails in rain.
  Earlier rows (planar fit, `--p1`, `--ditch-slope 5`: no use here) in `results_steep/compare_steps*.txt`. Moved here from Now:
  Towradgi x3 first order reads +0.263 at the stream points with low_froude 0, +0.175 with low_froude 1,
  +0.106 second order; graded standard meshes double the smallest step (0.150 against 0.073 s) but the lower
  creek rises 0.3 to 0.5 m and the gauge rms goes from 0.50 to 0.82 / 0.94 (x4 costs the same and is nearer).
- 2026-12-09: Towradgi subJ (stream fall from 0.2 ha): marks -0.406 against -0.408, creek levels unchanged
  to 0.002 m without the reading; the threshold is not the cause of the upper-creek deficit.
