# Subgrid algorithm: working board

Kept by the `subgrid-coordinator` agent (`.claude/agents/subgrid-coordinator.md`). Short and current; the long
report with history is `claude/SUBGRID_STATUS.md`. Synthetic bench tests only.

Last updated: 2026-12-07 22:50 AEDT (latest Towradgi results under "Runs in progress"). Towradgi (public validation case, 1998 flood, observed data; work in gitignored `subgrid_bench/results_towradgi/`, the upstream case-study folder `~/anuga_core/validation_tests/case_studies/towradgi/` is read only): steps 1 to 4 done 2026-12-06 (steps 3 and 4 on the coordinator's call, Option A; Stephen told, may redirect). **Result: negative for subgrid at the flood marks, level with the standard runs at the gauge.**
Step 1, baseline from the existing run `RUN_20261105_200225_..._pr492` (256,688 cells, DE_ader2, unified on the GPU, 27 h simulated in 1 h 53 min): 48 flood marks mean -0.160, mean abs 0.309, rms 0.366 m; Pioneer Rd gauge peak 4.09 m at 11.25 h (recorded 4.32 at 11.25, 15 min records), reaches 3.3 m at 10.67 h (recorded 10.76). DE_ader2 and DE1 runs differ by 0.001 m at the marks: the scheme-to-scheme noise is far below the error against the observations.
Step 2, `results_towradgi/culvert_test.py` (960 cells of 10 m, channel through an embankment): Boyd box + Inlet_operator + rain + set-stage boundary run with the subgrid operator in legacy, unified (CPU build) and unified on the GPU, mass exact to rounding (closed case), culvert 1.76 m3/s against 1.84 on a fine standard mesh. Not in the kernels: riverwalls (must go in as raised edge subface beds).
Step 3, subgrid run `subA` (`results_towradgi/tow_subgrid.py`, production kernels + `subgrid_tables.py` operator, set-up adapted from the Lismore run of record; DE0 first order, unified on the GPU): 18,112 cells (size field 300/600/1500/3000 m2: creek banks / FineCatchment / Catchment / rest; smallest angle 26.7 deg, smallest inradius 1.32 m), 8,349 subgrid cells (FineCatchment, 16.8% of the area), the rest ordinary; tensor ring 6 px, ponds, stream fall 5 ha on the 1 m bed; Manning from the 163 polygons at 1 m (mean of 1/n in a sub-triangle, n capped at 1); breaklines: creek banks, a straight crest line at each of the 16 structures whose embankment stands 0.5 m or more in the bed, and 1 of the 8 wall lines (the other 7, 13 to 42 m long, were lost in the linework clean-up; they are inert, see below); 49 rain polygons, 3 m3/s inlet, 22 Boyd operators (inverts from the 1 m bed along the exchange lines), east stage 0; mass: 10 m3 unaccounted of 2,745,606 put in. Set-up 107 s (41 s with the floods cached), evolve 1,147 s.
Step 4, standard DE_ader2 on the GPU with every mesh resolution of the baseline TOML multiplied by 3 and by 4 (`stdcase/`, `go_std.sh`). Table (`score_all.py subA`, `scores_table.txt`; marks = modelled peak minus surveyed level, 48 marks; gauge on the shared 15 min frames; extent = peak depth over 0.3 m on the 1 m raster, "common" = area wet in both / area wet in either, against the baseline, model to model):

| run | cells | full wall s | marks mean | mean abs | rms | within 0.3 / 0.5 m | gauge peak m | at h | reaches 3.3 m h | gauge rms | area > 0.3 m km2 | common |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recorded | | | | | | | 4.32 | 11.25 | 10.76 | | | |
| baseline pr492 (ader2) | 256,688 | 6,804 | -0.160 | 0.309 | 0.366 | 28 / 39 | 4.09 | 11.25 | 10.67 | 0.31 | 0.745 | 1 |
| standard x3 (ader2) | 90,386 | 1,596 | -0.105 | 0.278 | 0.327 | 27 / 41 | 4.09 | 11.25 | 10.70 | 0.50 | 0.791 | 0.751 |
| standard x4 (ader2) | 69,308 | 1,101 | -0.087 | 0.265 | 0.338 | 29 / 41 | 4.08 | 11.25 | 10.66 | 0.52 | 0.823 | 0.719 |
| subgrid subA (DE0, mixed) | 18,112 | 1,254 | -0.422 | 0.478 | 0.575 | 17 / 26 | 4.03 | 11.00 | 10.59 | 0.32 | 0.571 | 0.695 |
| subgrid subA0 (subA with tensor, ponds, stream fall off) | 18,112 | 1,191 | -0.537 | 0.583 | 0.772 | 17 / 26 | 4.04 | 11.00 | 10.64 | 0.34 | 0.522 | 0.648 |
| subgrid subI (subA, culvert inverts as the baseline used) | 18,112 | 1,724 | -0.408 | 0.472 | 0.569 | 17 / 26 | 4.07 | 11.00 | 10.58 | 0.31 | 0.581 | 0.704 |
| subgrid subF (subI, creek and FineCatchment areas halved) | 25,736 | 1,854 | -0.390 | 0.452 | 0.544 | 18 / 31 | 4.14 | 11.00 | 10.58 | 0.29 | 0.592 | 0.723 |
| subgrid subB (Option B: every cell subgrid, closures off, baseline inverts) | 18,112 | 1,496 | -0.467 | 0.533 | 0.724 | 19 / 25 | 4.03 | 11.00 | 10.51 | 0.44 | 0.566 | 0.685 |

Reading it. The three standard runs differ by under 0.08 m at the marks: the observations cannot tell them apart (their own error is 0.3 m). The subgrid run is 0.26 m lower than the baseline at the marks on average and that the observations do resolve; 12 marks read dry (the mark's ground is above its cell's level). Where: everywhere along the creeks, not only at the marks: in the channel beside each mark the subgrid peak is 0.14 m (below 13 m AHD) to 0.24 m (upper branches) under the baseline, and the peak at the gauge comes 15 min early (60 s samples: 4.08 m at 10.98 h). At the four main bridges, 30 to 100 m up and downstream, the peak levels agree with the baseline within 0.1 to 0.2 m and the embankments hold water back as in the baseline (railway bridge: 6.06 m above, 4.7 m below; baseline 6.15 and 4.9); main-creek structure flows within 5% (railway 200 against 204 m3/s). Why: not the closures. `subA0` (same mesh, tensor, ponds and stream fall off) is lower again (marks mean -0.537), so the closures recover 0.11 m and the rest lies in the base scheme on this mesh (one level a cell on steep creeks, first order, 100 to 500 m2 cells against the baseline's 8 m2): open. Diagnostics 2026-12-06 17:30 to 18:50 (`channel_diff.py`, `compare_structures.py`): subgrid minus baseline peak level in the channel beside the marks, mean: subA -0.21, subI -0.19, subF -0.16, subB -0.21 m. Inverts matched to the baseline (the bed of its cell at each enquiry point, often perched: railway bridge 3.65 against 0.73 m on the 1 m bed) bring the structure volumes to the baseline's (median ratio 1.00, was 1.19) but move the levels 0.02 m: refuted as the cause. Halving the creek cells gains 0.03 to 0.05 m. Option B is no better than the mixed set-up. Reading: of subA's 12 dry marks, 4 sit high in a cell whose channel level is within 0.15 m of the baseline, 8 are in cells whose level is low; letting a dry mark take the nearest cell (within 40 m) whose peak reaches its ground gives subA mean -0.271, mean abs 0.378, 19 / 34 (own cell, no stream fall added: -0.461, 0.517, 17 / 26). Still unexplained: 0.15 to 0.2 m of channel level and the peak 15 min early, in the base scheme at any of these settings. Untested suspects: the level-per-cell staircase on steep creeks with the first order flux; and the standard scheme's own numerical resistance (the coarser standard runs are higher), which would make part of the gap the baseline's. The 8 riverwalls of this model have crest 0.0 m, below the ground along them (0.07 m or more), so they hold nothing back in the baseline either; they act only as breaklines.
Traps found: a breakline crossing another line without a shared vertex makes a rosette of tiny cells (node the linework first); nested interior regions lose their resolution once breaklines cut them (use `size_field_from_regions`); the routing bed for ponds and stream fall needs a cut through each embankment along its culvert, or every creek above a road is a pond to the crest (8 m deep here).
**Direction, Stephen 2026-12-06 ("Let's go with 3"):** the paper's claim is narrowed to lowland rivers and floodplains, where the gain is shown; steep ground is future work, with Towradgi as the cheap, observed test bed for the steep-creek conveyance problem. Phase 1 (diagnose) done 2026-12-06 20:45; phase 2 (a fix) needs the coordinator's go.
Towradgi phase 1 (`channel_std.py`, `creek_profile.py`, `creek_profile_subI.png`, `scores_table.txt`). Peak level minus the baseline at 1,630 stream points (the lowest stream pixel of each subgrid stream cell): standard x4 +0.149, x3 +0.106, x2 +0.048 (132,203 cells, 2,538 s), subgrid subI -0.141 m. (1) First order is not it: standard x3 with DE0 and betas 0 (`std_x3_de0`, 1,345 s; low_froude 0, the subgrid runs use 1) is higher, +0.263 m at the stream points (marks mean +0.002, gauge peak 4.20), so first order in the standard scheme raises levels; the low levels belong to the subgrid cell and flux. (2) The standard scheme falls towards the subgrid levels as it is refined, close to linearly in cell edge (0.12 to 0.15 m per baseline edge length); a straight line to zero edge puts the baseline 0.12 to 0.15 m high, about the subgrid deficit. Not confirmed: the x0.5 run (505,112 cells, smallest inradius 0.22 m, estimate 5.2 h on the GPU) was not run, over the 5 h limit set. (3) The deficit does not follow bed slope (rank correlation -0.06), the stream's fall inside the cell (+0.09) or cell area (-0.02); it grows with distance upstream (-0.28: -0.07 m in the nearest quarter of the cells, -0.23 in the farthest), with wide scatter (10/90% -0.46 / +0.12).

## Now

**Question.** (1) Why is the east channel low below y 200 on the ditch plane at 7.2 mm/h (item 4)? Partly
answered: the ditch stubs in the strip cells make the sawtooth; the corner rise is something else. (2) What gives a
planar cell holding a film beside deep water a wave speed of 100 to 1e6 m/s (item 5)? That, not the plane fit,
is what collapses the valley's time step; a rule for which cells are planar is on hold behind it. Answered
(item 5, the floor). (3) Current: the valley with the ground fit on every cell against the one-level cell at equal
samples (items 6 to 8): with `--tilt-sheet 2` it is level with or a little better than the control at every gauge,
but one river cell beside a film still sets 426 steps under 0.05 s (item 7). No defaults changed on 2026-12-04
after the floor. (4) Item 10: the edge cap on the discharge binds in steady, well-resolved flow and was NOT applied;
work stopped there for Stephen's call. (5) Item 11 (2026-12-05): floor 1 tested through the set; and the ditch
slope's reference was not converged: by the backwater curve it is 34.13 / 67.39 mm, not 31.90 / 67.8, so the
planar cell is 8% low at 0.6 L/s/m whichever floor. (6) Item 12 (2026-12-05): floor 1 is the default; the 8% was
the image of a boundary cell used for its gradients, and with `--wall-mirror normal` (a flag, off) the slope tests
are within 1% of the curve; made the default on 2026-12-05 (item 13). (7) Item 13 (2026-12-05), current: where the
ditch plane's low-rain shortfall is. Located: the ditches that fall free are 19 to 25 mm low because the level
term carries 14 to 35% of their discharge between one-level cells along the ditch; the cell holds no sheet on the
ground; and the reference's own sheet is four times too thin, so the gap of record understates the error.

**Default since 2026-12-05 (Stephen, relayed, "Make wall mirror the default"): `--wall-mirror normal`** in the
four runners and `mixed_cells.WALL_MIRROR`: a boundary cell's image for its gradients lies across the wall's
line. `--wall-mirror point` gives the earlier image (bare slope 17.526). Runs before this need the flag to
repeat only on the slope tests; lake, valley and ditch plane did not move (items 12, 13).

**Default since 2026-12-05 (Stephen, relayed): `--kc-floor 1`** in the four runners and `mixed_cells.KC_FLOOR`,
with the floor's pass over the samples in groups (`tilt_kbins`; `MIXED_KC_SLOW=1` gives the pass sample by
sample). `--kc-floor 0.5` gives the 2026-12-04 default, but its pass is grouped too: slopes and lake as before,
the valley not step for step. `--tilt-sheet` and `--edge-cap` stay 0.

**Default since 2026-12-04 (Stephen): the variable-tilt cell is the planar cell of the bench.** `--planar` (or
kind `planar`) gives it in `sheet_slope.py`, `lake_rest.py`, `ditch_plane.py`; `Mixed_cells(vtilt=None)` turns it
on when the tables are `Tilt_tables`. Ramp 0.1 to 0.5. **To reproduce a planar run made before 2026-12-04 add
`--no-var-tilt`** (runs then named variable tilt had `--var-tilt`, which still works). In `sheet_slope.py` the
default applies only where the cell can be built (`--tensor --tensor-full --standard none`, no blend or pool);
otherwise it prints that the cells are plain planar. **The ramp's upper end must stay below about 0.6:** the
planar steady state asks for 0.62 to 1.17 of the plane's slope, and with 0.2 to 0.8 the slope with ditches at 0.6
L/s/m falls out of full tilt and does not settle (23.22 mm against 31.43). Confirmed with defaults only
(`results_sheet/log_default_check.txt`): kernel check passed; lake 0.001, ditches, shoreline 187.5: 4.2e-7 m/s,
pond 1.130 mm; bare 0.6: 17.53; ditches 0.6: 31.43; `--no-var-tilt` bare 0.6: 17.53, steady 4.50 h as before.
**Cost, alone on the machine** (ditch plane, 7.2 mm/h from dry to 4 h, `results_ditch/log_cost_*.txt`): 5.68 ms
a step against 3.09 (last hour 6.33 against 3.32), 1.84 to 1.9 times; the same number of steps (105,847 and 105,978).

**1. Variable-tilt cell (`Tilt_tables`, `Mixed_cells.edges_tilt`, `tilt_invert` / `tilt_sorted`).**
- *Cell.* Surface = w + alpha x (rise of the cell's plane), alpha in [0, 1], one step behind. Storage and
  conveyance from 2,048 paired samples a cell. alpha 0 is the one-level cell and alpha 1 the planar cell, term
  for term (updates equal to 4e-16). At alpha 1 the conveyance is the planar table's own (with the samples' the
  ditch slope gave 31.28 / 65.61: the table's tensor is a ratio to its grouped conveyance).
- *alpha.* Least-squares gradient, not limited, of the mean level of the water where there is water (wl = w +
  alpha x mean rise of the wet samples), over interior edges; two wet cells are neighbours when either has water
  over the shared edge. Its share s along the plane's slope goes through a ramp, alpha = clip((s - 0.1) / 0.4,
  0, 1) (`--tilt-ramp`, a new tunable). Cross component: the planar cell's limited gradient scaled by alpha.
- *Why not the brief's form (centroid level, limited gradient, cut to [0, |S_0|]); by linearisation, before any
  run.* A dry centroid's level moves with alpha (loop gain 0.23, 1 or more for cells wet at the tip). The limited
  gradient keeps the staircase of pools as a second fixed point at alpha 0 (bare plane 0.6 L/s/m: 1.06 mm). A
  cut at 0 has growing modes on its + side at the shoreline (5e-6 to 3e-4 1/s). A cut at |S_0| is not held by
  the planar steady state, which asks 0.62 to 1.17 of the slope. The ramp puts both end states in flat parts.
- *Step 0 (Jacobians of the step map, scratchpad).* Shoreline cell: d(wet level) / d(mean depth) = 1 / wet
  fraction (1.04 to 1.57), constant from 1e-9 to 1e-4 m, both signs. Lake, 12 cases: eigenvalues equal the
  control's. Sheet at 0.6 / 3.4 L/s/m, bare and with ditches: alpha 1 a fixed point with the planar cell's
  spectrum (largest |mu| - 1: -9.7e-4, -3.9e-3, -3.7e-4, -7.7e-4); states held at alpha 0 to 0.9 all ask
  s >= 0.62, so no second fixed point.
- **The one-level control is itself linearly unstable at rest** at slope 0.01 with ditches: shoreline 180 +2.1e-3
  1/s (three modes; 91% in the momentum across the ditches, shoreline row and the row below), 187.5 +3.8e-5, 195
  stable. This is the control's unsettled 2.1e-2 and 4e-4 m/s; the variable-tilt cell has it as the control does.
- *Gate 1:* `--check` passes (4e-15); storage round trip 5e-16 m.
- *Gate 2, lake, 24 h (speed in the last 10 min, m/s, shorelines 180 / 187.5 / 190 / 195; control in brackets;
  `results_sheet/lake_rest_tilt.jsonl`):* slope 0.001 2.2e-7 / 1.8e-7 / 3.2e-7 / 9e-14 (2.2e-7 / 1.8e-7 / 3.2e-7 /
  1e-14); with ditches 3.9e-7 / 4.2e-7 / 4.9e-7 / 5e-14 (3.9e-7 / 3.8e-7 / 4.4e-7 / 6e-14). Slope 0.01 2.2e-7 /
  2.3e-7 / 5.4e-7 / 4e-13 (2.1e-7 / 2.2e-7 / 5.3e-7 / 2e-13); with ditches **2.1e-2 / 4.1e-4** / 1.7e-6 / 6e-14
  (**2.1e-2 / 4.0e-4** / 1.7e-6 / 4e-14: not at rest in either). Pond within 0.004 mm of the control's. alpha 0
  but in one case (0.001, ditches, 190: 0.25 at the start, then 0). 96 h (0.001, ditches, 195): 8e-14.
- *Gates 3 to 5, slope (`results_sheet/tilt_slope.jsonl`; mean depth mm, planar in brackets):* bare 17.53 / 50.95
  (17.53 / 50.95), from the sheet state 17.53; ditches from dry 31.43 / 66.00 (31.43 / 66.00), from the sheet
  31.43 / 65.98; turned 30 degrees 31.43 / 65.81 (31.43 / 65.81). alpha 1 in all 72 mid cells. From dry, 90% of
  the inflow out after 3.50 / 1.83 h bare (planar 3.42 / 1.83), 6.00 / 2.33 h ditches (6.08 / 2.33), turned 5.83
  / 2.25 (5.92 / 2.25). Budget 5e-11 m3 or less.
- *Gate 6, ditch plane (`tilt50`, `tilt50_72` against `planar50brk_paths_split`, `_split_72`; the flag only
  differs).* Water held, band y 500 to 900, x 100 to 200 (mm) and whole plane (m3): 1.8 mm/h 4.662 and 7,730
  (planar 4.401 and 7,486; reference 5.455 and 8,186); 3.6 mm/h 9.620 and 13,285 (9.270 and 13,107; 9.786 and
  13,243): nearer the reference than the planar cell. alpha 0 in 2,433 and 2,254 of 2,523 planar cells: with
  the water in the ditches the cells are one-level cells. 5.9 ms a step against 3.3. 7.2 mm/h, steady after
  37.33 h (planar 38.5): **mixed, no gain at the corner.** East strip against the reference at y 15 / 37.5 /
  62.5 / 87.5 / 112.5 / 162.5: -6.8 / -10.8 / -9.8 / -8.0 / -4.3 / -3.3% (planar -5.2 / -6.2 / -4.3 / -4.9 /
  -4.7 / -7.0), within 1.1% for y 212 to 412 in both. Strip level above the reference channel 28.6 / 16.8 /
  10.1 / 4.2 mm (planar 28.4 / 16.2 / 10.7 / 7.4). Held 35,133 m3, +3.1% on the reference's 34,063 (planar
  36,067, +5.9%). East 1.570 and south 0.428 m3/s (planar 1.532 and 0.466). Ground to strip, y 25 to 50: 0.163
  m3/s (planar 0.138, reference 0.107); y 100 to 200: -0.169 (-0.137, -0.088). alpha 0 in 1,141, 1 in 1,282 of
  2,523 cells. (12.8 ms a step there was with other runs on the machine; the cost is in the paragraph above.)
- *Ramp sensitivity (`results_sheet/tilt_ramp_slope.jsonl`, the ramp only differs).* 0.05 to 0.3: the eight
  slope cases equal the default's (17.53 / 50.95, 31.43 / 66.00, 31.43 / 65.98 from the sheet). **0.2 to 0.8
  fails:** ditches at 0.6 L/s/m not steady in 24 h, 23.22 mm from dry and 24.85 from the sheet (31.43), alpha
  down to 0 in the mid plane; bare 17.61 / 51.02 with alpha 0.82 to 1; ditches at 3.4 unchanged. As the
  linearisation said: the planar steady state asks 0.62 to 1.17 of the slope, so the ramp's upper end must lie
  below about 0.6; 0.5 has a margin of 0.12. Lake with both ramps (`lake_rest_tilt_ramp.jsonl`): all 32
  cases at 24 h equal the default's and the control's (speeds and pond levels to the figures shown; alpha 0 in
  the last 10 min everywhere; largest alpha in a run 0.61 with 0.05 to 0.3, 0.25 default, 0.004 with 0.2 to
  0.8). One difference: slope 0.01 with ditches, shoreline 180, where the control itself is unstable, 1.5e-2
  with 0.05 to 0.3 against 2.1e-2. 96 h case (0.001, ditches, 195): 8e-14 m/s with both ramps, as the default.
- *The lake test's start state is not the discrete rest state, for the control too.* Fall of the pond 0.069 to
  2.59 mm (control the same within 0.004 mm), early speeds 3e-3 to 0.23 m/s (control within 7%), 2.4 to 90 m3
  into cells that started dry (control within 0.3%): a property of the test's start, not of the cell.

**2. Thin layer calculation (Stelling 2022, Computers & Fluids 247:105645, eqs 17 to 21) on one-level cells:
fails the bare plane.** Stephen's queue of 2026-12-03. `--thin-layer`, default off (`Mixed_cells(thin=...)`).
- *Not tried before in this form* (the P1 trial of 2026-11-12 kept subface depths from the flat level).
- *Translation.* Storage and level untouched. At an edge where the lower of the two levels is at or below the
  edge's lowest bed, the higher side's wet section is cut to min(A_H, A_T): its subface depths, and its levels
  above the bed, scaled by A_T / A_H; the lower side reads its own (zero). h_T = (volume above that edge's lowest
  bed) / area, so a ditch in the cell is not spread into the film (`--thin-plain`: V / area as in the paper;
  the same on bare ground). Friction of a cut cell: Manning at h_T (`--thin-no-friction` leaves it).
- *Bare plane, mean depth mm (Manning 18.30 / 51.82, planar 17.53 / 50.95; the flag only differs):* 0.6 L/s/m
  one level 1.13, thin layer **3.88**; 3.4 L/s/m 12.20 and **12.23** (the steps are drowned, the lower level
  stands above the edge's lowest bed, the switch is off). The thin friction changes neither figure.
- *Why.* One mid cell at 0.6 L/s/m, one level: its edges pass 0.600 L/s/m, its own discharge is 0.011 to 0.018:
  97% of the flow is the level-difference term of the edge flux, (wave speed) x (depth jump) / 2. The thin layer
  cuts the jump from the pooled depth (7.9 mm) to h_T: reduced, not removed. The cut cell then holds h_T = 5.16
  mm and its edge passes 0.599, of which sqrt(g h_T) h_T / 2 = 0.581, a weir law; its own discharge is 0.037.
  The triangles between hold 2.60 mm (downhill edges drowned, never cut). In the paper the face flux is u A
  with u from a momentum equation driven by the level difference between cells; here that difference goes into
  the mass flux directly. Removing the term needs a face flux u A_T and gravity from the neighbours' levels in
  the cell's momentum: a tilt from the neighbours with a switch on the tailwater, the planar family again.
- *Cell size, 0.6 L/s/m, rows 6.25 / 12.5 / 25 / 50 m:* one level 6.08 / 2.13 / 1.13 / 0.65; thin layer 6.08
  (never cut) / 3.93 (not steady in 24 h) / 3.88 / 3.40.
- *For the record.* Lake, 16 cases and 96 h: equal to the control (`results_sheet/lake_rest_thin.jsonl`). Slope
  with ditches (one level 16.27 / 21.03, planar 31.43 / 66.00): V / area 16.27 / 21.03, never cut; h_T above the
  edge's lowest bed without the thin friction 18.78 / 27.46; with it 26.40 at 3.4 and no result at 0.6 in the time allowed.
  Wetting front and ditch plane not run.
- *Independent review (a second agent, given the code and data, not the conclusion):* took the same cell apart
  with the same result (level-difference term 94% of the discharge without the flag, 97% with it); found the
  thin friction used the depth after the step over h_T from before it (time step collapse at 3.4 L/s/m; fixed,
  12.23 with it). Its own trial in a private copy (cut edges pass the cell's discharge upwind with no
  level-difference term, gravity from the neighbours' levels): at 0.2 L/s/m the cells with a flat downhill
  edge hold 9.41 to 9.43 mm (Manning 9.47), the triangles between 3.25; at 0.6 not steady in 24 h, since the
  paper's switch turns off below Manning's depth (16.7 against 18.3 mm). Not rerun by the coordinator.

**3. One-level control's unsettled lake (ditches, slope 0.01):** see the instability above; mapped on 2026-12-03
(log), 170 times smaller with equal subfaces. Not fixed.

**4. Corner breakdown, ditch plane 7.2 mm/h (2026-12-04; `results_ditch/corner_analysis/`: `replay.py` puts a saved state
back through `ditch_plane.HOOK` and takes edges apart with `hand2.py`; kernel flux = saved flux to 5e-9 and hand
= kernel to 6e-4 on every strip edge).**
- *Which edges.* The bank edges on x = 995 between strip cells and ground cells. Strip to ground, y 65 to 215:
  reference 0.115 m3/s, planar 0.138, variable tilt 0.192. Ground to strip, y 5 to 65: reference 0.251, planar
  0.286, variable tilt 0.318. The excess leaving above y 65 is the east channel's deficit (variable tilt 0.077
  against 0.080 missing at y 62; planar 0.054 in y 165 to 215 against 0.064 missing at y 162).
- *Which term.* The level-difference term of the edge flux. Variable tilt: the discharge part is the
  reference's within 3% (0.113 out, 0.243 in) and the level term is the whole excess (0.079 out, 0.074 in).
  Planar: level term 0.045 out and 0.067 in, discharge part 0.094 and 0.218. Same term in both, larger with
  variable tilt (its ground cells beside the strip are level cells or change alpha from cell to cell: 0, 1, 0.87).
  Worst edges: y 165 to 174 (0.023 / 0.036 against the reference's 0.002; strip 12 mm above the ground cell),
  174 to 182 (planar 0.042, through the ditch mouth), 98 to 106 (0.032 / 0.045 against 0.016).
- *Why there.* The strip cell that holds a ditch mouth, and the bank triangle south of it, stand above the
  reference channel: +21 / +17 mm at y 175, +8.5 at 150, +8.7 at 125, +21 at 50 (planar / tilt at 175), a
  sawtooth the reference does not have (its channel is smooth to 1 mm). Those cells hold 430 to 490 mm mean depth
  against 380 (the ditch's water) and carry the channel's discharge at a lower cell velocity q / h (0.50 to
  0.64 m/s against 0.78); (0.78^2 - u^2) / 2g gives 18, 18, 10, 11 mm for the four: velocity head recovered
  where the channel's momentum is shared with the ditch's still water. **Hypothesis, not tested** (two 15.5 m
  cells do not fit: 14 and 10 mm predicted, 1 to 3 seen).
- **Tested, plain planar (`nostub_planar_72`, `--ditch-stop-bank`, a diagnostic flag: ditches end at x = 995;
  steady 38.83 h; the default's run `nostub_tilt_72` not finished). The hypothesis holds for the sawtooth and
  not for the corner.** Strip cell above the reference channel, mm, with stub / without: y 175 +21.5 / +1.3; 150
  +8.5 / +1.1; 125 +8.7 / +3.1; 50 +20.9 / +12.7; the bank cell at 165 to 174 +21.2 / +3.5. The two 15.5 m
  cells keep their rise: y 75 +9.6 / +7.5, y 100 +5.5 / +5.4 (so theirs is not the stub). Bank edges at the
  old worst places now at the reference: 165 to 174 0.023 to 0.0005 (ref 0.002), 174 to 182 0.042 to 0.009
  (0.010). But strip to ground over y 65 to 215 is no smaller: 0.149 (discharge 0.108 + level term 0.040)
  against 0.138 (0.094 + 0.045), reference 0.115; the excess is now the discharge part through the ditch mouths
  at y 75 (0.024 against 0.001), 100 (0.027 / 0.016), 125 (0.037 / 0.027), 200 (0.013 / 0.001). Ground to strip, y
  5 to 65: 0.257 (0.203 + 0.053) against 0.286, reference 0.251. East strip against the reference from the
  outlet up: -1.8 / -0.2 / +2.7 / +4.4 / +5.8 / +5.5 % (with stub -5.2 / -6.2 / -4.3 / -4.9 / -4.7 / -7.0): the
  deficit is gone and a surplus of 5% shows, which comes from the top of the plane (ground to strip, y 800 to
  1000: 0.418 against the reference's 0.370 in every run, hidden before by the deficits). Strip level above
  the reference, y 5-25 / 25-50 / 50-75 / 75-100: 26.1 / 14.1 / 9.4 / 6.8 mm (28.4 / 16.2 / 10.7 / 7.4): the
  corner rise is not the stub. Held 34,630 m3 (36,067; reference 34,063); east 1.544, south 0.454.
- **Same test, default cell (`nostub_tilt_72`, steady 32.92 h; against `tilt50_72`): the same answer, and the
  default's larger exchange on the bank is not the stub.** Strip cell above the reference channel, mm, with /
  without: y 175 +17.5 / -6.1; 150 +2.0 / -8.6; 125 +1.1 / -5.1; 50 +20.6 / +13.3; bank cell at 165 to 174 +15.9 /
  -5.4; the 15.5 m cells y 75 +7.9 / +6.0, y 100 -0.3 / +0.1. Strip to ground, y 65 to 215: 0.194 (discharge 0.117 +
  level term 0.077) against 0.192 (0.113 + 0.079), reference 0.115: unchanged, and the level term is still 0.077
  where plain planar has 0.040. Ground to strip, y 5 to 65: 0.286 (0.226 + 0.059) against 0.318, reference 0.251.
  East strip from the outlet up: -3.5 / -4.5 / -2.5 / +1.3 / +5.0 / +9.9 % (with stub -6.8 / -10.8 / -9.8 / -8.0 /
  -4.3 / -3.3). Strip level 26.5 / 14.9 / 9.0 / 3.8 mm (28.6 / 16.8 / 10.1 / 4.2). Held 33,606 m3 (35,133;
  reference 34,063); east 1.585, south 0.413.
- *Corner.* The strip stands 23 to 30 mm above the reference for y under 30 in both runs (drawdown to the
  outlet not resolved, the `--wide-corner` lead); the drop from ground to channel there is real (reference 11
  to 26 mm) and smaller in the model (7 to 10).
- *Along the channel* the level term is 1 to 2% of an edge's flux (up to 11% at the sawtooth): not the cause.
- *Found on the way:* a state put back does not reproduce the saved edge fluxes on the plane at once (omega and
  alpha are one step behind and start from 0); after one step they agree and drift by 0.003 a step. The strip
  edges agree from the first call.

**5. River valley with a flood plain in the prototype kernel (2026-12-04).** `valley_mixed.py` (new) runs the
synthetic valley of `terrain.py` with `run_phase0.py`'s hydrograph (5 to 60 m3/s, 5.5 h) through `Mixed_cells`:
500 m2 mesh, 3,082 cells, smallest angle 28.4 degrees, none under 20 (`results_valley/mesh_area500.png`); tables
from the analytic bed, 32 samples, 8 subfaces at breaks, identity tensor (no special direction), low Froude 1 and
tangential upwind. Reference `results/band025TU.npz` (standard ANUGA, 569,004 cells). `python
results_valley/compare_valley.py <runs>`; chain `results_valley/go_valley.sh`.
- **Every cell planar fails.** Variable tilt (`vt_all_a500`): base flow as the one-level cell for half an hour,
  then the time step collapses (3e-7 s, exception before 1 h). Plain planar (`planar_all_a500`): 0.24 of 5 m3/s
  out after 20 min, gauge hydrographs 0.4 to 0.6 m rms from the reference, 148,804 steps. `fit_planes` in a cell
  that holds the channel puts the plane through bank and bed: slope 0.126 (median, channel over half the cell)
  against 0.004 on the plain, 1.3 m below the plain. The bench has no rule for which cells may be planar.
- **Planar only where the cell holds no channel** (`--planar-cells plain`: 2,781 planar, 301 one level):

  | run | gauge peaks less ref, mm (x 250 to 1750) | peak time, min | peak outflow | plain volume peak, m3 | steps | ms a step |
  |---|---|---|---|---|---|---|
  | `level_a500` (one level) | -6 / 18 / -26 / -18 / -60 | 0 / -2 / -1 / -3 / -4 | +1.2%, -4 min | 37,815 | 49,941 | 1.35 |
  | `vt_plain_a500` (default) | -5 / 19 / -25 / -20 / -63 | 0 / -2 / 0 / -2 / -3 | +0.8%, -3 min | 38,363 | 50,299 | 4.33 |
  | `planar_plain_a500` (`--no-var-tilt`) | 5 / 27 / -21 / -33 / -74 | 1 / 0 / 2 / 0 / -1 | -0.3%, -1 min | 39,585 | 50,049 | 3.02 |
  | `coarse500_sub8EKLCtu` (production path) | 2 / -6 / -33 / -36 / -67 | 1 / 0 / 1 / -1 / -2 | +0.3%, -2 min | | 55,178 | |

  Variable tilt does no harm there: within 3 mm and 1 minute of the one-level cell at every gauge, flood plain
  points within 3 mm, budget 2.5e-7 m3. Plain planar holds water on the plain at the end (wet area 358,645 m2
  against 19,020 and 31,317) and wets 10 of the 12 plain points where the reference wets 5.
- *alpha:* 0 in every channel cell throughout; on the plain 146 cells above 0 at the inflow peak (26 at 1), 439 at
  4 h (196 at 1), 108 at the end: the plain draining down its 1:250 slope. Mean change a step 0.017.
- **Small steps and the collapse are one defect, and it is not the plane fit (2026-12-04, `--dt-probe`,
  `results_valley/probe_table.py <run>`).** Every small step is the operator's cap answering a wave speed from the
  edge kernel of 100 to 1e4 m/s (collapse: to 2.5e6) in a planar cell that holds a film (mean depth 0.001 to 20 mm,
  cell q / h under 14 m/s). `probe_vt_plain`: 41 steps under 0.05 s in 17 cells, all plain cells 30 to 100 m from
  the channel, at the flood's wetting and drying front (wet fraction 0.003 to 0.7); the largest q of the cell and
  its neighbours over the wave speed is 2e-7 to 4e-5 m, a subface depth just over the dry threshold. `probe_vt_all`:
  378 steps in 17 cells before the exception, all cells that hold a corner of the bank beside the river (centroid
  15 to 20 m from the centreline, wet fraction 0.01, alpha switching 1 to 0), four of them with 357 of the steps;
  the same thing made permanent, because the river is always beside the film.
- **Cause, checked on single subfaces (kernel print `MIXED_PROBE_CELL` / `MIXED_PROBE_SPEED`, logs
  `results_valley/log_edge_vt_*.txt`; `results_valley/kc_check.py`). Not q over the side's own depth: that guess
  is refuted.** The side has no water above its plane (dref 0), so the kernel shares q by conveyance: subface
  discharge q x neff hL^(2/3) / (n hle^(2/3)), neff = hle^(5/3) / (cell conveyance). The cell conveyance at alpha 1
  is the planar table P's (32 samples), and P's lowest sample is above the water: cell 2837 P.zmin 5.817 against
  5.566 for the lowest of the 2,048 storage samples, water at 5.58 to 5.80; cell 1 8.862 against 8.768. P's
  conveyance is 0 there (the samples give 6e-4 to 3e-2 at the neighbouring states), neff comes out 0.7 to 50
  where 0.002 is consistent, the share is 300 to 1e5 and the velocity is the cell's times that. Example, cell
  2837 edge to river cell 2617, subface 0: depth on the subface 0.24 m, cell mean depth 3.8 mm, q 0.002 m2/s,
  subface q 30 m2/s, wave speed 7,703 m/s. Cell 1, edge to 195, subface 5: 1.8 mm on the subface, cell 0.057 mm,
  q 3.9e-6, subface q 0.70, wave speed 10,721 m/s. The gap is the variable-tilt cell's alone: the plain planar
  cell and the one-level cell take storage and conveyance from the same table (32 samples here) and their edge
  rows are raised to that table's lowest bed; `planar_all_a500` never collapsed (smallest step 0.029 s), its
  failure is the plane through bank and bed.
- **Fix, the default since 2026-12-04 (Stephen, relayed): `--kc-floor 0.5` in all four runners (0 turns it off;
  recorded in the summaries and printed; it began as the environment variable `MIXED_KC_FLOOR`):** the
  planar table's conveyance in a variable-tilt cell is never less than half the conveyance of the cell's own
  storage samples at the same state (computed at alpha 1 too, a second pass over the sorted samples). Half, not
  equal, so that it does nothing where the table has water (the two differ by 0.5% there, and the samples' own
  at alpha 1 gave 31.28 / 65.61 on the ditch slope against 31.43 / 66.00). Mass flux form, volume and lake at
  rest are not touched (budget 2.5e-7 and 5.7e-7 m3 of 495,000). **Confirmed:**
  - `kcf_vt_plain_a500` against `vt_plain_a500`: smallest step 0.147 s (was 2.5e-4), no step under 0.05 s, 49,968
    steps; gauges within 0.9 mm throughout, peaks and times the same; floor active in 1.2% of cell-steps.
  - `kcf_vt_all_a500` (every cell planar): no collapse, 5.5 h done, smallest step 0.039 s. **But it is not good:**
    gauge peaks -18 / -11 / -34 / -72 / -33 mm from the reference, hydrographs 70 to 237 mm rms (one level: 10 to
    56), 118,409 steps (2.4 times), 6.68 ms a step; alpha above 0 at some time in 94 of the 178 centreline cells
    (35 reach 1). Plain planar every cell (`planar_all_a500`, no change, the floor does not apply): 382 to 627 mm
    rms. So a rule for which cells are planar is still needed; the collapse was a separate defect.
  - Regression set with the floor (`results_sheet/log_kcfloor.txt`): kernel check passed; lake 0.001, ditches,
    shoreline 187.5: 4.235e-7 m/s, pond 1.1300 mm (same); bare 0.6 / 3.4: 17.53 / 50.95 (same; 90% out at 3.50 /
    1.83 h, same); ditches 0.6 / 3.4: 31.43 / 66.00 (same; 6.00 / 2.33 h, same). Ditch plane 1.8 / 3.6 mm/h
    (`kcf_tilt50` against `tilt50`): the same 720,541 steps, steady at 12.0 and 16.58 h, east 0.98195, south
    0.01336, held 13,285.095 against 13,285.093 m3. Cost: 5,493 s against 4,219 (another run beside it).
- *Default check and cost (`results_sheet/log_floor_default.txt`, `log_floor_cost2.txt`).* Defaults only: kernel
  check passed; ditches 0.6 / 3.4: 31.43 / 66.00; valley planar off the channel smallest step 0.1475 s, 49,968
  steps; every cell planar 118,409 steps, as `kcf_vt_all_a500`. Cost alone on the machine, floor 0.5 against 0:
  ditch plane 7.2 mm/h to 2 h 271 s against 265 (the same 49,549 steps), valley 4.48 against 4.34 ms a step. The
  first form (the samples' conveyance of every cell at alpha 1, every step) cost 420 s against 265 on the ditch
  plane; it is now computed only where the floor could bind (the samples' conveyance is at most mean depth x
  deepest depth^(2/3) / smallest n). **Trap found on the way:** "the planar table is wet throughout" is not a
  safe test for leaving the floor out: a plain cell with a corner in the channel has the table wet and a quarter
  of the samples' conveyance (cell 489: 0.0215 against 0.0835), and with that test the every-cell-planar valley
  changed (outflow at 3 h 45.0 against 49.1 m3/s). So the floor does act in cells whose table has water where
  the cell holds a deep corner; the regression set has no such cell.
- **Guard, `MIXED_NEFF_GUARD=1` (neff no more than the largest Manning n in the cell, which any consistent table
  obeys by Jensen):** with the floor on it binds in 317,287 of 366.8 million cell-steps of the all-planar valley
  (0.09%), by at most 1.5 times, which is the floor's own factor of a half; results the same (rms 72 to 236 mm);
  planar off the channel 77,147 of 154 million (0.05%), 1.47 times, smallest step 0.147 s as without it.
  Recommend leaving it off.
- **No test on the plane fit separates the cells (table: `results_valley/indicators_all.py`).** Share of a cell's
  bed over 0.1 m off its plane: ditch cells that must stay planar 0.02 to 0.21 (ditch plane; sheet slope and lake
  0.03); valley plain cells 0 to 0.22; valley cells that hold the channel 0 to 0.93, 118 of 301 under 0.2; the
  four cells that set most of the collapse 0.08 to 0.14. `--planar-cells fit --fit-share 0.25` (176 one level):
  collapse as before (`vt_fit25_a500`, exception before 1 h, 7,603 small steps, three quarters of them in cells
  the rule keeps planar). `--fit-share 0.02` (296 one level, would also take every ditch cell): crawls from 1.9 h
  (`vt_fit02_a500`, 30,263 small steps by 2.49 h, stopped); cells with share 0.000 set them. The hand-chosen set
  works because no planar cell touches the river until the plain floods. The rule is not implemented in the other
  runners and its regression set was not run.
- *Flags.* Cost 3.2 times the one-level cell here. Wet area is not measured the same way for the three kinds; do not compare it.

**6. Which cells are planar: diagnosis and the ground fit (2026-12-04).**
- *Why alpha rises in centreline cells, every cell planar (`results_valley/alpha_why.py`, `alpha_why_table.py
  why_vt_all3`).* Of 178 centreline cells the plane (least absolute deviation, all samples) is flat in 20 (slope
  under 0.01: the channel bed or the plain), through bank and bed in 138 (over 0.05). **Base flow to the peak (to
  4 h): 8 to 18 cells above 0, and 7 of 8 (14 of 18) are the flat ones**: the river's own fall along the valley
  (gradient about 0.001) is 0.4 to 1.0 of that plane's slope (cell 179: slope 0.0020, s 0.57; 683: 0.0016, 0.82;
  949: 0.0016, 0.87). The neighbour count plays no part (same s with one-sided neighbours left out); the cells
  through bank and bed have s 0.0001 to 0.05 and stay at 0. **Recession (4.5 h on): 61 to 63 above 0 (20 to 22
  at 1), 54 to 55 of them through a one-sided neighbour** ("either has water over the shared edge"): a plain cell
  left with a film at alpha 1, its water 0.35 to 1.2 m above the river's, counts as a neighbour and gives s of 2
  to 9 (cell 102: s 5.2, neighbour 123 with 0.3 mm of water 856 mm higher; 178: s 9.4, 1,191 mm). With those
  left out 15 or 16 would be above 0.1. The damage then is the steep planes: cell 210 (slope 0.093) at alpha 1
  stands 0.49 m above the river cell beside it. Stage at the gauges: 17 to 70 mm low to 4 h, then 0.19 to 0.82 m
  high at 5.5 h; 13,683 m3 held at the end against 3,346.
- *Ground fit (`mixed_cells.fit_planes_ground`; table `results_valley/ground_fit_table.py`).* From the cell's own
  samples: start at the plane of all samples, leave out the samples more than 0.1 m below the plane, fit again,
  repeat until the set kept is steady. The least-absolute-deviation fit alone is not enough: it finds a plane
  only where one sheet holds over half the cell; in a cell that is a third plain, a third bank and a third bed
  it goes through bank and bed (median slope 0.10 where the channel takes a quarter to a half of the cell; the
  ground fit gives 0.0042 there). The storage still counts every sample. Rule tried: planar when at least 0.5 of
  the samples are kept and the slope is at most 0.05, else one level. Classes: ditch cells kept 0.79 to 0.99,
  slope 0.001, plane moved by 0.03 mm at most; valley plain kept 0.73 to 1 (0.55 on the 2000 m2 mesh), slope at
  most 0.024; cells mostly channel kept 0.03 to 0.5 and slope 0.11 to 0.27. Valley 500 m2: 107 one level (1 off
  the centreline), 72 centreline cells planar. Ditch plane: all 2,523 ground cells planar; 314 of the 475 strip
  cells would be too (not done: the strip keeps its own treatment).
- **Valley gate, `vt_ground_a500` (the rule on every cell): not met as written.** rms 26 / 39 / 41 / 61 / 52 mm
  (one level, 32 samples: 10 / 25 / 23 / 42 / 56); peaks -17 / -12 / -36 / -72 / -14 (-6 / 18 / -26 / -18 / -60);
  13 steps under 0.05 s (smallest 0.0447, cells 2325 and 738, films beside the river); 115,333 steps against
  49,941; held at the end 3,168 m3. Every cell planar with the old fit was 70 to 237 mm rms.
- **But the one-level control with the same 2,048 samples (`level_a500_s2048`) is no better: rms 30 / 31 / 52 /
  64 / 60, peaks -19 / -12 / -36 / -42 / -47,** base flow 29 to 51 mm low as in the ground-fit run (28 to 51);
  54,808 steps, smallest 0.106 s. The 32-sample run's small error is partly its coarse tables. Like for like the
  ground fit differs at gauge 4 (peak -72 against -42), in the 13 small steps and in twice the steps.
- *Regression with `--ground-fit` (the plane only; `results_sheet/log_ground.txt`, `ground_tilt50`): nothing
  moved.* Kernel check passed; lake 4.235e-7 m/s, pond 1.1300 mm; bare 0.6 / 3.4: 17.53 / 50.95; ditches 0.6 /
  3.4: 31.43 / 66.00, times the same; ditch plane 1.8 / 3.6 mm/h: the same 720,541 steps, east 0.98195, south
  0.01336, held 13,284.96 against 13,285.09 m3. Every cell of these planar by the rule (kept 0.965 or more on the
  sheet meshes, 0.792 on the ditch plane).

**7. A film cell must not drive alpha: the sheet test, `--tilt-sheet` (2026-12-04, Stephen's yes relayed; flag,
default 0, in all four runners; `mixed_cells.TILT_SHEET`).**
- *Test.* A cell "holds a sheet" when its surface stands above its plane somewhere: (w - plane at the centroid) >
  (1 - alpha) x (lowest rise of the plane over the cell's samples) + min_sub. At alpha 0 that is a pool reaching
  the plane's lowest point; at alpha 1 water over the whole plane. No new number (min_sub is the kernel's own 0.1
  mm). Mode 1: a cell with no sheet takes no one-sided neighbour for alpha. Mode 2: such a cell has alpha 0.
- *Rest state, before coding.* At rest every connected wet level is equal and an unconnected neighbour adds 0 to
  the gradient, so leaving neighbours out, or setting alpha 0, keeps rest a fixed point; alpha at rest is 0 already.
- *Rejected:* a depth threshold (a tuned number; a 0.2 mm film and a 0.2 mm sheet on a bare plane are the same
  depth); clipping the one-sided level difference to the plane's rise (a staircase of pools has share exactly 1,
  so the film would still give alpha 1); "water below the plane at the centroid" (kills the bare plane's start
  from pools, where the water reaches the plane only at the low edge).
- **Valley, ground fit on every cell (the flag only differs; control `level_a500_s2048`):**

  | run | rms mm, x 250 to 1750 | peaks less ref, mm | steps | smallest step, s | steps under 0.05 s | centreline cells alpha > 0 at 4.5 / 5 / 5.5 h | held at end, m3 |
  |---|---|---|---|---|---|---|---|
  | control, one level | 30 / 31 / 52 / 64 / 60 | -19 / -12 / -36 / -42 / -47 | 54,808 | 0.106 | 0 | 0 | 2,498 |
  | `vt_ground_a500` (mode 0) | 26 / 39 / 41 / 61 / 52 | -17 / -12 / -36 / -72 / -14 | 115,333 | 0.0447 | 13 | 59 / 37 / 29 | 3,168 |
  | `vt_ground_ts1_a500` (mode 1) | 25 / 26 / 41 / 53 / 54 | -17 / -12 / -31 / **+137** / +16 | 84,209 | 0.0230 | 175 | 23 / 16 / 20 | 2,696 |
  | `vt_ground_ts2_a500` (mode 2) | 27 / 28 / 45 / 59 / 57 | -18 / -12 / -36 / -48 / -54 | 66,018 | 0.0226 | 426 | 6 / 6 / 6 | 2,592 |

  **Mode 1 fails** (gauge 4 peak +137 mm; not diagnosed). **Mode 2 meets the gauge part** (rms 2 to 7 mm under the
  control at every gauge, gauge 4 peak -48 against -42, recession alpha gone: 6 centreline cells, the flat-plane
  ones, as in base flow) at 1.2 times the control's steps. **It fails the step part:** 425 of the 426 small steps
  are one edge for 15 minutes of the rising limb (3.23 to 3.48 h): one-level river cell 1796 beside plain cell 1804.
- *That edge (kernel print, `results_valley/log_edge_ts2_1796.txt`).* Cell 1804 at alpha 1 holds 0.24 to 0.33 mm
  mean depth, 0.12 to 0.14 mm above its plane (just over min_sub, so it counts as a sheet), and at the edge its
  surface stands 0.129 m above the bank's bed. Its discharge changes sign every step (0.0014, -0.0013 m2/s, q / h 5
  m/s); the conveyance share on the subface is 7.3 to 7.9, and the wave speed is subface q over the cell's mean
  depth, 40 to 82 m/s. So: a film whose momentum oscillates, read at a deep subface. Cause of the oscillation not
  found. The 13 small steps of mode 0 (cells 2325, 738) are the same kind of cell; not probed.
- **Gate for mode 2 (`results_sheet/log_ts2.txt`, `lake_rest_ts2.jsonl`, `slope_ts2.jsonl`, `ts2_tilt50`).** Kernel
  check passed. Lake, 16 cases: 14 equal the default's to every figure printed; two differ in the residual speed,
  slope 0.001 with ditches, shoreline 187.5: 4.257e-7 against 4.235e-7 m/s (control 3.8e-7), shoreline 190:
  5.031e-7 against 4.934e-7 (control 4.4e-7; largest alpha in the run 0.258 against 0.247); pond levels and step
  counts the same in all 16. Bare 0.6 / 3.4: 17.526 / 50.945 (same). Ditches 0.6 / 3.4 from dry 31.434 / 66.003,
  from the sheet 31.435 / 65.977 (same to 6 figures): one state. **Ditch plane moves a little:** 1.8 mm/h held
  7,728.04 against 7,729.66 m3; 3.6 mm/h 13,268.50 against 13,285.09 (reference 13,243), east 0.98199 against
  0.98195, south 0.01336, 720,574 against 720,541 steps, steady at the same 12.0 and 16.58 h; cells at alpha 1:
  27 against 60 and 170 against 220 (cells whose water lies in the ditch, which neighbours used to tilt).
  Mode 1 was not put through the gate.

**8. Was the 32-sample one-level run luck? No, and not a fair standard either (2026-12-04; `results_valley/
go_samples.sh`; one-level cell, 500 m2 mesh, the tables only differ).**

| table samples (x points behind each) | rms mm, x 250 to 1750 | peaks less ref, mm | stage less ref at 1 h (base flow), mm | start volume, m3 | steps | ms a step |
|---|---|---|---|---|---|---|
| 8 (x 256) | 319 / 255 / 283 / 155 / 188 | 81 / 95 / 52 / 65 / 166 | 428 / 289 / 365 / 72 / 0 | 14,430 | 43,555 | 1.62 |
| 32 (x 64), `level_a500` | 10 / 25 / 23 / 42 / 56 | -6 / 18 / -26 / -18 / -60 | -12 / 15 / -12 / -48 / -36 | 15,020 | 49,941 | 1.35 |
| 32 (x 16) | 11 / 28 / 21 / 42 / 55 | -5 / 21 / -25 / -18 / -58 | -12 / 16 / -9 / -48 / -36 | 15,005 | 49,742 | 1.51 |
| 32 (x 256) | 10 / 25 / 23 / 42 / 60 | -6 / 18 / -26 / -18 / -64 | -12 / 17 / -12 / -49 / -38 | 15,024 | 49,934 | 1.49 |
| 128 (x 64) | 26 / 22 / 49 / 56 / 63 | -17 / -7 / -35 / -33 / -55 | -26 / -21 / -45 / -50 / -47 | 15,076 | 50,452 | 1.60 |
| 512 (x 64) | 30 / 30 / 51 / 62 / 62 | -19 / -11 / -36 / -40 / -49 | -28 / -29 / -44 / -50 / -48 | 15,079 | 51,403 | 1.92 |
| 2,048 (x 64), `level_a500_s2048` | 30 / 31 / 52 / 64 / 60 | -19 / -12 / -36 / -42 / -47 | -29 / -30 / -45 / -51 / -44 | 15,080 | 54,808 | 3.44 |
| 2,048 (x 1, no grouping) | 30 / 30 / 52 / 63 / 60 | -19 / -11 / -36 / -41 / -47 | -28 / -28 / -45 / -51 / -44 | 15,077 | 55,421 | 3.49 |

- *Not luck of the layout:* three 32-sample tables from 512, 2,048 and 8,192 points agree within 3 mm rms. (The
  points are a Halton set, no seed; a shifted set was not run.)
- *A bias of the grouping that cancels another error:* each table sample is the mean of a group of bed points, which
  loses the deep end of the channel: less storage (15,020 against 15,080 m3) and less conveyance, so the stage
  stands higher. The stage falls steadily with more samples (8: 0.3 to 0.4 m high; 32: near the reference; 128 on:
  30 to 50 mm low) and is converged from 512 (within 2 mm of 2,048). 32 happens to sit where it crosses the
  reference.
- **Standard to beat for the valley: `level_a500_s2048`** (512 samples give the same within 2 mm at 1.92 ms a
  step). It is also the like-for-like control for the variable-tilt cell, whose storage has 2,048 samples (base
  flow at 1 h -28 / -34 / -44 / -51 / -42 in `vt_ground_a500`).
- *Error left in the one-level cell at convergence:* base flow 28 to 51 mm under the reference, peaks 12 to 47 mm
  under, rms 30 to 64 mm. Against normal depth in the uniform reach at 1 h (Manning, slope over sinuosity 1.0605,
  n 0.035, 5 m3/s: 643.7 mm; gauges x 250 / 500 / 1000): reference +56 / +56 / +55 mm, converged one level +28 /
  +26 / +10, 32 samples +44 / +71 / +43. The reference (0.25 m2 band along the channel, 569,004 cells, LF1 with
  tangential upwind) was called converged at 18 mm mean peak stage against the 1 m2 band, and the old flux moved
  it 20 mm: up to about 20 of the 30 to 50 mm may be the reference's. A finer reference was not run.

**9. The film whose discharge changes sign every step (2026-12-04, diagnosis; Stephen's yes relayed).**
Tools: `valley_mixed.py --mom-probe CELL T0 T1` (state and kernel terms of one cell every step, `mom_probe.jsonl`;
the kernel prints each subface's flux, `PROBEF`), `results_valley/mom_table.py RUN` (budget term by term),
`mom_steps.py`, `mom_hist.py`; runs `mom_*`, chain `go_mom.sh`, `go_mom2.sh`.
- **Which term: the cell's own advective momentum flux through deep subfaces.** Cell 1804 (260 m2, plane slope
  0.004) has one corner on the river bank: the last 1.8 m of one edge and the first 0.65 m of the next lie up to
  0.13 m below its plane (0.2% of its area, 7% and 3% of the two edges). With 0.3 mm mean depth the water is
  there. The kernel gives a subface the velocity q h_j^(2/3) / (n Kc), Kc the cell's conveyance (an average over
  its area), and the flux u_j x (u_j h_j). One step (t 12472.642, alpha 1, q 1.5e-3 m2/s): subface depth 0.129 m,
  velocity 44 m/s, subface discharge 5.7 m2/s; the edge passes 8.6 m3/s where the cell's whole discharge across an
  edge is 0.037 m3/s; dt x own flux = -6.0e-2 m2/s against q = +1.5e-3 (40 times, opposing q whatever its sign);
  the neighbour's part is 1e-7, the diffusive part 1.7e-3, pressure 1.4e-5, gravity 0. The same step asks for 5
  times the cell's water (draining limiter 0.20). q + update = -6.1e-2; limiter and friction bring it to -2.2e-4.
  Friction never overshoots (it divides); pressure and the river's flux are 1,000 times too small to matter.
- *Why the CFL limit does not stop it.* The step is cfl x inradius / speed (inradius 7 m), but the water the speed
  acts on is a wedge 0.3 m across. dt x own flux / |q| is 25 to 58 when this cell sets the step, whatever |q|: a
  finite-amplitude instability, quadratic in q below that.
- **Cells 2325 and 738 of the mode 0 run are the same thing; it predates the sheet rule.** 2325 (beside river cell
  1883, recession, 4.24 h): q reversed in 29 of 29 steps, flux 2 to 124 times q, 3 to 5 times the cell's water asked
  for. 738 (4.79 h, not beside the river: its deep neighbour is plain cell 884 at 72 to 80 mm): 13 of 17 steps.
- **It is not only a small step: it holds the cell dry.** Mode 2, cell 1804 from 2.67 to 3.48 h (49 min, 17,000
  steps reversed): 0.05 to 0.3 mm while its neighbours hold 54 to 111 mm; the control has 1.1 mm at 2.83 h, 24 mm
  at 3.0 h, 101 mm at 3.46 h.
- **The one-level cell has the same term and is not set off by it.** Control `level_a500_s2048`, same cell, a film
  (0.001 to 1 mm) for 30 min (6,251 steps): no reversal, limiter never on, kernel speed at most 2.2 m/s. The
  tilt cell's steps at alpha 0 (the one-level cell term for term) do reverse once started (flux 7 to 17 times q,
  speed 5 to 9 m/s). What starts it is alpha: it first goes to 1 at 9,689 s with 0.05 mm in the cell and then
  changes between 0 and 1 in 1,037 of 1,042 steps, each change moving the water between a pool in the corner and
  a film on the plane and changing n_eff 2 to 3 times (0.0027 to 0.0080; the floor's half is part of that). At
  alpha 1 the edge passes 131 to 165 times |q| x area / inradius, at alpha 0 63 to 66 times. So: not the storage
  (2,048 samples in both); the alpha 1 surface and the planar table's conveyance raise it 2.4 times; the trigger
  is alpha switching in a film.
- **Partial repair of the trigger, `--tilt-sheet 3` (flag, off): a cell holds a sheet when the water above its
  plane is more than min_sub deep on average over the cell** (mode 2 asked for it at the plane's lowest point,
  which a pool in one corner meets). Valley `vt_ground_ts3b_a500`: rms 27 / 28 / 46 / 58 / 57 (mode 2: 27 / 28 /
  45 / 59 / 57), peaks -17 / -12 / -35 / -47 / -51, 61,498 steps (66,018; control 54,808), cell 1804 fills at
  2.92 h (1 mm; control 2.83) and 2.93 h (10 mm; control 2.93), centreline cells with alpha > 0 in recession 5 / 6
  / 6, held at the end 2,592 m3. **Steps under 0.05 s: 5 (was 426), one cell (1780, 4.10 h, smallest 0.0224 s):
  the step gate is still not met.** The film at alpha 0 still reverses now and then (613 of 5,708 film steps,
  speeds to 12 m/s) without holding the cell dry.
- *Cell 1780 in that run (`mom_ts3_1780`): the same term in a cell that does hold a sheet.* 20 mm in the cell at
  alpha 1 beside river cell 1783 (0.98 m), recession; q reverses in 17 of 35 steps with dt x flux / |q| 3 to 5 at
  the common step (0.33 s) and grows 2 to 4 times a step, to 0.39 m2/s (14 m/s) and kernel speeds of 96 to 153
  m/s; the cell goes 27, 13, 0.5, 0.5, 9 mm in five steps, then settles. No sheet test can stop this one.
- *Gate for mode 3 (`results_sheet/log_ts3.txt`, `lake_rest_ts3.jsonl`, `slope_ts3.jsonl`, `ts3_tilt50`).* Kernel
  check passed. Lake: as mode 2, 14 of 16 equal to every figure, the same two residuals 4.258e-7 (4.235e-7) and
  5.031e-7 (4.934e-7), ponds and step counts equal. Bare 17.526 / 50.945; ditches from dry 31.434 / 66.004, from
  the sheet 31.435 / 65.977 (the default's 66.003 / 65.977); bare 0.6 has 90% out at 3.58 h (3.50). Ditch plane:
  1.8 mm/h held 7,727.97 m3 (default 7,729.66, mode 2 7,728.04); 3.6 mm/h 13,267.96 (13,285.09; 13,268.50), east 0.98199, south 0.01336, 720,574 steps, steady at 12.00 and 16.58 h; cells at alpha 1 at the end: 0 and 0 (mode 2: 27 and 170; default 60 and 220). **Cost not acceptable as coded:** the cover is a pass over the samples of every partly covered cell
  each step: 13 ms a step on the ditch plane (8,192 samples a cell) against 5.3; it needs the sorted rises with
  running sums.
- **Proposed fix of the term itself (not coded: it changes how the flux is formed; Stephen's call).** Per side
  and edge, scale the shares so that the discharge the side sends through the edge is at most |q| x area /
  inradius: sum_j share_j (h_j / h) dl_j <= area / inradius. Then a step at CFL c exports at most c of the cell's
  water and c of its momentum, which is what the step limit assumes. A uniform cell has the sum equal to the
  edge length, under half the perimeter, so it never binds on a sheet; a channel through the cell gives area /
  (channel length in the cell), binding only where that length is under the inradius; at rest q is 0 and nothing
  changes. To check first: how often it binds on the ditch slope and the ditch plane (strip cells with ditch
  stubs). Cost: one more pass over an edge's subfaces, guessed 10 to 20% of the kernel.

**10. Mode 3 in its cheap form; the edge cap counted, not applied (2026-12-04; Stephen's yes to both relayed).**
- *Mode 3, cheap form (sorted rises and running sums, a bisection a cell; `MIXED_SHEET_SLOW=1` gives the first
  form).* Confirmed equal to the first form: valley `cap2_ts3_a500` against `vt_ground_ts3b_a500`: 61,498 steps,
  gauge series, end stage and volume differ by 0.0; the six slope figures and step counts equal to every digit
  (`results_sheet/slope_ts3cheap.jsonl`). Lake cases not rerun. Cost alone, ditch plane 7.2 mm/h to 2 h
  (`results_sheet/log_cost_alone.txt`): mode 2 267 s for 49,564 steps (5.39 ms), mode 3 253 s for 49,568 (5.10
  ms); mode 0 282 s for 49,549 (5.69 ms). No cost over mode 2 within the run-to-run scatter (about 5%). Valley
  alone: mode 2 66,018 steps in 319 s (4.84 ms), mode 3 61,498 in 284 s (4.62 ms).
- *Edge cap, `--edge-cap` (0 off, the default; 1 applied; 2 counted only; 3 counted only, momentum form).* Per
  side and edge, sum_j |q_j . n| (h_j / h) dl_j held to |q| x area / inradius (two passes over the subfaces;
  kernel check passes with the flag off and results are unchanged). **Counted with 2, it binds in steady,
  well-resolved flow, so it was not applied and the gate was not run** (`results_ditch/capcount.py` restores a
  saved steady state and runs 5 s):
  - Ditch slope 0.6 / 3.4: mid-plane cells never bound (0 of 1.40 M and 0.75 M wet cell-steps); 16 end cells
    bound during wetting only; nothing bound at steady state; 31.43 / 66.00 would not move. Bare slope: no cell
    bound at steady state, 150 of 166 during wetting (19% and 16% of wet cell-steps, factor down to 0.005).
  - **Ditch plane, steady states of `tilt50` (1.8, 3.6 mm/h) and `tilt50_72` (7.2):** ground cells holding a
    ditch 107 to 111 of 1,925 bound at 1.8 and 3.6 (66 at 7.2), factor 0.20 to 0.65, depths 1 to 11 mm (the cells
    beside the strip, x 983 to 991); east strip cells with a ditch stub 31 to 38 of 81, factor 0.29 to 0.55;
    east strip cells without 84 of 152, factor 0.28 to 0.46; south strip and corner 126 to 127 of 242, factor
    0.36 to 0.58. (With |q_j| in place of the normal part the counts were higher: 247 ditch cells.) Ground cells
    holding no ditch: 94 to 573 of 598 bound but at depths of 0.003 to 0.2 mm, |q| 1e-8 m2/s.
  - **Valley, mode 3:** 48 of 178 centreline cells bound at the end of the run (factor 0.30 to 0.71, depths 38
    to 187 mm), 85 at some time, 23% of their wet cell-steps; other cells 43% of wet cell-steps.
  The reason is in the form: a cell whose discharge is carried in a channel shorter in the cell than the inradius
  sends more than |q| x area / inradius through an edge correctly (the last bullet of item 9 said so and judged
  it rare; it is not).
- *Momentum form, counted only (mode 3 of the flag; not approved, not applied).* The side's own momentum through
  the edge, sum_j u_n^2 h_j dl_j, against |q| x (area / inradius) x the edge's largest (|u_n| + sqrt(g h_j)).
  Ditch plane steady states: one cell at factor 0.969 at 3.6 mm/h, none at 7.2 (5 cell-steps at 0.58); strip
  cells and ditch cells never. Valley mode 3: centreline cells never (0 of 10.9 M); other cells 10% of wet
  cell-steps, at the end 40 cells at 0.004 to 10 mm. Slopes: nothing at steady state; during wetting 7% (bare)
  and 0.02 to 0.04% (ditches). At the problem cells (`--mom-probe` now records the factor): cell 1780, mode 3,
  bound in all 5 small steps (factors 0.06 to 0.17) and 298 of 342 steps of 14,700 to 14,800 s; cell 1804, mode
  2, bound in 445 of 449 small steps (median factor 0.007) and all 17,110 reversal steps, in none of the 1,506
  steps once it holds over 10 mm. So it separates the film term from steady flow; whether applying it removes
  the small steps and leaves the gate figures alone is not tested.
- *`--kc-floor 1` (the floor's half against the alpha 1 surface in the trigger).* Cell 1804, mode 2, to 3.6 h
  (`kcf1_ts2_1804`): q reverses in 259 steps (17,110 at 0.5), the cell fills at 3.0 h (3.48 h), no step under
  0.05 s (425). Whole run, floor 1: mode 2 `kcf1_ts2_a500` 55,022 steps, smallest 0.132 s, rms 27/28/45/59/57,
  peaks -17/-12/-35/-47/-53; mode 3 `kcf1_ts3_a500` 55,034 steps, smallest 0.134 s, rms 28/29/46/60/57, peaks
  -18/-12/-36/-49/-53 (control 54,808 steps, 0.106 s). So the half is most of the trigger: the valley's step gate
  is met with floor 1 in either mode. **But floor 1 moves the ditch slope:** 31.278 / 65.606 against 31.434 /
  66.004 (bare 17.526 unchanged), as recorded when the floor was chosen (item 5). Lake and ditch plane with
  floor 1 not run.
- `ruff check` (0.15.18, from another env; the subgrid env has none) on the five edited Python files: all pass.

**11. Floor 1 through the tests; the ditch slope's reference redone (2026-12-05; Stephen's yes relayed: floor 1
before any cap, momentum cap in reserve).** All with `--kc-floor 1 --tilt-sheet 3` unless said; the commands are
those of the mode 3 gate plus the floor (no ground fit on the slopes, lake or ditch plane, as in that gate).
- *What floor 1 is.* The planar table's conveyance is replaced by the samples' own wherever the samples' is
  larger, at any alpha above 0. At alpha 1 the cell is then no longer the plain planar cell: on the ditch slope
  the samples' conveyance is always the larger (by 0.5%) and the tensor is a ratio to the table's.
- *Slopes* (`slope_kcf1_ts3.jsonl`): bare 17.52608 / 50.94524, unchanged. Ditches from dry 31.2779 / 65.6058, from
  the sheet 31.2781 / 65.5804: one state at 0.6, 0.025 mm apart at 3.4 as at floor 0.5. Against floor 0.5 (31.4344
  / 66.0035) and the plain planar cell (31.4347 / 66.0038, rerun 2026-12-05): -0.157 mm (-0.50%) and -0.398 mm
  (-0.60%).
- *Lake, 16 cases* (`lake_rest_kcf1_ts3.jsonl`): 14 equal to mode 3 at floor 0.5 in every figure (speeds, ponds,
  step counts); (0.001, ditches, 187.5) 4.2566e-7 (4.2577e-7; default 4.2353e-7) and (0.001, ditches, 190)
  5.0297e-7 (5.0313e-7; 4.9341e-7). The two cases where the control is itself unsteady, slope 0.01 with ditches at
  180 and 187.5: 2.0854e-2 and 4.1090e-4, unchanged (control 2.06e-2 at 180).
- *Ditch plane 1.8 / 3.6 mm/h* (`kcf1_ts3_tilt50`): equal to `ts3_tilt50` in every printed figure (held 7,727.97 /
  13,267.96 m3, band 4.660 / 9.601 mm, east 0.49106 / 0.98199, south 0.00670 / 0.01336, 720,574 steps, steady at
  12.00 and 16.58 h): in mode 3 no cell there has alpha above 0, so the floor never acts. Reference band 5.455 /
  9.786, held 8,186 / 13,243; default `tilt50` band 4.662 / 9.620. 7.2 mm/h not run (3.7 h of wall).
- *Valley, ground fit, floor 1:* mode 0 `kcf1_ts0_a500`: 56,912 steps (115,333 at floor 0.5), no step under 0.05
  s (13), smallest 0.118 s; rms 26/39/39/55/54, peaks -17/-12/-35/-44/-42 (floor 0.5: rms 26/39/41/61/52, peaks
  -17/-12/-36/-72/-14). So the floor alone removes the small steps and the doubled step count; the sheet rule is
  then not needed for the step, and it trades gauges: mode 3 at floor 1 has rms 28/29/46/60/57, peaks
  -18/-12/-36/-49/-53 (gauge 2 better by 10 mm rms, gauges 3 to 5 worse by 3 to 7). Cell 1804, mode 3: reaches 10
  mm at 2.995 h (control 2.930 h; mode 2 at floor 0.5 3.48 h), q reverses in 10 wet steps, kernel speed at most
  2.2 m/s. Cell 1780: 10 mm at 2.92 h (control 2.97), no reversal, speed at most 4.5 m/s (control 4.7), nothing
  at 4.10 h; it holds 6 to 19 mm more than the control from 3.0 to 4.0 h (86 against 72 mm at 3.67 h).
- *Cost, alone* (`log_cost_kcf1.txt`, `log_cost_alone.txt`). Ditch plane 7.2 mm/h to 2 h, mode 3: 259 s against
  253 s (no cell tilts; nothing). Mode 0 (434 cells at alpha 1): 384 s against 275 s, +40%: the second pass over
  the samples (8,192 a cell) then runs in every tilted cell every step, because its skip test compares with an
  upper bound of the samples' conveyance. Valley mode 3: 4.78 ms a step against 4.62 (+3.5%), 263 s against 284 s
  for the run. A cheap form is not built: the samples' conveyance at alpha 1 is a sum of (depth)^(5/3) / n, not a
  running sum, so it needs a table against level for each cell (as P's, from all samples).
- **The ditch slope's reference was not converged.** `slope_ref_gvf.py` (new): the steady state is one curve in y,
  the backwater curve down the ground, critical depth at the fall, a level pool at each ditch joined at its lips
  with the energy kept or the sheet's velocity head lost (the two bracket it). Mean depth, 100 < y < 300: **0.6
  L/s/m 34.125 to 34.137 mm; 3.4 L/s/m 67.325 to 67.460 mm** (bare: Manning 18.304 / 51.823; step size halved,
  no change in the fourth decimal). The sheet on the ground is 17.5 to 18.3 mm at 0.6. The old figures (31.90 /
  67.8) were the standard solver on rows 12.1 / 0.8 / 12.1 m. `slope_ref_std.py` (new; a strip 4 cells wide,
  ditch one row, `results_sheet/ref/std.jsonl`): rows 12.1 / 4 / 2 / 1 / 0.5 m give 19.98 / 31.94 / 34.07 / 34.03
  / 33.97 at 0.6 and (4 to 0.5 m) 66.96 / 68.45 / 68.32 / 68.13 at 3.4. So at 0.6 the two methods agree to 0.1 to
  0.15 mm; at 3.4 the standard solver sits 0.7 to 1.1 mm above the curve and is not a reference to 0.5%: its mean
  momentum is up to 9% over q, on the bare strip at 1 m it gives 17.23 at 0.6 (Manning 18.30) and does not settle
  at 3.4, and with the ditch two rows deep it does not settle either (31.64). Slivers: none under 20 degrees
  from 4 m down (21.8 least); the 12.1 m mesh is all slivers (11.4), as the old reference's was.
- **Against the curve:** floor 0.5 31.434 / 66.004 (-7.9% / -2.1%); floor 1 31.278 / 65.606 (-8.4% / -2.7%);
  plain planar 31.435 / 66.004; one level 16.569 / 27.877 (-51% / -59%). Floor 0.5 is the closer by 0.16 and 0.40
  mm, but both are 2.7 to 2.9 mm short at 0.6 and that is the larger matter: the level above the ground is 15.46
  mm (50.03 at 3.4) where the curve has 18.1 (51.4); the bare slope is 17.53 against 18.30. Where the 2.7 mm goes
  is not yet found.

**12. Floor 1 the default; the sheet deficit found; ditch plane at 7.2 mm/h (2026-12-05; Stephen's yes relayed).**
- *The floor's pass in groups (`tilt_kbins` in `mixed_flux.c`).* Only cells at alpha 1 need it (between 0 and 1
  the tilt kernel reads every sample anyway and gives the samples' conveyance: unchanged). The sorted samples of
  full tilt go into groups of g = max(M / 256, 8), a new group also wherever the level steps by over 5 mm (the two
  sides of a wall never share one); a group wholly under water counts as one sample at its 1/n-weighted mean
  level with the second-order term of its spread; the last 8 groups and the group at the water's edge are summed
  sample by sample. Largest error of the conveyance against the samples one by one, valley to 2.8 h
  (`MIXED_KC_CHECK`): 6e-5 (a first form, 2 groups exact and no second-order term, had 2% in films). Slopes: mean
  depths equal to 1e-8 mm, step counts equal (17.5261 / 50.9452; 31.2779 / 65.6058 from dry, 31.2781 / 65.5804
  from the sheet). Valley mode 0, ground fit (`kb2_kcf1_ts0_a500` against `kcf1_ts0_a500`): NOT step for step,
  55,321 steps against 56,912; gauge rms 26/38/39/55/54 against 26/39/39/55/54, peaks -17/-12/-35/-45/-41
  against -17/-12/-35/-44/-42; the two gauge series differ by 0.8 to 2.6 mm rms, at most 11 mm (late recession);
  no step under 0.05 s, smallest 0.134 s. The valley's films amplify a change of 6e-5.
- *Default check and lake at the new default* (`log_f1.txt`, `lake_rest_f1_point.jsonl`): kernel check passed;
  all 16 lake cases at rest, equal to the pre-floor default but (0.001, ditches, 187.5) 4.2397e-7 (4.2353e-7) and
  (0.001, ditches, 190) 4.9374e-7 (4.9341e-7); the control's two unsteady cases unchanged (2.0854e-2, 4.1090e-4).
  `--no-var-tilt` bare 17.53; lake 195 at rest (1.7e-13).
- *Cost, alone* (`log_cost_f1.txt`). Ditch plane 7.2 mm/h to 2 h, mode 0 (434 cells at alpha 1): floor 1 grouped
  288 s, floor 0.5 277 s, floor 1 sample by sample 387 s: +4% where it was +40%. Valley mode 0: floor 1 262 s for
  55,321 steps (4.73 ms a step); floor 0.5 590 s for 111,935 steps (5.27 ms).
- *Is the 32-sample planar table still used?* For its conveyance, almost never: in the valley the floor sets the
  conveyance in 17.06 M of 17.12 M wet cell-steps with alpha above 0 (99.7%). It still gives the shape of the
  friction tensor (a ratio to its own conveyance, the source of floor 1's 0.5% on the ditch slope), the edge
  rows, and the storage of the cells that are not variable-tilt. The cell could be described as taking storage
  and conveyance from one set of samples, with the table kept for the tensor's shape. No code removed.
- *Ditch plane 7.2 mm/h, floor 1, mode 0* (`kcf1_tilt50_72`, as `tilt50_72` which had no floor; run with the first
  grouped form, exact on plane-and-ditch cells): steady at 37.33 h, 1,047,073 steps, 14,966 s beside other runs
  (13,389). Held 35,028 m3 (35,133; reference 34,063), east 1.5701 (1.5703), south 0.4279, east share 78.58%
  (78.59). East strip against the reference at y 15 / 37.5 / 62.5 / 87.5 / 112.5 / 162.5: -6.9 / -10.9 / -9.9 /
  -8.2 / -4.5 / -3.5% (-6.8 / -10.8 / -9.8 / -8.0 / -4.3 / -3.3), within 1.1% for y 212 to 412. Corner rise 28.6 /
  16.8 / 10.0 / 4.2 mm (28.6 / 16.8 / 10.1 / 4.2). Bank exchange against the reference by band: 0.98 / 1.52 / - /
  1.93 / 0.95 / 0.79 / 0.93 / 1.13 (0.97 / 1.53 / - / 1.93 / 0.98 / 0.79 / 0.91 / 1.12). The floor changes nothing
  there.
- **The sheet deficit is the image of a boundary cell.** (`results_sheet/deficit/slope_hand.py`: every edge flux
  of the steady state by hand, equal to the kernel to 2e-9 m3/s.)
  - In every case the sheet stands at Manning's depth for the cell's own momentum, which is below the discharge:
    bare 0.556 of 0.6 (17.48 by Manning, 17.53 found) and 3.285 of 3.4; ditches 0.4565 (15.54, found 15.46) and
    3.209 (50.05, found 50.03). The rest crosses the row lines in the flux's level term: 0.070 L/s/m bare, 0.175
    with ditches.
  - It is not uniform across the plane. Bare, row line y 150: the three middle edges carry 0.54 to 0.58 by
    their own discharge with level steps under 0.04 mm; the two half cells at the side walls carry 0.27 by their
    own discharge and 0.46 by the level term, across a step of 2.6 mm. With ditches the wall edges carry 0.29 +
    0.95 across 5.0 mm, the ditches bring the water to the walls (x momentum 2.3 to 2.5 L/s/m in the wall cells,
    0.6 in the next), and the middle is left with 0.42 to 0.47.
  - A plane four times as wide (800 m): bare, the middle has 18.27 mm (Manning 18.30) and 0.598 L/s/m; with
    ditches the mean is 33.38 (31.43 at 200 m; curve 34.13), the ditches still carrying water 400 m to the walls.
  - Cause: for its gradient a boundary cell is given an image through the middle of its boundary edge
    (`dxn = 2 * dxe`), with the cell's own level. For a half cell at a side wall that image lies 8.3 m up or down
    the wall, so the least-squares gradient is told the surface is level along the wall; the cell's surface is
    flattened, it stands 2.6 to 5 mm above its downhill neighbour at their edge, and the level term passes water
    there without friction. The fix is the image across the wall's line (`2 (dxe . n) n`): `--wall-mirror normal`
    in the four runners (`mixed_cells.WALL_MIRROR`), default `point`, so off.
  - **With `--wall-mirror normal`** (`slope_f1_normal.jsonl`, `deficit/normal_f05.jsonl`, floor 1 unless said):

    | | bare 0.6 | bare 3.4 | ditches 0.6 | ditches 3.4 |
    |---|---|---|---|---|
    | Manning / backwater curve | 18.304 | 51.824 | 34.125 to 34.137 | 67.325 to 67.460 |
    | point image (default) | 17.526 | 50.945 | 31.278 | 65.606 |
    | image across the wall, floor 1 | 18.298 | 51.875 | 33.931 (33.932 from the sheet) | 67.661 (67.666) |
    | image across the wall, floor 0.5 | 18.298 | 51.875 | 34.137 | 68.077 |

    The plain planar cell equals floor 0.5 (34.137 / 68.077). So with the walls right the test does separate the
    floors: at 0.6 floor 0.5 is on the curve and floor 1 is 0.6% low; at 3.4 floor 1 is 0.3 to 0.5% high and
    floor 0.5 0.9 to 1.1% high. One state from both starts still.
  - Size and subfaces (ditches 0.6, floor 1; `deficit/sizes.jsonl`). Point image: rows 12.5 m 33.61, 25 m 31.28;
    bare 12.5 / 25 / 50 m 18.07 / 17.53 / 16.10: it converges away as the wall cells shrink. Across the wall: rows
    12.5 m 34.15, 25 m 33.93; bare 18.304 / 18.298 / 18.656 (50 m rows are two cells across the plane). 4 / 8 / 16
    subfaces an edge: 33.929 / 33.931 / 33.932 (point 31.277 / 31.278 / 31.278): no dependence.
  - **Left open:** rows 25 m with triangles 25 m wide (`--dx 25`, 402 cells, Triangle's own wall cells of 100
    and 145 m2): 33.02 with the image across the wall (31.05 point), 3.3% low; the wall cells carry 0.77 to 0.81
    L/s/m by their own discharge at the same depth, no level step, the middle 0.553. Bare on that mesh is right
    (18.30), so it is the wall cells that hold a ditch; not diagnosed.
  - Other tests with the image across the wall, floor 1: lake, all 16 equal to the point image in every figure;
    valley mode 0 (`wm_kcf1_ts0_a500`) 55,321 steps, rms 25/36/39/54/54, peaks -17/-12/-35/-45/-43, no small
    step; ditch plane 1.8 / 3.6 (`wm_kcf1_tilt50`) held 7,729.67 / 13,285.01, band 4.662 / 9.620, east 0.49106 /
    0.98195, 720,541 steps: as `kcf_tilt50` (7,729.66 / 13,285.10). **So the low-rain shortfall of the ditch plane
    (band 4.66 against 5.455 mm) is not this.** 7.2 mm/h with the image across the wall not run.

**13. Wall image the default; where the ditch plane's low-rain shortfall is (2026-12-05).**

- *Default.* `--wall-mirror normal` in `mixed_cells.WALL_MIRROR` and the four runners (Stephen, relayed); `point`
  still selectable. Under the new defaults (`log_wm_default.txt`, `slope_wm_default.jsonl`,
  `lake_rest_wm_default.jsonl`): kernel check passed; slopes bare 18.2978 / 51.8753, ditches 33.9314 (33.9319
  from the sheet) / 67.6610 (67.6656), as item 12's table; `--wall-mirror point` bare 17.5261; lake, all 16
  cases equal to the flagged runs in every figure (largest speed in the last 10 min 5.4e-7 m/s).
- *Ditch plane 7.2 mm/h at the new defaults* (`wm_kcf1_tilt50_72` against `kcf1_tilt50_72`; arguments differ in
  the wall image only; steady at 37.33 h both, 1,047,187 steps (1,047,073), 14,501 s). Held 35,184 m3 (35,028;
  reference 34,063): +156 m3, 0.42 mm of stage on average, 303 m3 of it between x and y 100 and 900 and 30 m3
  in the west wall cells. East 1.5704 (1.5701), south 0.4276 (0.4279), share 78.60% (78.58). East strip against
  the reference at y 15 / 37.5 / 62.5 / 87.5 / 112.5 / 162.5: -6.9 / -10.8 / -9.8 / -8.0 / -4.3 / -3.3% (-6.9 /
  -10.9 / -9.9 / -8.2 / -4.5 / -3.5), within 1.2% for y 212 to 412. Corner rise 28.6 / 16.8 / 10.0 / 4.2 mm (the
  same). Bank exchange against the reference by band 0.98 / 1.52 / - / 1.93 / 0.94 / 0.79 / 0.95 / 1.13 (0.98 /
  1.52 / - / 1.93 / 0.95 / 0.79 / 0.93 / 1.13). The wall image changes nothing in the east strip or the corner;
  it holds 0.45% more water on the plane.
- *Where the shortfall is at 1.8 mm/h* (`wm_kcf1_tilt50` against `ref/state_1.8.npz`; held 7,730 against 8,186
  m3). All of it is on the ground plane (x < 990, y > 30: 6.126 against 6.597 mm; channels equal). By ditch
  (`results_ditch/ditch_by_ditch.py`, mean ditch depth x < 980): the ditches backed up by the east channel
  (y 25 to 325) are 3 to 6 mm high; the ditches that fall free (y 600 to 950) are 19 to 21 mm low in the mean, 162.1 against
  143.3 mm at x 37; all 39 on average -7.6 mm, which is -0.24 mm over the plane. The rest is the sheet: the
  reference holds 0.25 mm on the ground, the coarse run about 0.08.
- *Discharge or depth-for-discharge?* (`results_ditch/lowrain_hand.py RUN RAIN YDITCH`: one step from the saved
  state, each eastward edge of the ditch's row split into the cells' own discharge and the level term; kernel
  flux equals rain x 25 m x X to 0.1% at every edge.) The discharge is right; the depth for it is wrong. Ditch
  y 700: the level term carries 0.001 of 0.155 L/s at x 12 but 1.0 of 7.6 at x 609, 2.8 of 10.7 at x 858, 4.1 of
  11.7 at x 933 (level step between cells 1.5 / 4.7 / 7.7 mm): 13.8% of the flux over the ditch, 22 to 35% in its
  last 200 m. Check: a friction-only profile carrying only the cells' own discharge, from the coarse level at
  x 983, gives 145.7 mm at x 25 (found 143.3) and 127.6 at x 700 (125.8); with the whole discharge it gives
  162.4, the reference's 162.1. The backwater curve hardly depends on the mouth depth (162.4 to 163.5 at x 25
  from 39 to 74 mm at the mouth), so it is not the mouth. It is the slope staircase along the ditch (queue 2):
  cells holding a ditch with water below their plane are at alpha 0, one level each, and the ditch surface
  falls 2 to 8 mm a cell.
- *Test of that: 20 m cells* (`wm_kcf1_tilt20`, `--cell 20`, 5,254 triangles, edges across the ditch every 10 m
  where they were 25 m; otherwise as `wm_kcf1_tilt50`; 280,055 steps, 2,765 s). Predicted: the level term falls
  with the cell length. Found: level term 7.6% of the flux (13.8%); free ditches at x 37 156.5 mm (143.3;
  reference 162.1), mean -7.1 mm (-21.2); held 7,933 m3 (7,730; 8,186); band 5.065 mm (4.662). Confirmed.
- *Backed-up ditches* (y 300 at 1.8; y 700 at 3.6): level term 2 to 3%, levels follow the east channel. At 3.6
  the coarse east strip stands 17 to 22 mm above the reference channel (y 250: 216 to 226 against 203.5; the
  mouth cells of item 4), so ditches y 25 to 775 are 15 to 24 mm high, y 925 16 mm low: the band's agreement
  there (9.620 against 9.786) is a cancellation.
- *The sheet.* A cell at alpha 0 is one body of water: rain is in the ditch at once and the ground holds
  nothing (about 0.08 mm). Structural, not a fault of a term.
- **The reference's sheet is not converged.** Between the ditches the sheet should be kinematic (rain x
  distance below the ditch, Manning 0.067): 1.062 mm as the band's mean at 1.8, 1.610 at 3.6. The reference
  holds 0.248 / 0.483, and its ground cells (1 to 8 m2, median 3) carry 11% / 18% of the rain upstream by their
  own momentum: the standard solver's staircase on a 0.001 slope at depths under 2 mm. Its ditches are right
  (162.0 against the curve's 163). So the band should read about 6.27 / 10.91 mm, not 5.455 / 9.786, and against
  that the coarse run is short by 1.6 mm at 1.8: ditch 0.6, sheet 1.0.
- *Checked on one bay* (`results_ditch/sheet_strip_std.py`, `log_sheet_strip.txt`: 24.2 m of ground and its
  ditch as a strip, standard solver with the reference's settings, columns 2.5 m). Sheet at 1.8 mm/h by row
  depth 4.84 / 2.42 / 1.21 / 0.605 / 0.30 / 0.15 m: 0.344 / 0.516 / 0.561 / 0.761 / 0.932 / 1.026 mm against the
  kinematic 1.0995 (own discharge 0.14 / 0.28 / 0.32 / 0.55 / 0.77 / 0.89 of the rain upstream); at 3.6: 0.754 /
  1.341 / 1.610 at 2.42 / 0.605 / 0.15 against 1.667. It converges on the kinematic sheet from below; a reference
  good to 7% in the sheet needs rows of 0.15 m on the ground.
- *Not the cause:* the walls (item 12), the floor (item 11), the sheet rule, the alpha ramp or depths near the
  smallest subface depth (the friction-only profile with the cells' own discharge reproduces the coarse ditch
  to 2 mm, and the 20 m run moves it as predicted).

**14. Ditch-depth score; a slope along the ditch behind a flag (2026-12-05, evening).**

- *Score of record at low rain: ditch depth* (Stephen, relayed: "Try ditch depth"). `ditch_plane.ditch_score`,
  printed at the end of every stage and kept in `summary.json`; `results_ditch/ditch_score.py RUN... [--rows]`
  for saved runs. Depth of water in each ditch at x 37.5 and its mean over x 12.5 to 962.5, against the
  reference's ditch cells. Ditches are "free" where the reference's east channel at the mouth stands no more
  than 50 mm above the ditch bed, "backed up" otherwise; the ditch below the north wall (y 975) apart. The
  band 5.455 / 9.786 is unconverged in the sheet (item 13); corrected about 6.27 / 10.91.

  | run | rain | free: depth at x 37 (ref), mean diff (range) | backed up: mean diff (range) | y 975 at x 37 (ref) |
  |---|---|---|---|---|
  | `wm_kcf1_tilt50` | 1.8 | 15: 143.5 (162.2), -20.4 (-21.0 to -18.0) | 23: +0.1 (-15.4 to +6.0) | 179.3 (163.9) |
  | `wm_kcf1_tilt20` | 1.8 | 15: 156.6 (162.2), -7.3 (-7.6 to -5.9) | 23: +3.1 (-5.2 to +6.9) | 183.4 (163.9) |
  | `ds1_tilt50` (`--ditch-slope 1`) | 1.8 | 15: 160.7 (162.2), -2.5 (-3.3 to -1.6) | 23: +3.1 (-1.0 to +6.2) | 185.5 (163.9) |
  | `wm_kcf1_tilt50` | 3.6 | 1: 204.0 (224.9), -19.8 | 37: +15.5 (-15.5 to +25.5) | 252.6 (227.2) |
  | `kcf1_tilt50_72` | 7.2 | none | 38: +4.2 (-0.6 to +10.9) | 392.4 (349.4) |
  | `wm_kcf1_tilt50_72` | 7.2 | none | 38: +4.6 (-0.6 to +11.6) | 392.8 (349.4) |

  New on this score: the ditch below the north wall stands 15 to 43 mm high in every run (not diagnosed).
- *The sheet a flat cell cannot hold* (about 1 mm of 6.3 at 1.8 mm/h): accepted for now as the cell's limit at
  low rain (Stephen, relayed: "For now accept"). No work.
- *Slope along the ditch, `--ditch-slope 1`* (`mixed_cells.DITCH_SLOPE`, off by default; an experiment, Stephen
  relayed: "Try it behind a flag"). In `Mixed_cells.edges_tilt`. A variable-tilt cell "holds a ditch" when a
  subface of one of its edges lies more than 0.1 m below its plane. For such a cell, wet: g = sum over the
  neighbours it is connected to of (s_i dw_i) / sum (s_i^2), s_i the distance to the neighbour along the ditch
  (`direction`), dw_i its level less the cell's; limited by one factor so the levels at those edges stay
  within the neighbours'; G = (1 - alpha) x limiter x g along the ditch. G is added to the surface gradient
  that gives the level at each edge's midpoint and along the edge (`stage.edge_values`, `tilt_w`), and to the
  gradient in the gravity term g V G. Beds at the edges, storage and the connection test are untouched; an
  unconnected neighbour or a wall takes no part. Mode 2 (not run): only while the water is below the plane.
  - Kernel check: passed. Flag off: ditches 0.6 L/s/m 33.9314 in 27,661 steps, as before.
  - Lake, 16 cases (`lake_rest_ds1.jsonl`): the 8 without ditches equal to the default in every figure. With
    ditches the pond ends at the same level but the residual falls more slowly: slope 0.001, shorelines 180 /
    187.5 / 190, speed in the last 10 min 1.9e-6 / 1.9e-6 / 2.0e-6 (default 3.9e-7 / 4.2e-7 / 4.9e-7); 195:
    6e-14. Slope 0.01: 1.7e-2 / 1.6e-4 (the default's two unsteady cases, 2.1e-2 / 4.1e-4), 3.4e-6 (1.7e-6),
    1.3e-13. One case to 96 h (0.001, 190): 5.3e-6 at 12 h, 2.0e-6 at 24, 5.1e-7 at 48, 1.25e-7 at 96, still
    falling. Taken as at rest, with that difference from the default stated.
  - Slopes with the flag on (`slope_ds1.jsonl`): bare 18.2978 / 51.8753 (no cell holds a ditch); ditches
    33.9319 from dry and from the sheet (33.9314 / 33.9319), 67.6609 / 67.6657 (67.6610 / 67.6656).
  - Ditch plane 1.8 mm/h (`ds1_tilt50`, as `wm_kcf1_tilt50`): free ditches 160.7 mm at x 37 (143.5; target
    162.2), mean -2.5 mm (-20.4); backed-up ditches +3.1 (+0.1); held 8,002 m3 (7,730), band 5.178 mm (4.662;
    the reference's ditches alone 5.205); steady at 12.08 h. 3.6 mm/h: the one free ditch 222.2 mm (204.0;
    reference 224.9); backed-up ditches +17.7 mm (+0.1 to +25.7) where they were +15.5 (-15.5 to +25.5): the
    low ones are repaired, the high ones are the east strip standing 17 to 22 mm high (item 4), untouched.
    Held 13,365 (13,285). 706,316 steps, 4,844 s (720,541; 4,867): no cost.
  - Level term along ditch y 700 at 1.8 mm/h (`lowrain_hand.py ds1_tilt50 1.8 700 --ditch-slope 1`): under 0.1
    L/s at every edge up to x 933 (it was 1.0 of 7.6 at x 609 and 4.1 of 11.7 at x 933), the level step at the
    wet subface under 0.14 mm; 3.7% of the flux over the row (13.8%), all of it in the mouth cells x > 957.
  - The mouth cells (4 to 6 m long, x 970 to 991) are not quite steady, with or without the flag
    (`results_ditch/mouth_series.py`, 300 s from the saved state): levels move by 0.7 to 2.0 mm in three cells
    without it, 0.3 to 2.0 mm in four with it, and with it one cell stands 3 mm above the cell upstream.
  - **Valley: fails the step gate** (`ds1_a500`, as `wm_kcf1_ts0_a500`): 248,003 steps (55,321), mean step
    0.080 s (0.358), smallest 0.0047 (0.134); gauges not compared. Why (`ds1_probe`, `--dt-probe 0.05`, 21 min
    of base flow): 22,267 of 22,580 small steps are set by planar cells on the centreline, 97% by one (cell
    1167: 2.7 mm of water, its two channel neighbours' levels 0.7 and 1.1 m above its own), kernel wave speed
    62 to 462 m/s. The test "an edge subface more than 0.1 m below the plane" marks 222 planar cells there,
    the river's bank cells, and the valley has no ditch direction (x by default): the slope is taken along x
    from neighbours a metre higher in a cell holding a film. The flag as written is for cells with a known
    ditch direction and water in the ditch; on the valley it is misapplied, and no second form was tried.
  - Ditch plane 7.2 mm/h (`ds1_tilt50_72` against `wm_kcf1_tilt50_72`): neutral. Backed-up ditches +5.3 mm
    (+0.4 to +13.4) where they were +4.6 (-0.6 to +11.6); held 35,431 m3 (35,184); steady 37.75 h (37.33);
    east share 77.9% (78.6%); east strip, corner rise (28.5 mm) and bank exchange unchanged (the coordinator
    ran the two analysis scripts). 1,058,575 steps (1,047,187).

**15. Storage of the default cell's tables (2026-12-05, evening; Stephen: a version that does not need that much).**

- *Budget, measured* (sum of `nbytes` of every array held; synthetic tests only here, the projection for
  real meshes went to the coordinator and stays off the board). The variable-tilt tables hold, for EVERY cell whether
  planar or not, 11 arrays of (samples) doubles: unsorted bed, rise, 1/n (`pb`, `pr`, `pin`); the bed in the
  surface's frame (`c`, used only for the initial level); sorted level frame and its running sum and 1/n (`s0`,
  `S0`, `in0`); sorted full-tilt frame, two running sums and 1/n (`s1`, `S1`, `R1`, `in1`). At 2,048 samples:
  180 kB a cell. The groups of the conveyance floor (`kb`, 4 arrays) are padded to the largest group count of
  any cell, planar or not: 8 kB a cell on the slope, several times that where some cell's bed is rough
  (a group is cut at every 5 mm step). Everything else is small: the 32-sample planar table 1.3 kB a cell, its tensor 0.13, edge rows and
  the kernel's copies 1.5, the rest 0.6. Total 188 kB a cell on the slope; the set-up peak is about half as much again
  (`planar_samples` and `fit_planes_ground` are built for all cells at once). The ditch plane runs at
  128 x 64 = 8,192 samples a cell (about 730 kB a cell, 2.2 GB for 2,998 cells). A one-level cell of the same
  bench needs 2.6 kB.
- *What goes, exactly* (`--tilt-store`, `mixed_cells.Tilt_tables_lean`; 0 by default = as it was):
  **1**: sample arrays for the planar cells only (the others never read theirs), built 1,000 cells at a time,
  no `c`; `planar_samples` and `fit_planes_ground` 2,000 cells at a time. Bit for bit the same: random states
  (`results_sheet/lean_check.py`: every output 0.0e+00), six slope figures and step counts, valley 55,321 steps
  and identical gauges. **2**: also without the unsorted samples; the cells between alpha 0 and 1 are read
  from the full-tilt sorted arrays (new kernel `tilt_invert_s`). Same to rounding (level 5e-15 m, conveyance
  9e-12 relative); slopes equal to four decimals and in step count. Sample arrays a planar cell at 2,048: 188
  kB (store 0), 172 (1), 123 (2); a cell that is not planar holds none, so the total goes with the planar
  share of the mesh, and the set-up peak is no longer set by the tables.
- *The valley is not reproducible to rounding* (found on the way; matters for every valley gate). Default
  tables, starting level moved by 1e-12 m (`VALLEY_PERTURB`, a diagnostic): 56,284 steps (+1.7%), gauge series
  against the record rms 0.6 to 1.5 mm, largest 10 mm. By 1e-9 m: 55,397 steps, rms 0.8 to 5.1, largest 16 mm.
  Store 2 at 2,048 samples: 60,018 steps (+8.5%), rms 1.0 to 2.3, largest 14 mm; gauge peaks within 2 mm. So a
  valley step count within about 10% and gauge series within about 5 mm rms of the record are "the same".
- *Fewer samples* (`--tilt-over k`: storage from samples x k points in place of x 64; the planar table, tensor
  and edge rows untouched; all with store 2; `results_sheet/store_table.py`). Difference from the record:

  | samples | bare slopes | ditches 0.6 L/s/m | ditches 3.4 | valley steps, gauge rms against the record, peaks | ms a step |
  |---|---|---|---|---|---|
  | 2,048 | 0.0000 | 0.0000 | 0.0000 | 60,018; 1.0 to 2.3 mm; peaks within 2 mm | 5.76 |
  | 1,024 | 0.0000 | +0.043 mm (0.13%) | -0.085 (0.13%) | 53,161; 1.0 to 3.3; within 3 | 5.06 |
  | 512 | 0.0000 | +0.121 (0.36%) | -0.209 (0.31%) | 51,287; 2.6 to 10.7; up to 12 | 4.88 |
  | 256 | 0.0000 | +0.047 | -0.289 (0.43%) | 51,132; 8.7 to 23.7; up to 15 | 4.39 |
  | 128 | 0.0000 | -1.862 (5.5%) | -2.735 (4.0%) | 50,899; 32 to 78; up to 55 | 4.31 |

  Ditch plane, 1.8 mm/h alone (its own count is 8,192; `store_s2`, `store_s2o16`, `store_s2o4`):

  | samples | free ditches at x 37, mean diff | backed-up | y 975 | held m3 | steady, steps | ms a step | sample arrays a cell |
  |---|---|---|---|---|---|---|---|
  | 8,192 | 143.5 mm, -20.4 | +0.1 | 179.3 | 7,729.7 | 12.00 h, 276,530 | 6.3 | 393 kB |
  | 2,048 | 143.9, -20.1 | +0.3 | 178.8 | 7,835.3 (+1.4%) | 12.25 h, 282,307 | 4.9 | 103 kB |
  | 512 | 144.5, -19.6 | +0.4 | 178.8 | 7,917.1 (+2.4%) | 12.42 h, 286,149 | 4.5 | 26 kB |

  The ditch-depth score moves by 0.4 mm at 2,048 and 1.0 mm at 512 (of a 19 mm shortfall); the held volume,
  which is mostly ditch water, by 1.4% and 2.4%.

  Bare slopes do not care (their bed is the plane). With ditches the figures move at the first halving: the
  ditch is 3% of the cell and the samples are its quadrature. 1,024 is inside the valley's noise and 0.13% on
  the ditch slopes; 512 is outside on the valley; 128 is wrong. Static (`results_sheet/group_static.py`): the
  level at a given volume in a ditch cell differs by 1 to 4 mm between 2,048 / 4,096 and 8,192 samples, so the
  present counts are themselves a quadrature of that quality.
- *Groups in place of samples (static only, not built).* The 8,192 samples of a cell in K weighted groups (bins
  of the bed in the plane's frame cut at walls, then bins of the rise, so bed and rise stay paired for any
  alpha) give the level within 0.001 mm (slope ditch cell) and 0.15 mm (ditch plane cell) of all 8,192 with
  128 groups, at alpha 0, 0.5 and 1: better than 4,096 raw samples at 1/30 of the storage. On a smooth rough
  bed with no walls 250 groups are only as good as 2,048 raw samples (2 to 4 mm), mostly in the first 5 mm of
  water. It needs weighted kernels (`tilt_sorted`, `tilt_invert`, `tilt_kbins` take equal samples), which
  changes how the storage is formed: not done.
- *Not built, with reasons:* float32 (would halve it; the running sums need levels relative to the cell's
  lowest point first); sample count by relief (a cell whose bed is its plane has an analytic storage and
  needs no samples; only the bare slope's cells are like that); a ragged `kb` (the padding is small once only planar cells are held).
  Dropping the 32-sample planar table would save 1.4 kB a cell (about 1%) and change the friction (it gives the
  tensor's shape, the conveyance the floor is compared with, the edge clamp and the other cells' storage): no.
- *Gate for the reduced version (`--tilt-store 2`, samples unchanged):* kernel check passed; slopes and valley
  above; ditch plane 1.8 / 3.6 (`store_s2` against `wm_kcf1_tilt50`): 720,541 steps (the same number), held
  7,729.67 / 13,285.01 m3 (equal to 1e-11), the ditch-depth score equal in every figure (free 143.5 and 204.0
  mm, backed-up +0.1 and +15.5, y 975 179.3 and 252.6), 5,122 s against 4,867 (the 1.8 stage 1,748 against
  1,774: no cost within the noise of a shared machine). Its tables: 393 kB a cell in place of about 730 (the
  ditch plane's 8,192 samples). The 16 lake cases (`lake_rest_store_s2.jsonl`, `results_sheet/lake_cmp.py`):
  step counts equal in all 16, speed in the last 10 min equal to four figures in the 12 with a pond edge
  (largest relative difference 5e-5) and 1e-13 in the four all-wet ones. **Gate passed; `--tilt-store 2` is the
  default since 2026-12-06** (Stephen, relayed; `mixed_cells.TILT_STORE` and the four runners; 0 and 1 stay
  selectable; a run with `--tilt-sheet` or `MIXED_KC_CHECK` falls back to 0 and says so). After the change:
  kernel check passed, ditches 0.6 L/s/m 33.9314 mm in 27,661 steps. Sample counts stay as they are; weighted
  groups deferred (Stephen).
- *Lake at 256 samples* (`lake_rest_store_s2o8.jsonl`): step counts equal; without ditches within 10%; with
  ditches the residual at 24 h is 1.5 to 3.2 times the default's (slope 0.001: 1.26e-6 / 8.6e-7 / 7.5e-7
  against 3.9e-7 / 4.2e-7 / 4.9e-7; slope 0.01, shoreline 190: 4.4e-6 against 1.7e-6).

**16. Ditch slope from the cell's own bed; the ditch below the north wall (2026-12-05, evening).**

- *North-wall ditch: not a boundary effect; the rows of cells give it half a row more rain.* With
  `--ditch-rows` each row of cells holds one ditch along its middle (row y 962.5 to 987.5 holds the ditch at
  975) and a cell's rain goes to its own low point, whichever side of the ditch it fell on. Every ditch so
  gets a 25 m strip, but the half row y 987.5 to 1000 has no ditch and drains south into the 975 row: that
  ditch gets 37.5 m. `lowrain_hand.py wm_kcf1_tilt50 1.8 975`: 17.3 L/s at the mouth where the rain upstream
  of a 25 m strip is 12.4 (x 1.40); ditch 950 carries 12.3. Depth x 1.40^0.6 = 1.22; measured 179.3 / 143.3 =
  1.25. In the reference the land north of each ditch drains to it and the 975 ditch has 25 m like the others
  (163.9 against 162.1 mm). The same amount is missing at the south wall. It is the sheet a one-level cell
  cannot route (accepted, item 14), seen at the edge of the pattern; no repair proposed.
- *`--ditch-slope 3, 4`* (off by default): as 1, 2 with the direction from the cell's bed. The storage samples
  more than 0.1 m below the cell's ground (median of the bed in the plane's frame) are the low ground; the
  direction is the principal axis of their positions, the elongation the ratio of the two principal spreads.
  "Holds a ditch": a low subface on an edge (as before) AND low ground at most half the cell AND elongation at
  least 3 (`DITCH_ELONG`). Slope and lake tests: the same 166 / 150 cells as form 1, direction x to three
  decimals, elongation 15 to 32 (so form 3 = form 1 there). Ditch plane: 1,886 of the 1,925 (39 short cells at
  the mouths drop out, elongation under 3). Valley: 48 of the 222 bank cells stay marked (elongation 3.3 to
  15), with their own directions.
- *Forms 3 and 4, results (overnight).* Ditch plane (`ds3_tilt50`, `ds4_tilt50`): the two are equal in every
  figure (the ditches never fill above the plane, so "only below the plane" changes nothing there) and equal
  to form 1 within 0.2 mm: free ditches 160.8 mm at 1.8 (162.2), 222.4 at 3.6 (224.9); backed-up +3.2 and
  +17.7; held 8,005 / 13,368; 706,473 steps. Form 4 slopes: the six figures equal to the default's to four
  decimals (one step count 27,695 for 27,661). Form 4 lake (`lake_rest_ds4.jsonl`): the 8 cases without
  ditches equal; with ditches the residual is back at the default's: slope 0.001 3.9e-7 / 4.1e-7 / 4.9e-7
  (default 3.9e-7 / 4.2e-7 / 4.9e-7; form 1 was 1.9e-6); slope 0.01 1.28e-2 / 2.3e-4 (the default's two
  unsteady cases, 2.09e-2 / 4.1e-4) and 1.68e-6 (1.70e-6). **Valley: both fail**: form 3 174,631 steps
  (smallest 0.016 s), form 4 179,153 (0.017 s), record 55,321; gauge series 12 to 41 mm rms from the record.
- *Why (`ds4_probe`, `--dt-probe 0.1`, 15 min of base flow, 13,635 steps where the default takes about
  2,300).* 77% of the small steps are set by two marked cells (2410, 1138) and most of the rest by their
  neighbours. They are planar cells 12 to 15 m off the centreline that hold a strip of the river's margin along
  one edge (low ground 19 to 36% of the cell, elongation 4 to 7): a film of 1 to 3 mm, while the river cell
  across that edge stands 0.2 to 0.6 m higher in level. That neighbour is nearly square to the "ditch", but
  not exactly, and the least-squares slope along the ditch took its level difference over a short distance.
- *Form 5 = form 4 with only the neighbours along the ditch* (`DITCH_ALONG` 0.7): a neighbour takes part in
  the slope only if the edge to it has a low subface AND it lies within 45 degrees of the ditch's direction;
  a cell with no such neighbour is not marked. Valley: 42 of the 48 stay marked (30 with one such neighbour,
  12 with two). Ditch plane: 1,884 of 1,886 (202 with one, 1,682 with two). Lake and slope tests: all ditch
  cells, as before. **Valley (`ds5_a500`): 61,992 steps (+12.1%), mean step 0.319 s (0.358), smallest 0.077
  (0.134); gauge series 1.8 to 7.2 mm rms from the record (gauge 2 over the 5 mm tolerance), peaks within 6
  mm.** Just outside the restated tolerance, not the collapse: about 15% more steps through base flow and
  4,000 more in the last half hour, the flood itself step for step.
  - Slopes (`slope_ds5.jsonl`): the six figures equal to the default's to four decimals (as form 4).
  - Lake, the 8 cases with ditches (`lake_rest_ds5.jsonl`; the 8 without have no marked cell): as form 4, at
    the default's rate: slope 0.001 3.9e-7 / 4.1e-7 / 4.9e-7 / 6e-14; slope 0.01 1.28e-2 / 2.3e-4 / 1.68e-6 /
    1e-13; step counts equal.
  - Ditch plane (`ds5_tilt50`): free ditches 160.9 mm at 1.8 mm/h (162.2; default 143.5), mean -2.3; one free
    ditch at 3.6 223.1 (224.9; 204.0); backed-up +2.6 and +17.7; held 7,992 / 13,368; 709,915 steps, 4,698 s.
  - **Where it stands:** form 5 is the form to keep (off by default). It passes kernel check, slopes, lake and
    ditch plane, and takes the valley from 179,153 steps to 61,992, 2 points outside the 10% tolerance. Not
    tried: requiring two neighbours along the ditch (a ditch that passes through); it would leave 12 valley
    cells but drop the 202 mouth and head cells of the ditch plane, where the staircase is largest.

**Uncommitted** (last commit 5c5a71f3): `mixed_cells.py`, `mixed_flux.c`, `sheet_slope.py`, `ditch_plane.py`,
`lake_rest.py` (new), `valley_mixed.py` (new), `results_valley/` (untracked, not gitignored), this board, the agent definition; `local_implicit_1d.py` and `results_local_implicit/` are
another agent's; `slope_ref_gvf.py` and `slope_ref_std.py` (new, 2026-12-05). Analysis scripts in `results_ditch/` (gitignored): `lowrain_hand.py`, `ditch_by_ditch.py`, `sheet_strip_std.py`. `mixed_flux.c` carries a diagnostic global `mixed_debug` (0 in every run of record but `pool_v1`).

## Runs in progress

2026-12-07 02:05: no Towradgi run in progress (GPU free). Finished 2026-12-07, all standard runs on the GPU (`results_towradgi/scores_table.txt`, `channel_std.py`, `dt_log.py`, `dt_map.py`):
- `std_x0p5` (baseline TOML x0.5, ader2, 505,112 cells, 15,785 s): marks -0.170 / 0.319 / 0.389, 28 / 34 within 0.3 / 0.5 m; gauge 4.16 m at 11.25 h, 3.3 m at 10.61 h; area > 0.3 m 0.726 km2. Minus baseline: stream points -0.031 (farther half -0.048), beside the marks -0.004, at the marks -0.009. Convergence at the stream points x4 +0.149, x3 +0.106, x2 +0.048, x1 0, x0.5 -0.031: about linear in cell edge, so the baseline reads about 0.11 m high there by extrapolation (0.03 m confirmed); at and beside the marks it is converged to 0.01 m. Of subI's -0.141 at the stream points, 0.03 m is the baseline's for certain and up to 0.11 m by extrapolation; the -0.25 m at the marks is not the baseline's, and neither is the 15 minute early peak.
- `std_x3_de0lf` (x3 first order, low_froude 1; 1,368 s): stream points +0.175 against +0.263 with low_froude 0 and +0.106 second order; marks -0.076 / 0.265 / 0.321; gauge 4.05 m. low_froude matters by 0.09 m; first order as the subgrid runs use it costs +0.07 m at x3, not +0.16.
- Size-field standard meshes (`sf_mesh.py`, `go_stdsf.sh`; creek-bank cell area from the std_x3 peak wave speed, floodplain doubled where slow, 8 riverwall breaklines, lowest angle 28.0 deg). Where x3 and x4 set the step: ordinary creek-bank cells (9 to 12 m2) in the main stem, 3 to 5 m deep, wave speed 8 to 11 m/s; no slivers. `std_sf15` 89,959 cells, 1,135 s, dt through the peak typical 0.162 smallest 0.150 (x3 0.105 / 0.073, x4 0.137 / 0.111); marks +0.042 / 0.306 / 0.410, 28 / 40, 1 dry; gauge 4.23 m at 11.25 h, 3.3 m at 10.57 h, rms 0.82; area 0.834 km2; stream points +0.208. `std_sf20` 82,199 cells, 963 s, dt 0.174 / 0.146; marks -0.004 / 0.273 / 0.337, 31 / 39, 0 dry; gauge 4.22 m, 10.57 h, rms 0.94; area 0.862 km2; stream points +0.299. Outcome: grading doubles the smallest step at equal cells (wall -29% against x3), but the gain comes from coarse cells in the deep main stem and the lower creek rises (beside the lower marks +0.31 and +0.46 m, gauge rms 0.82 and 0.94 against 0.50); x4 costs the same wall as sf15 and is nearer the baseline. Relaxing the worst cells (relax_passes 30) broke the 28 deg limit (lowest 14 deg), not used.
Three chains (2026-12-05 22:30), two simulations at a time:
2026-12-07 22:50, Towradgi mark gap (existing runs; `results_towradgi/mark_downscale.py`, `floodplain_diag.py`, `section_q.py`, `.txt` and `fp_*.png`, `section_q.png` beside them): not a reading problem (nearest wet pixel within 10 m: subA -0.344, supplied -0.163; 0.08 m of 0.15 m recovered) and not bank exchange (creek and floodplain low together; at 33 marks -0.128 with -0.100 in the creek beside). Discharge from the structure logs (60 s / 180 s), subI (supplied inverts) against supplied at the four main-stem bridges: peak Q within 5% (120 / 127, 202 / 204, 159 / 164, 123 / 118 m3/s), 3 to 5 min earlier, volume passed +17 to 20% by 6 h, +7 to 9% by 11 h, equal by 24 h. So no higher peak flow; water arrives earlier in the early event. Channel level deficit, subI: Q1 -0.06, Q2 -0.08 (inside the supplied model's own resolution error), Q3 -0.14, Q4 -0.22. subA's DEM inverts pass far more through some culverts (Towradgi Meadow St 43.7 against 25.8 m3/s; branch 5 Northern Distributor 281 against 2 ML; Collins St 243 against 18 ML) and make the -0.4 m pools near Meadow St; with the supplied inverts those structures match: subI, not subA, is the run to compare. Discharge from sww centroid momentum on a line is good on the supplied mesh (within 3% of the structure log) and poor on subgrid cells (-9 to +34%).
- tmux `storec` (`results_ditch/go_store_c.sh`): the 16 lake cases with `--tilt-store 2`
  (`results_sheet/lake_rest_store_s2.jsonl`, the last piece of item 15's gate), then with 256 samples
  (`lake_rest_store_s2o8.jsonl`); ends about 00:20 with `results_ditch/FINISHED_STORE_C`. Then
  `python results_sheet/lake_cmp.py store_s2 store_s2o8` (each case against `lake_rest_wm_default.jsonl`).
- tmux `ds34` (`results_ditch/go_ds34.sh`), starts when `ds1_tilt50_72` ends: valley `ds3_a500`, `ds4_a500`
  (30 min wall cap each; `results_ditch/FINISHED_DS34_VALLEY`; `python results_valley/compare_valley.py
  ds3_a500 wm_kcf1_ts0_a500`, step count within 10% is a pass, item 15); form 4 slopes and 16 lake cases
  (`results_sheet/slope_ds4.jsonl`, `lake_rest_ds4.jsonl`, `FINISHED_DS4_LAKE`; `lake_cmp.py ds4`, and against
  `lake_rest_ds1.jsonl` for the settling rate); ditch plane `ds3_tilt50`, `ds4_tilt50` (the "ditch depths"
  lines of their logs; `results_ditch/FINISHED_DS34`), about 03:30.
- `ds1_tilt50_72` (tmux `ds1rest`; ditch plane 7.2 mm/h with `--ditch-slope 1`, as `wm_kcf1_tilt50_72`; started 2026-12-05 18:02, expected about 22:30; `results_ditch/FINISHED_ds1_tilt50_72`). When done: the "ditch depths" line of `results_ditch/log_ds1_tilt50_72.txt`, then `python results_ditch/analysis_east_strip_flux.py wm_kcf1_tilt50_72 ds1_tilt50_72` and `analysis_strip_level.py` with the same names; record in item 14.

## Queue

0k. *(Answered 2026-12-06: parked. Form 5 stays the flag's form, off by default; tolerance unchanged; the 42 valley cells not probed.)* **Stephen's call (item 16):** `--ditch-slope 5` (neighbours along the ditch only) passes slopes, lake and
   ditch plane and brings the valley to 61,992 steps (+12%, gauge 2 at 7 mm rms): just outside the tolerance.
   Accept it as the flag's form, or keep the flag a ditch-plane experiment? The 42 valley cells still marked
   could be probed further (15% more steps in base flow, 4,000 in the last half hour).
0j. *(Answered 2026-12-06: store 2 the default; sample counts stay; groups deferred; valley tolerance restated; no change to the planar rule on real terrain; ditch slope form 4 kept off by default, tighten its test for the valley, item 16.)* **Stephen's call (item 15):** (i) `--tilt-store 2` as the default table form? It is the same numbers to
   rounding at two thirds of the storage a planar cell and none for the others, and removes the set-up peak;
   lake cases still running. (ii) The sample count: 1,024 is inside the valley's noise and 0.13% on the ditch
   slopes; the ditch plane at 2,048 in place of 8,192 moves the ditch depths 0.4 mm and the held volume 1.4%
   and is 22% cheaper a step. Keep the counts, or lower them? (iii) Weighted groups in place of samples (128
   groups reproduce 8,192 samples to 0.15 mm on ditch cells): it needs weighted storage kernels, a change to how
   the storage is formed; build it behind a flag? (iv) The valley's step count and gauges are not reproducible
   to rounding (2 to 9% in steps, 1 to 5 mm rms): restate the valley gate with that tolerance?
0i. *(Answered 2026-12-05 evening: keep as an experiment, direction from the bed and mode 2 to try; diagnose the north wall; item 16.)* **Stephen's call (item 14):** (i) `--ditch-slope 1` repairs the free ditches (160.7 of 162.2 mm; level term
   gone along the ditch) at no cost and leaves the slopes alone, but the lake with ditches settles 4 to 5 times
   more slowly (still falling at 96 h) and the valley fails the step gate because its "holds a ditch" test and
   direction do not belong there. Keep it as an experiment for cells with a given ditch direction, and next
   (a) restrict it to cells whose water is in the ditch and connected along it (mode 2, coded, not run), and
   (b) take the direction from the cell's bed (queue 6) before any valley or real-terrain use? (ii) The ditch
   below the north wall stands 15 to 43 mm high in every run: diagnose? (iii) The backed-up ditches at 3.6
   mm/h (+18 mm) are the east strip of item 4, still open.
0h. *(Answered 2026-12-05: (i) ditch depth; (ii) behind a flag; (iii) accept for now; item 14.)* **Stephen's call (item 13):** (i) The ditch plane's low-rain figures of record: replace the band 5.455 / 9.786
   by the reference's ditches plus the kinematic sheet (about 6.27 / 10.91), or rerun the reference with ground
   rows of 0.15 m (about 16 times the cells), or score low rain on ditch depth alone (162.1 mm free ditch at
   x 37)? (ii) The staircase along a ditch (queue 2): a level reconstructed along the ditch in one-level cells
   that hold one is a change to how the flux is formed, so it waits for his yes; 20 m cells give 156.5 of 162.1
   mm without it. (iii) The sheet a cell at alpha 0 cannot hold (about 1 mm of 6.3 at 1.8 mm/h): accept as the
   cell's limit at low rain, or reopen a store for it (the pool-and-sheet cell failed the lake on 2026-12-03)?
0g. *(Answered 2026-12-05: (i) yes, the default; (ii) not answered, the tensor stays as it is; (iii) the low-rain band next; item 13.)* **Stephen's call (item 12):** (i) `--wall-mirror normal` as the default? It repairs the gradient of boundary
   cells (bare slope 18.30 against Manning 18.30, ditches within 1% of the curve), leaves lake, valley and the
   ditch plane at low rain where they were, and is one line. (ii) With it the ditch slope puts floor 0.5 on the
   curve at 0.6 L/s/m and floor 1 0.6% low (0.4% high against 1.0% at 3.4): keep floor 1? Its error is the
   tensor's shape being a ratio to the table's conveyance; a tensor from the same samples would remove it (a
   change to the friction, his call). (iii) Open: the `--dx 25` mesh's wall cells holding a ditch (3.3% low);
   the ditch plane's low-rain band (4.66 against 5.455), now known not to be the walls.
0f. *(Answered 2026-12-05: floor 1 the default with the table, sheet rule off, deficit next, 7.2 mm/h run; item 12.)* **Stephen's call (item 11):** (i) floor 1 or 0.5: floor 1 meets the valley step gate in every mode and leaves
   lake and ditch plane alone, at 0.5% on the ditch slope and +40% cost where many cells tilt (until a table is
   built); the slope cannot choose between them, both being 8% low at 0.6 L/s/m. (ii) With floor 1, is the sheet
   rule (mode 3) still wanted? It is not needed for the step. (iii) Next question proposed: why the planar cell
   holding a ditch has a sheet of 15.5 mm where the backwater curve has 18.1 (find where first: one cell's
   fluxes and friction by hand at the steady state). (iv) Ditch plane 7.2 mm/h at floor 1 (3.7 h) if wanted.
0e. *(Answered 2026-12-05: floor 1 first, momentum cap in reserve; item 11.)* **Stephen's call (item 10):** the approved edge cap on the discharge binds in steady flow (ditch cells beside
   the strip, strip cells, valley centreline cells) and is not applied. Choices: (i) apply the momentum form
   behind the flag and run the gate (it does not bind in steady flow in the counts and binds in the film
   steps); (ii) a floor between 0.5 and 1, or floor 1 only where the cell holds no sheet, since floor 1 meets the
   valley step gate but costs 0.5% on the ditch slope; (iii) fix at the source: conveyance of the wet part for
   the subface velocity. Mode 3 cheap form is ready as the candidate (flag still off).
0d. *(Answered 2026-12-04: yes to both; outcome in item 10.)* **Stephen's call (item 9):** the sign-flipping film is the cell's own advective flux read at deep subfaces on
   an edge (conveyance shared over the cell's area, the wet part a corner); the tilt cell's alpha switching sets
   it off, `--tilt-sheet 3` removes most of that (426 to 5 small steps) but not the term. Wanted: a yes or no to
   the edge ceiling on the shares (item 9, last bullet), a change to how the flux is formed. If yes: code it behind
   a flag, count how often it binds on the ditch slope and ditch plane, then the gate. Also: mode 3 in place of
   mode 2 as the candidate (it needs the cheap form first).
0c. **Stephen's call (items 7 and 8):** (i) `--tilt-sheet 2` with the ground fit: keep as the candidate rule (flag
   still off)? It moves the ditch plane by 0.12% and two lake residuals by 0.5 and 2%. (ii) Next for it: the film
   whose momentum changes sign every step beside a river cell (cell 1804; also 2325 and 738 in mode 0), the last
   thing between it and the gate. (iii) The valley's standard is now `level_a500_s2048`; is a finer reference
   wanted before chasing the 30 to 50 mm left? Strip cells of the ditch plane: untouched, as asked.
0b. *(Answered 2026-12-04: options i and ii taken, items 7 and 8.)* The ground fit passes the regression set and keeps ditch cells planar, but on
   the valley it is level with the one-level cell at equal samples, not better, at twice the steps, and fails
   the gate as written (rms against the 32-sample run, -72 mm at gauge 4, 13 steps under 0.05 s). Options: (i)
   accept the like-for-like control as the gate and chase the three differences (gauge 4, small steps beside
   the river, step count); (ii) change the one-sided neighbour rule for alpha so that a film cell is not a
   neighbour (the recession trigger); (iii) both. Also his: the strip cells of the ditch plane under the rule.
0a. **Stephen's call (valley, item 5):** the plane-fit rule he approved on 2026-12-04 (relayed) does not work and
   is on hold. The collapse is fixed by `MIXED_KC_FLOOR=0.5` (item 5); whether it becomes the default is his
   call. Every cell planar then runs but is poor (70 to 237 mm rms), so a rule is still needed and the fit does
   not give one. Candidates: a plane fitted to the ground with the channel left out; or planar only where the
   cell's low part is a small share AND the neighbours' water is not below the plane (a state test, not a
   geometry test). Also look at why alpha rises in channel cells in base flow.
0. **Stephen's call (corner, item 4):** (a) done for both cells: the sawtooth is the stub; the corner rise, the
   15.5 m cells' rise, the excess exchange over y 65 to 215 and the 13% surplus entering at y 800 to 1000 are not. (b) the design question is how a cell that holds a channel and dead
   water beside it carries the channel's velocity (q over the channel's own depth, as the split does at edges).
   The level-difference term on bank edges is the other half: the same term as the low-rain shortfall (queue 2)
   and the thin-layer result. Also his: channel-only corner cells (queue 4), the rotated ditch plane.
1. Planar cell, all-wet lake with ditches: jump from 1e-14 to 3e-6 m/s at 84 h with any share. Find the term.
2. Level-difference term along a ditch (low rain): the ditch level reconstructed along the ditch.
3. Tables: 128 samples a cell lose up to a sample group of ditch; sample the ditch exactly or check 256, 512.
4. Outlet corner: channel-only corner cells (drop `--wide-corner`); needs the bank edges inside the corner
   square to take the ground side's bed. Compare `planar50brk_paths_fix_72`.
5. One-level cells, slope 0.01 with ditches, shorelines 179 to 185: linearly unstable at rest (above); it comes
   with the subfaces at the bed's steps. Matters for the production scheme.
6. Rotated full ditch plane; the ditch direction from the cell's bed (given by hand now).
7. Real-terrain tests (Lismore, Serna) once the algorithm is settled; results stay local.

## Test ladder and reference figures

Ditch plane (`ditch_plane.py`): 1000 m square falling south at 0.001, level E-W ditches 0.8 m by 0.5 m every
25 m, channels along the south and east. Coarse mesh `--cell 50 --strip 5 --size-field --chan 12.5 --wide-corner
--ditch-rows`, 2,998 triangles.

- **Low rain (1.8, 3.6 mm/h):** each ditch carries the rain upstream of it. At 1.8 the ditches above about y 550
  fall free into the east channel (critical depth 29 mm at the mouth) and those below are backed up by it; at
  3.6 only those above about y 850 fall free. **The reference's sheet between the ditches is not converged (item 13):** 0.248 /
  0.483 mm in the band where the kinematic sheet is 1.062 / 1.610, so the band of record 5.455 / 9.786 should
  read about 6.27 / 10.91 (reference ditches 5.205 / 9.298 plus the kinematic sheet). Compare ditch depths, not
  the band, until the sheet is settled. Ditch depth by the backwater curve 163 mm at
  x 150 m; reference 162.0. Water held, y 500 to 900, x 100 to 200: reference 5.455 mm (ditch 5.207, sheet
  0.248); planar with breaks 4.605 before fix 2 and 4.401 after, 256 equal 5.126 (before), one level 4.891.
- **7.2 mm/h, steady:** east channel by edge fluxes across the strip x > 995 (scratchpad `flux.py`), reference
  1.050 / 0.864 / 0.818 / 0.823 / 0.851 / 0.915 m3/s at y 15 / 37.5 / 62.5 / 87.5 / 112.5 / 162.5;
  `planar50brk_paths_flux_72` -6.2 / -8.3 / -7.2 / -6.7 / -5.1 / -5.7%, within 1% for y 212 to 412. Strip level
  above the reference channel 28 / 16 / 10 / 6 mm for y 5-25 / 25-50 / 50-75 / 75-100. Held 34,063 m3
  reference.

Bare slope (`sheet_slope.py`, 166 cells, rows 25 m): with ditches, reference **34.13 / 67.39 mm** at 0.6 / 3.4 L/s/m
by the backwater curve (`slope_ref_gvf.py`, 2026-12-05; the 31.90 / 67.8 quoted until then were an unconverged
standard run, item 11); default cell at floor 1 31.278 / 65.606, with `--wall-mirror normal` 33.931 / 67.661 and
bare 18.298 / 51.875 (item 12),
planar 31.26 / 65.31, one level 16.27 / 21.03. Without ditches, Manning 18.30 / 51.82, planar 17.51 / 50.93,
standard cells of the mixed kernel 17.25 / 50.73, production standard solver 18.21 / 51.69.

Lake at rest (`lake_rest.py`, same mesh, walls all round, 24 h; shoreline at y; `results_sheet/lake_rest.jsonl`).
One level (control), speed in the last 10 minutes (m/s) at shorelines 180 / 187.5 / 190 / 195: slope 0.001 2e-7 /
2e-7 / 3e-7 / 1e-14, with ditches 4e-7 / 4e-7 / 4e-7 / 6e-14; slope 0.01 2e-7 / 2e-7 / 5e-7 / 2e-13, with ditches
2.1e-2 / 4e-4 / 2e-6 / 4e-14. Plain planar cell: 3e-4 to 0.29 wherever the shoreline row is partly wet. The tables
for the planar cell, the three blends and the pool-and-sheet cell are in `results_sheet/lake_rest*.jsonl`.

Valley (`valley_mixed.py --kind planar --planar-cells ground --area 500`, 3,082 cells): run of record
`wm_kcf1_ts0_a500`, 55,321 steps, mean step 0.358 s, smallest 0.134; gauge rms against the reference 25 / 36 /
39 / 54 / 54 mm, peaks -17 / -12 / -35 / -45 / -43. **Tolerance (Stephen, relayed 2026-12-06): a step count
within 10% and gauge series within 5 mm rms of the record count as the same** (the run is not reproducible to
rounding, item 15). Score with `results_valley/compare_valley.py NAME wm_kcf1_ts0_a500`.

## Traps

- The valley run is not reproducible to rounding: a starting level moved by 1e-12 m changes the step count by 2% and the gauges by 1 to 1.5 mm rms (10 mm at worst); a rounding-level change of the tables gave +8.5% steps (item 15). Do not read a valley difference smaller than that.
- The default cell's tables hold 2,048 samples (8,192 on the ditch plane: `--samples 128` x 64) in 11 arrays for every cell, planar or not, 188 kB a cell and more; `--tilt-store 2` holds them for planar cells only (item 15).
- With `--ditch-rows` the top ditch (y 975) collects the half row above it as well: 1.4 times the discharge, 16 to 43 mm deeper than the reference. Leave it out of scores (item 16).
- `--ditch-slope` 1 to 4 on the valley mark river-margin cells and take a slope from the river cell beside them: 3 to 4 times the steps (items 14, 16). Use form 5.
- The ditch plane reference (standard solver, ground cells 1 to 8 m2) carries its sheet by the level term: own
  discharge 11 to 18% of the rain upstream, depth a quarter of Manning's (item 13). Its ditch depths are good
  (162.0 against 163 by the backwater curve); its held volume and band figures are low by the sheet.
- At 3.6 mm/h the band agrees with the reference by cancellation: backed-up ditches 15 to 24 mm high (the east
  strip stands 17 to 22 mm above the reference channel), free ditches 16 mm low, no sheet.

- The slope test's side walls: with the point image (the default) the half cells at the walls pass water by the
  level term and, with ditches, drain the whole 200 m width (item 12). A deficit on that test is the walls first.
- `--kc-floor 0.5` no longer repeats the valley runs of 2026-12-04 step for step (the pass is grouped); use
  `MIXED_KC_SLOW=1` for that.

- The standard solver is not a reference to 0.5% where the bed steps (ditch slope, item 11): rows of 12 m gave
  a sheet 12% thin and looked settled; use `slope_ref_gvf.py` there.

- Runs compared at different `edge_nsub` (64 against 256) cost half a day on 2026-12-01. Check `summary.json`.
- Runs before and after fixes 1 and 2 (2026-12-02 23:30) are not like for like at low rain or on bare ground.
- The "east share" printed in the logs is not measured the same way in the reference at 7.2 mm/h. Use the
  columns of `sections.csv`, or better the edge fluxes.
- `gpu_flux_function_central` rescales a side's discharge by hL/hle; a fixed share must use the side's own depth
  on the subface (hle/own), bounded by (own/dref)^(5/3).
- For an edge of one subface, the neighbour's position along the edge is `-sl`, not from `nsub-1`.
- The log line "Tables: ... no tensor" refers to `--tensor` only; planar runs build their own strip tensor.
- Ditch-plane mesh: `--corner-parts 5` or 6 puts nodes on the ditches; equal parts of 3.1 m leave 5 to 9 m2
  ground cells at each ditch mouth where the ditch is a third of the cell and `fit_planes` returns a plane
  tilted at 0.3. Use `--corner-gap` and check the "planes within" line of the log.
- A mesh with negative coordinates is moved by anuga (`geo_reference`); `domain.nodes` are then relative.
- A lake test that passes for an hour proves little: the growth with ditches showed after 12 h.
- The domain's boundary flux integral is taken before the draining limiter. For a volume budget use
  `Mixed_cells.boundary_volume`.
- A dry level cell's level is the mean of its lowest sample group, above the lowest point of its edges: edge beds
  must be clamped or lifted to it or the cell presses on its neighbour.
- A chain of runs started from a script picks up edits to the modules between runs. Stop it before editing.
- On the ditch plane the across share matters only where water stands above a cell's plane: at 1.8 and 3.6 mm/h
  nowhere. A change to it cannot be tested there at low rain.
- The friction slope for theta or omega must come from the tensor it is defined on: the blended conveyance
  holds the ditch's and gives a slope near zero for anything crossing it.
- `lake_rest.py` at 24 h misses the planar cell's late jump (84 h). Run the all-wet case to 96 h.
- `Tilt_tables` with the kernel that reads every sample costs 27 ms a step on the ditch plane (3 for the planar
  cell): cells at alpha 0 or 1 go through the sorted samples (`tilt_sorted`), 5 ms.
- The flux's level-difference term takes the levels, not the depths: cutting a subface depth without its level
  changes the wave speed only.
- A cell can be held dry by its own flux: check a flood-plain cell's depth against its neighbours', not only
  the gauges and the step size (cell 1804, item 9, dry for 49 min beside 54 to 111 mm).
- `--mom-probe` prints 24 kernel lines a step into the log; set `MOM_NO_PRINT=1` for long windows.
- A table of N samples made by grouping bed points is biased high in stage (less storage and conveyance); 32
  samples on the valley hid 30 to 50 mm of error. Compare cells at equal samples, 512 or more a cell there.
- A `tmux new-session` started from `results_sheet/` cannot find `results_sheet/go_*.sh`: start it from the bench.

## Log

- 2026-12-01: mixed-cell prototype committed (5c5a71f3). Planar cells designed and matched on the bare slope. Ditch plane, 64 subfaces: east channel low, the ditch under-resolved at the edges (256 subfaces: 1.8 mm/h held 5.10 mm against 5.45). Subfaces at the bed's steps: 8 an edge run 2.5 times faster than 64 equal ones; 7.2 mm/h east sections 6 to 10% low, held +6.2%.
- 2026-12-02: 256 equal subfaces within 0.6 points of 8 at breaks (15,899 s against 3,083 s): edge resolution ruled out for the east-low pattern. Tensor friction coupling choked ditch flow under a crossing sheet; Stephen chose `paths`. East channel by edge fluxes: low 5 to 8% below y 200 only; strip 15 to 28 mm high in its lowest 100 m.
- 2026-12-02: one ditch edge taken apart by hand (1.8 mm/h): hand total equals the kernel's flux to 5 figures; shortfall is sheet storage 0.25 mm, tables 0.16 mm, ditch level 0.44 mm (level-difference term 3 to 23% of the discharge, growing east).
- 2026-12-02: `lake_rest.py` written; faults 1 and 2 found and fixed; with them planar cells fail the lake wherever the shoreline row is partly wet. Bare plane 17.51 / 50.93 against Manning 18.30 / 51.82 (23.51 / 56.90 before fix 2); tilted mesh 34.14 / 67.64, free mesh 32.06 / 66.02, turned 30 degrees 31.26 / 65.26.
- 2026-12-03: `planar50brk_paths_corner8_72`: shorter strip cells do not lift the east channel below y 200; corner cells suspected. Fixes 1 and 2 change little outside low rain: `planar50brk_paths_fix_72` east strip -6.3 / -8.5 / -7.2 / -6.7 / -5.0 / -5.6%, held 35,652 m3 (+4.7%); low rain band 4.40 mm at 1.8 mm/h (reference 5.46) and 9.27 at 3.6 (9.79), whole plane 7,486 and 13,107 m3.
- 2026-12-03: option 1 (blend by the friction slope) prototyped. Lake at rest without ditches equals the control (8 cases); with ditches at slope 0.001 currents of 4e-3 to 1.6e-2 m/s, traced to the fixed share across ditches, not to theta (theta 0 gives the same; share by conveyance gives rest, for the planar cell too). Bare plane 17.53 / 49.86 mm, theta 1. Slope with ditches at 0.6 L/s/m 16.30 mm, theta 0.008: fails. Ditch plane not run.
- 2026-12-03: across share by the friction slope (`--split-rule friction`). Rest state with the fixed share is linearly unstable (+2.48e-4 1/s, measured 2.3e-4). New rule: all-wet lakes rest, slope with ditches 31.43 / 66.00 (fixed 31.26 / 65.31), turned 31.43 / 65.81, bare plane 17.53 / 50.95. Partly wet shorelines unchanged (3e-4 to 0.29 m/s). Ditch plane: no change at 1.8 / 3.6 mm/h, east strip 1 to 3 points nearer at 7.2, corner level unchanged.
- 2026-12-03: theta from the through-flow: lake fails (theta locks at 1 at partly wet shorelines), slope at 3.4 L/s/m one state 65.10, at 0.6 two states 16.27 / 23.84. Stopped; theta from neighbours is Stephen's decision.
- 2026-12-03: one-level control's unsettled lake mapped: slope 0.01, shorelines 179 to 185, steady to 96 h, 170 times smaller with equal subfaces.
- 2026-12-03: Stephen approved the friction-weighted across share as the default (`--split-rule friction` in `lake_rest.py`, `sheet_slope.py`, `ditch_plane.py`, and in `Mixed_cells`). Kernel check passes; bare slope with ditches at 0.6 L/s/m gives 31.43 mm with the defaults. Earlier runs need `--split-rule fixed` to reproduce.
- 2026-12-03: theta from the drop to the downhill neighbour (`--blend-source tailwater`): lake fails at 10 of 12 partly wet cases (3e-4 to 0.15 m/s), all-wet cases and the 96 h case rest. Probe cell runs from theta 0 to 0.95 in 15 min off a 0.03 mm overshoot. Stopped at gate step 2; slope and ditch plane not run.
- 2026-12-03: pool-and-sheet cell (`--pool-sheet`): storage and kernel checks pass; lake at rest fails with the tailwater as proposed (pools 2.44 mm low under wedges, 2e-5 to 3e-2 m/s) and with it taken from the neighbours' pool-equivalent levels (4e-2 to 0.4 m/s, three crashes). Slope with ditches at 0.6 L/s/m: one state, 29.22 mm (planar 31.43). Stopped at gate step 2.
- 2026-12-03: variable-tilt cell (`--var-tilt`): linearised first (lake and sheet fixed points, no growing mode beyond the control's own), then gates 1 to 5 pass: lake equal to the one-level control in 16 cases and at 96 h, bare plane 17.53 / 50.95, ditches 31.43 / 66.00 from dry and from the sheet, turned 31.43 / 65.81.
- 2026-12-03: one-level control at rest is linearly unstable at slope 0.01 with ditches, shorelines 180 (+2.1e-3 1/s) and 187.5 (+3.8e-5 1/s).
- 2026-12-03: variable-tilt cell on the ditch plane: 1.8 / 3.6 mm/h band 4.662 / 9.620 mm (planar 4.401 / 9.270, reference 5.455 / 9.786), whole plane 7,730 / 13,285 m3 (7,486 / 13,107; 8,186 / 13,243). 7.2 mm/h running.
- 2026-12-03: Stelling's thin layer on one-level cells (`--thin-layer`): lake equal to the control; bare plane 3.88 / 12.23 mm against Manning 18.30 / 51.82 (one level 1.13 / 12.20). The cut edge is still a weir (level-difference term 97% of the discharge). Stopped at the bare plane; independent review agrees.
- 2026-12-03: variable-tilt cell, ditch plane 7.2 mm/h (`tilt50_72`): held 35,133 m3 (planar 36,067, reference 34,063); east strip -6.8 / -10.8 / -9.8 / -8.0 / -4.3 / -3.3% (planar -5.2 / -6.2 / -4.3 / -4.9 / -4.7 / -7.0). Ramp 0.05 to 0.3 changes nothing on lake or slope; 0.2 to 0.8 fails the slope with ditches at 0.6 L/s/m (23.22 mm, not steady), as the asked share of 0.62 predicts. Lake start state is not the rest state for the control either (pond fall and early speeds the same).
- 2026-12-04: variable tilt made the bench's default planar cell (Stephen); `--no-var-tilt` reproduces earlier planar runs; defaults confirmed (17.53, 31.43, lake 4.2e-7). Cost alone on the machine 5.68 against 3.09 ms a step. Corner breakdown: the east channel's deficit below y 200 is excess exchange over the bank edges, carried by the level-difference term (variable tilt 0.079 m3/s out at y 65 to 215, planar 0.045; reference total 0.115), where strip cells holding a ditch mouth stand 8 to 21 mm above the reference channel.
- 2026-12-04: valley through the prototype (`valley_mixed.py`): every cell planar fails (variable tilt: time step collapse in base flow; plain planar: 0.24 of 5 m3/s out), the plane fit being wrong in cells that hold the channel. Planar only off the channel: variable tilt within 3 mm and 1 min of the one-level cell at every gauge (peak outflow +0.8% against +1.2%), 4.33 against 1.35 ms a step.
- 2026-12-04: ditches stopped at the bank, plain planar (`nostub_planar_72`): sawtooth at the mouths gone (+21.5 to +1.3 mm at y 175), east strip from -5% to +5% of the reference, corner rise unchanged (26.1 against 28.4 mm).
- 2026-12-04: valley small steps and all-planar collapse are one defect: kernel wave speed 100 to 1e6 m/s in a planar cell holding a film; in plain cells too. Plane-fit rule tried at 0.25 (collapses) and 0.02 (crawls): negative; no indicator separates ditch cells from river-bank cells.
- 2026-12-04: film wave speed traced on single subfaces: conveyance share with a cell conveyance of 0 from the 32-sample planar table (its lowest sample 0.09 to 0.25 m above the water); the q / own-depth guess refuted; no fix made yet.
- 2026-12-04: `MIXED_KC_FLOOR=0.5` fixes the film wave speed: valley planar off the channel, smallest step 0.147 s (was 2.5e-4), gauges within 0.9 mm; every cell planar no longer collapses but is 70 to 237 mm rms from the reference; sheet and lake regression figures unchanged. Guard binds 0.09% by at most 1.5 times: leave off.
- 2026-12-04: ditches stopped at the bank, default cell (`nostub_tilt_72`): sawtooth gone (+17.5 to -6.1 mm at y 175), east strip from -7 to -11% to -4 to +10%, bank exchange y 65 to 215 unchanged (0.194 against 0.192, reference 0.115). Ditch plane 1.8 / 3.6 mm/h with `MIXED_KC_FLOOR=0.5`: unchanged to the digits.
- 2026-12-04: conveyance floor made the default (`--kc-floor 0.5`, Stephen); cost 2 to 3% after limiting the second pass. Alpha in centreline cells: flat planes in base flow, one-sided film neighbours in recession. Ground fit rule on the valley: 26 to 61 mm rms, gate as written not met, equal to the one-level cell with 2,048 samples (30 to 64).
- 2026-12-04: `--tilt-sheet` (a cell with no water above its plane does not tilt): mode 1 fails the valley (gauge 4 peak +137 mm); mode 2 gives rms 27 / 28 / 45 / 59 / 57 against the control's 30 / 31 / 52 / 64 / 60, gauge 4 peak -48 (-72 without, control -42), 66,018 steps (115,333; control 54,808), but 426 steps under 0.05 s at one river cell beside a film. Gate: slopes equal, 14 of 16 lake cases equal and two residuals up 0.5 and 2%, ditch plane 3.6 mm/h held 13,268.50 against 13,285.09 m3. Flag off.
- 2026-12-04: one-level sample series on the valley (8 to 2,048): stage falls with more samples and is converged from 512; the 32-sample run's 10 to 56 mm rms is a cancellation, steady over three layouts; `level_a500_s2048` (30 to 64 mm rms) is the standard to beat.
- 2026-12-04: sign-flipping film diagnosed (`--mom-probe`): the cell's own advective momentum flux through subfaces 0.13 m deep on the bank, in a cell holding 0.3 mm (velocity 44 m/s, edge discharge 8.6 m3/s against 0.037 for the cell; 40 times the cell's momentum a step). Same in cells 2325 and 738 of the run without the sheet rule. It held cell 1804 dry for 49 min. The one-level control has the term but nothing sets it off; alpha switching in the film does. `--tilt-sheet 3` (water above the plane on average): 5 small steps (426), rms 27 / 28 / 46 / 58 / 57, 61,498 steps; step gate still not met (cell 1780, a real sheet). Edge ceiling on the shares proposed, not coded.
- 2026-12-04: mode 3 cheap form equal to the first form to every digit (valley 61,498 steps, six slope figures), 5.10 ms a step alone on the ditch plane against 5.39 for mode 2. Edge cap on the discharge (`--edge-cap`) counted, NOT applied: binds in steady flow (ditch plane: 107 to 111 ditch cells at 0.20 to 0.65, 84 of 152 plain strip cells at 0.28 to 0.46; valley: 48 of 178 centreline cells at 0.30 to 0.71); gate not run. Momentum form counted only: clean in steady flow, binds in the film steps of cells 1780 and 1804. `--kc-floor 1` removes the valley's small steps in modes 2 and 3 (55,022 and 55,034 steps, smallest 0.13 s) but moves the ditch slope to 31.28 / 65.61.
- 2026-12-05: floor 1 (`--kc-floor 1`, mode 3) through the set: lake 14 of 16 equal, two in the fourth digit; ditch plane 1.8 / 3.6 equal to mode 3 at 0.5; ditch slope 31.278 / 65.606 from both starts (0.5: 31.434 / 66.004); valley mode 0 at floor 1 56,912 steps and no small step (115,333 and 13); cost +40% where cells tilt (ditch plane mode 0), +3.5% a step on the valley. Ditch slope reference redone by the backwater curve: 34.13 / 67.39 mm (was 31.90 / 67.8, unconverged); planar cell -7.9% / -2.1% at floor 0.5, -8.4% / -2.7% at floor 1, one level -51% / -59%.
- 2026-12-05: floor 1 made the default (Stephen) with its pass in groups: +4% on the ditch plane where it was +40%; slopes equal to 1e-8 mm, lake at rest, valley not step for step (55,321 against 56,912 steps, gauges within 1 mm rms of reference figures). Ditch plane 7.2 mm/h at floor 1: unchanged (held 35,028, east strip -6.9 to -10.9% below y 100, corner 28.6 mm). Sheet deficit on the slopes found: the point image of boundary cells flattens the wall cells; `--wall-mirror normal` (flag, off) gives bare 18.298 / 51.875 (Manning 18.304 / 51.824) and ditches 33.931 / 67.661 at floor 1, 34.137 / 68.077 at floor 0.5 (curve 34.13 / 67.39). Ditch plane low rain unchanged by it (band 4.662).
- 2026-12-05: `--wall-mirror normal` made the default (Stephen): slopes 18.298 / 51.875 and 33.931 / 67.661, lake equal in 16 cases. Low-rain shortfall located: free ditches 19 to 21 mm low (143.3 against 162.1 mm) because the level term carries 14% of the ditch discharge (25 to 35% near the mouth) between one-level cells; 20 m cells halve it (156.5 mm, held 7,933 against 7,730; reference 8,186). The reference's sheet is a quarter of the kinematic depth (0.248 against 1.062 mm in the band), so the band should read about 6.27 / 10.91, not 5.455 / 9.786; the 3.6 mm/h agreement is a cancellation (east strip 17 to 22 mm high). Standard solver on one bay: sheet 0.52 mm at rows 2.4 m, 1.03 at 0.15 m, kinematic 1.10. Ditch plane 7.2 mm/h with the wall image (`wm_kcf1_tilt50_72`): held 35,184 (35,028), east strip and corner unchanged.
- 2026-12-05: low rain scored on ditch depth (`ditch_plane.ditch_score`): free ditches 143.5 of 162.2 mm at x 37 by default, 156.6 on 20 m cells. `--ditch-slope 1` (flag, off; a slope along the ditch in the one-level share of cells that hold one): free ditches 160.7 (1.8 mm/h) and 222.2 of 224.9 (3.6), level term along the ditch under 0.1 L/s, slopes unchanged (33.932 / 67.661), no cost; lake with ditches at rest but 4 to 5 times slower to settle (2e-6 against 4e-7 m/s at 24 h, 1.25e-7 at 96 h); valley fails (248,003 steps against 55,321; bank cells marked, no ditch direction). The sheet a flat cell cannot hold accepted for now (Stephen).
- 2026-12-05: storage study (item 15). Tables are 188 kB a cell (11 arrays of 2,048 samples for every cell). `--tilt-store 1` (planar cells only, in blocks) bit for bit; `--tilt-store 2` (no unsorted samples) to rounding: slopes equal, ditch plane 720,541 steps and every ditch depth equal, 123 kB a planar cell. Fewer samples: 1,024 moves the ditch slopes 0.13%, 512 moves the valley 3 to 11 mm rms, 128 is 5% off. Valley found sensitive to rounding (+2 to 9% steps).
- 2026-12-05: north-wall ditch diagnosed: the top row of cells gives it 37.5 m of rain in place of 25 (17.3 L/s against 12.4), not a wall effect. `--ditch-slope 3, 4` coded (direction and "holds a ditch" from the cell's low ground); runs queued.
- 2026-12-06: `--tilt-store 2` the default (Stephen): lake 16 cases equal in steps and to 5e-5 in the residual; kernel check passed and ditches 0.6 L/s/m 33.9314 in 27,661 steps after the change. Valley tolerance restated: steps within 10%, gauges within 5 mm rms.
- 2026-12-06: ditch slope forms 3 and 4 equal form 1 on the ditch plane (160.8 mm free ditch) and 4 settles the lake at the default's rate, but both fail the valley (174,631 / 179,153 steps): river-margin cells taking a slope from the river cell beside them. Form 5 (neighbours along the ditch only): valley 61,992 steps (+12%), ditch plane 160.9 / 223.1 mm, slopes and lake as form 4. `ds1_tilt50_72` neutral at 7.2 mm/h (+5.3 mm against +4.6).
