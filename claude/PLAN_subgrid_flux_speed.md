# Plan — make the subgrid edge flux cheaper

Created: 2026-11-30. Owner: Stephen Roberts. Status: **not started** (plan only).

## Goal

Cut the cost of a subgrid time step, which today is set by the number of subfaces
on every edge and not by the number of cells, without changing any result. Then
give users a rule for what a subgrid run costs against a standard run.

## Why (evidence)

Ditch test (`subgrid_bench/ditch_plane.py`, Viero & Valipour 2017 Test 2), the
set-up that holds (50 m cells, 2,998 cells, large-cell outlet corner, tangential
upwind flux), 1.8 then 3.6 mm/h, 8 CPU threads, each run alone on the machine
(`results_ditch/go_nsub.sh`, 30 Nov 2026):

| Subfaces per edge | Share 1.8 / 3.6 mm/h | Steps | Wall | Per step |
|---|---|---|---|---|
| 32  | 98.6 / 97.4 % | 545,941 | 349 s   | 0.64 ms |
| 64  | 98.6 / 98.6 % | 684,010 | 737 s   | 1.08 ms |
| 128 | 98.6 / 98.6 % | 714,394 | 1,442 s | 2.02 ms |
| 256 | 98.6 / 98.7 % | 723,045 | 2,787 s | 3.85 ms |

The same on the GPU (RTX 5070 laptop), each run alone:

| Run | Share 1.8 / 3.6 mm/h | Steps | Wall | Per step |
|---|---|---|---|---|
| Reference, 288,384 cells | 97.6 / 97.5 % | 1,801,518 | 4,296 s | 2.38 ms |
| Subgrid, 64 subfaces  | 98.6 / 98.6 % | 684,010 | 902 s   | 1.32 ms |
| Subgrid, 256 subfaces | 98.6 / 98.7 % | 723,045 | 3,165 s | 4.38 ms |

- The time per step doubles when the subface count doubles: nearly all of a step
  is the walk over the subfaces.
- The answer is unchanged down to 64 and starts to move at 32 (the 0.8 m ditch
  then spans about one subface of a 35 m edge).
- At 256 the 2,998 subgrid cells make 2.3 million subface visits a step; the
  resolved reference (288,384 cells) makes 865,000 edge fluxes. With the plane
  flooded (7.2 mm/h) a subgrid step costs about 11 ms on the CPU.
- Against the reference (4,296 s on the GPU) the subgrid run on 8 CPU threads is
  5.8 times faster at 64 subfaces and 1.5 times at 256.
- The GPU is slower than 8 CPU threads for the subgrid run and its time grows
  with the subface count almost as steeply (3.3 times from 64 to 256): the device
  sees one work item per cell, each a long serial loop. CPU and GPU agree to the
  step (same step counts, same shares).

## What the kernel does now

`core_compute_fluxes_subgrid` in `anuga/shallow_water/gpu/core_kernels.c`:

- parallel over cells; inside, 3 edges, each a serial loop over `nsub` subfaces;
- every interior edge is computed twice, once from each side ("flux path: cell");
- a dry subface is skipped with `continue`, one at a time, although
  `edge_subface_beds(sort=True)` stores each edge's beds lowest first, so the wet
  subfaces are always the first few;
- every edge has the same `nsub`, a 5 m strip edge as much as a 50 m ground edge;
- each wet subface costs two `cbrt` (conveyance split) and one call of
  `gpu_flux_function_central`;
- `sub_z` and `sub_invn` are dense `(3n, nsub)` arrays (18 MB each at 256 for
  this mesh), read in full every step.

## Steps, in order

Each step is measured before the next is started; stop when the gain runs out.

### Step 0 — Baseline and counters

- Keep the clean timing runs above as the baseline (same command lines).
- Add a debug count of wet subfaces per step (wet / total) so each step below can
  be judged against how much of the walk is dry. Expect about 2% wet on ground
  edges at 1.8 and 3.6 mm/h, most of them wet at 7.2 mm/h.
- Split the step time between the flux kernel and the storage update
  (`subgrid_storage_update_gpu`), which is not yet measured separately.

### Step 1 — Stop at the first dry subface

- With sorted beds, once `z_j >= max(eta_c, ql[0], qr[0])` every later subface adds
  nothing to `F`, `P` or `B`: `break` in place of `continue` is exact.
- The kernel must know the rows are sorted. `edge_subface_beds(sort=False)` exists
  (subfaces in order along the edge), so set a flag on the domain when the rows
  are sorted and keep the present loop otherwise. `pond_storage.py` rewrites rows
  in place and keeps them sorted.
- Test: results identical to the last bit against the present kernel
  (`test_phase1.py`, `test_phase2.py`, `test_mode2.py`, `test_tensor_full.py`, a
  ditch smoke run), CPU build and GPU build.
- Expected: most of the cost at low rain if the walk is what costs; little when
  the plane is flooded.

### Step 2 — Each interior edge once

- Two passes: (a) over each edge once (the side with the lower cell index, and
  every boundary edge), write the flux for both sides into the existing
  `slot_flux` array; (b) over cells, add up the three slots. No scatter, so no
  race on the CPU or the GPU.
- The pressure terms stay per side: `B` uses the cell's own level and `pf` is the
  left state's, so the edge pass computes both sides' work terms.
- Expected: close to half the flux work. Test as step 1, to rounding (the order of
  the sums changes).

### Step 3 — Merge subfaces with the same bed, and a count for each edge

- The flux of a subface depends only on its bed and roughness, not on where it
  lies on the edge. So equal subfaces can be merged into one with a width:
  `F = sum_j w_j f(z_j, invn_j)`. A ground edge crossed by one ditch then has a
  handful of entries, not 256, with no loss.
- Layout: one flat list of subfaces with an offset per edge (`sub_ptr[3n + 1]`,
  `sub_z[]`, `sub_invn[]`, `sub_w[]`). The count can differ on every edge.
- Building the list: sample the edge finely as now, sort, then merge neighbours
  in the sorted order whose beds differ by less than a tolerance (and whose 1/n
  differ by less than a relative tolerance), keeping the width-weighted mean. The
  tolerance is the one new parameter; choose it by repeating the table above.
- Touch points: `edge_subface_beds`, `Subgrid_storage_operator.__init__`,
  `_init_gpu`, `enable_p1_level` and `_edge_probe` in
  `subgrid_bench/subgrid_tables.py`; `pond_storage.py` (rewrites rows);
  `domain.subgrid_edge_z` / `subgrid_edge_invn` in `shallow_water_domain.py`;
  `gpu_subgrid_init` and the device maps in `gpu_subgrid.c`, `gpu_domain.h`;
  `init_subgrid_gpu` in `sw_domain_gpu_ext.pyx`; the legacy entry in
  `sw_domain_openmp_ext.pyx` and `sw_domain_openmp.c`; `core_kernels.c/.h`.
- Keep the dense `(3n, nsub)` form as an input (unit widths) so existing scripts
  and tests run unchanged.
- Expected: the largest gain, and it removes the choice of `nsub` from the user.

### Step 4 — Vector instructions and GPU width (only if still needed)

- After step 3 the inner loops are short, so this may not be worth doing; decide
  from the timings.
- CPU: make the inner loop branch-free over the wet prefix, hold the per-edge
  constants outside it, replace the two `cbrt` per subface, and mark it
  `omp simd` with reductions. Check that the compiler vectorises it.
- GPU: at present the device sees one work item per cell (about 3,000 here) with
  up to `3 * nsub` evaluations in series. If the GPU timings show it is idle,
  run the flat list in parallel and reduce per edge in a second pass. For a large
  subgrid mesh the device is already full and this buys nothing.

### Step 5 — The cost rule for users

- From the clean timings: time per step ≈ a × cells + b × wet subfaces, and
  steps ≈ run time × (wave speed / inradius) of the smallest cell holding deep
  water. Fit a and b on the ditch plane, the valley and a real river
  reach, CPU and GPU.
- Write it up for the docs and the paper, with the regime where subgrid does not
  pay (cell count not much below a resolved mesh's; deep channels in small cells).

## Not in this plan

- The sloping level in the device kernel and the overfall state on slopes
  (`subgrid_bench/sheet_slope.py`): a correctness question, decided separately.
- Local time stepping (#466), which would address the time step set by the
  channel strip.

## Risks

- Step 1 relies on the rows being sorted: guard it with the flag.
- Step 2 and 3 change the order of floating-point sums: results agree to
  rounding, not to the last bit, so compare shares and levels with a tolerance.
- The GPU build has no header dependencies: touch the includers and rebuild, and
  check the `.so` time, after every header change.
- On a GPU-offload build, test with one mode-2 domain per process.
