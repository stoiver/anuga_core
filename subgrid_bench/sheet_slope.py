"""Thin sheet flow down a bare sloping plane: does a coarse subgrid cell pass it at the Manning rate?

A plane 200 m wide and 400 m long falls south at 0.001, Manning 0.067, with no ditches or channels. A steady inflow
of q (L/s per metre width) enters along the top 25 m and leaves over a free fall at the south side. In uniform flow
the depth is Manning's, h = (q n / sqrt(S))^(3/5): 18 mm at 0.6 L/s per m.

A subgrid cell has one water level. Where the ground falls further across a cell than the water is deep, the level
of each row of cells lies below the south edge of the row above, and that edge sees a drop. The question is what
the edge then passes: the Manning discharge, or a free overfall, q = 1.705 d^1.5, whatever the roughness.

Found: neither. The cells themselves move at Manning's rate for the depth they hold, but the mass flux of the
central scheme has a second part, the difference in level across the edge times about half the wave speed, and
flat cells step down from one to the next. See sheet_slope_split.py.

    python sheet_slope.py SOLVER ROW [--q 0.6]

SOLVER  std     standard solver, bed at the centroids (second order)
        sub     subgrid tables, first order, as the ditch test's coarse runs
        subp1   the same with the experimental sloping level in each cell (compute mode legacy)
        mixed   standard cells and subgrid cells in one mesh (mixed_cells.py, compute mode legacy):
                --standard all | none | first, the last with --heights 20 5 for rows 20 m and 5 m deep in turn,
                the 20 m rows standard and the 5 m rows subgrid
ROW     depth of a row of cells in metres (triangles one row deep, twice as wide): the fall across a cell is S * ROW
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W, LY, SLOPE, MANNING, TOP = 200.0, 400.0, 0.001, 0.067, 25.0


DITCH_WIDTH, DITCH_DEPTH, DITCH_MANNING = 0.8, 0.5, 0.033


def make_bed(ditches=()):
    """bed(x, y) and manning(x, y) of the plane, with a level ditch along each of the lines y = ditches."""
    at = np.asarray(ditches, float)

    def near(y):
        y = np.asarray(y, float)
        if not len(at):
            return np.zeros(y.shape, bool), y
        k = np.abs(y[..., None] - at).argmin(axis=-1)
        return np.abs(y - at[k]) < 0.5 * DITCH_WIDTH, at[k]

    def bed(x, y):
        on, yd = near(y)
        return np.where(on, SLOPE * yd - DITCH_DEPTH, SLOPE * np.asarray(y, float)) + 0.0 * np.asarray(x, float)

    def manning(x, y):
        return np.where(near(y)[0], DITCH_MANNING, MANNING) + 0.0 * np.asarray(x, float)
    return bed, manning


bed, manning = make_bed()


def row_lines(row, heights=None):
    """The east-west lines between the rows: `row` apart, or the heights given, in turn from the south."""
    if not heights:
        return row * np.arange(1, int(round(LY / row)))
    ys = np.cumsum(np.resize(heights, int(np.ceil(LY / min(heights)))))
    return ys[ys < LY - 1e-6]


def row_domain(row, heights=None, dx=None):
    """Rows of triangles between east-west lines, `row` deep and 2 * row wide (or as deep as `heights` in turn and
    dx wide), by create_domain_from_regions."""
    import anuga
    ys = row_lines(row, heights)
    dx = dx or 2.0 * row
    polygon = [[0.0, 0.0], [W, 0.0]] + [[W, y] for y in ys] + [[W, LY], [0.0, LY]] + [[0.0, y] for y in ys[::-1]]
    tags = {"outlet": [0], "wall": list(range(1, len(polygon)))}
    n = int(round(W / dx))
    lines = [[[x, y] for x in np.unique(np.r_[0.0, dx * (np.arange(n) + 0.5 * (k % 2)), W])] for k, y in enumerate(ys)]
    high = np.diff(np.r_[0.0, ys, LY]).max()
    return anuga.create_domain_from_regions(polygon, tags, maximum_triangle_area=1.0001 * 0.5 * high * dx, breaklines=lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solver", choices=["std", "sub", "subp1", "mixed"])
    ap.add_argument("row", type=float)
    ap.add_argument("--q", type=float, default=0.6, help="inflow, L/s per metre width")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--edge-nsub", type=int, default=16)
    ap.add_argument("--mode", default=None, help="compute mode (default: unified; legacy for subp1)")
    ap.add_argument("--p1-beta", type=float, default=1.0, help="subp1: limiter on the level gradient")
    ap.add_argument("--p1-min-sub", type=float, default=0.02, help="subp1: depth over the shared edge for two cells to count as connected")
    ap.add_argument("--standard", choices=["all", "none", "first"], default="all", help="mixed: which cells are standard (first: the rows of the first of --heights)")
    ap.add_argument("--heights", type=float, nargs="+", help="depths of the rows in turn from the south (default: ROW)")
    ap.add_argument("--dx", type=float, help="width of the triangles (default: 2 * ROW)")
    ap.add_argument("--ditches", action="store_true", help="a level ditch 0.8 m wide and 0.5 m deep along the middle of every row of the second of --heights")
    ap.add_argument("--slope-subgrid", action="store_true", help="mixed: a sloping level in the subgrid cells")
    ap.add_argument("--level-on-ditch", action="store_true", help="mixed, --ditches: a strip cell's level is taken on the ditch, not at the centroid")
    ap.add_argument("--beta", type=float, default=1.0, help="mixed: limiter on the gradients in the standard cells")
    ap.add_argument("--min-sub", type=float, default=1.0e-4, help="mixed: depth over the shared edge for two cells to count as connected")
    ap.add_argument("--start-depth", type=float, default=0.0, help="start with this depth (mm) everywhere, moving at the inflow rate (default: dry)")
    ap.add_argument("--g", type=float, default=9.8, help="gravity: Manning's depth does not depend on it, the flux's wave speed does")
    ap.add_argument("--state", type=Path, default=None, help="save the final state and the edge tables here (.npz)")
    ap.add_argument("--max-hours", type=float, default=24.0)
    ap.add_argument("--tol", type=float, default=0.002)
    ap.add_argument("--out", type=Path, default=HERE / "results_sheet" / "results.jsonl")
    args = ap.parse_args()
    import anuga
    q = args.q * 1.0e-3
    anuga.g = args.g                                                     # read by the subgrid operator
    bed, manning = make_bed()
    ditch_y = np.zeros(0)
    if args.ditches:
        ys = np.r_[0.0, row_lines(args.row, args.heights), LY]
        ditch_y = 0.5 * (ys[1:] + ys[:-1])[1::len(args.heights)]
        bed, manning = make_bed(ditch_y)
    domain = row_domain(args.row, args.heights, args.dx)
    domain.set_store(False)
    domain.set_flow_algorithm("DE0")
    mode = args.mode or ("legacy" if args.solver in ("subp1", "mixed") else "unified")
    domain.set_compute_mode(mode)
    domain.set_low_froude(1)
    domain.set_tangential_upwind(True)
    domain.g = args.g                                                    # after set_flow_algorithm, which resets it
    n, area, cen, nodes, tris = len(domain), domain.areas, domain.centroid_coordinates, domain.nodes, domain.triangles
    stage, elev = domain.quantities["stage"], domain.quantities["elevation"]
    sub = args.solver != "std"
    if sub:
        sys.path.insert(0, str(HERE))
        from ditch_plane import cell_samples
        from subgrid_tables import SubgridTables, Subgrid_storage_operator, edge_subface_beds
        domain.set_betas(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        zsub, nsub = cell_samples(nodes, tris, bed, manning, args.samples)
        if args.solver == "mixed":
            import mixed_cells
            kind = np.searchsorted(row_lines(args.row, args.heights), cen[:, 1]) % len(args.heights or [args.row])
            standard = {"all": np.ones(n, bool), "none": np.zeros(n, bool), "first": kind == 0}[args.standard]
            zsub[standard] = bed(cen[:, 0], cen[:, 1])[standard][:, None]          # a plane: the bed at the centroid
            tables = SubgridTables(zsub, area, nsub)
            ez, ein = mixed_cells.edge_rows(domain, tables, bed, manning, args.edge_nsub, standard)
        else:
            tables = SubgridTables(zsub, area, nsub)
            ez, ein = edge_subface_beds(domain, tables, args.edge_nsub, bed, ds=0.1, manning=manning)
        domain.set_quantity("friction", MANNING, location="centroids")
    else:
        domain.set_quantity("elevation", bed(cen[:, 0], cen[:, 1]), location="centroids")
        domain.set_quantity("friction", MANNING, location="centroids")
        domain.set_quantity("stage", elev.centroid_values.copy(), location="centroids")
    outlet = anuga.Transmissive_n_momentum_zero_t_momentum_set_stage_boundary(domain, lambda t: -0.5)     # a free fall
    domain.set_boundary({"wall": anuga.Reflective_boundary(domain), "outlet": outlet})
    top = np.flatnonzero(cen[:, 1] > LY - TOP)
    anuga.Rate_operator(domain, rate=q * W / area[top].sum(), indices=top)
    if sub:
        op = Subgrid_storage_operator(domain, tables, cap_min_fraction=0.0, cfl=0.5, conveyance_friction=True, edge_z=ez,
                                      cap_exponent=0.0, drain_limiter=True, edge_invn=ein)
        op.set_initial_level(np.maximum(tables.zmin, SLOPE * cen[:, 1] + 1.0e-3 * args.start_depth if args.start_depth else tables.zmin))
        if args.solver == "subp1":
            op.enable_p1_level(beta=args.p1_beta, min_sub=args.p1_min_sub)                        # the cell's betas are zero: give the limiter its own
        if args.solver == "mixed":
            at = cen.copy()
            if args.level_on_ditch:
                near = ditch_y[np.abs(cen[:, 1:2] - ditch_y).argmin(axis=1)]
                at[:, 1] = np.where(~standard & (np.abs(cen[:, 1] - near) < 0.5 * min(args.heights)), near, cen[:, 1])
            mix = mixed_cells.Mixed_cells(domain, op, standard, np.tile([0.0, SLOPE], (n, 1)), beta=args.beta, min_sub=args.min_sub,
                                          slope_subgrid=args.slope_subgrid, at=at)
    if args.start_depth:
        if not sub:
            domain.set_quantity("stage", elev.centroid_values + 1.0e-3 * args.start_depth, location="centroids")
        domain.set_quantity("ymomentum", -q, location="centroids")
    w, z, ym = stage.centroid_values, elev.centroid_values, domain.quantities["ymomentum"].centroid_values
    vy = nodes[tris][:, :, 1]
    ylow = vy.min(axis=1)                                                # south side of each cell
    base = (np.abs(vy - ylow[:, None]) < 1e-6).sum(axis=1) == 2          # its south side is an edge (not a corner)
    mid = (cen[:, 1] > 100.0) & (cen[:, 1] < 300.0)
    hn = (q * MANNING / np.sqrt(SLOPE)) ** 0.6
    name = f"{args.solver} row {args.row:g} m, q {args.q:g} L/s/m"
    part = {"all": mid}
    if args.solver == "mixed":
        name += (f", standard {args.standard}" + (f", rows {args.heights} m" if args.heights else "") + (", ditches" if args.ditches else "")
                 + (", sloping level in the subgrid cells" if args.slope_subgrid else "") + (", level on the ditch" if args.level_on_ditch else ""))
        part = {"standard": mid & standard, "subgrid": mid & ~standard}
    print(f"==> {name}: {n:,} cells, fall across a cell {1000*SLOPE*args.row:.1f} mm, Manning depth {1000*hn:.1f} mm, "
          f"overfall depth {1000*(q/1.705)**(2/3):.1f} mm, mode {mode}", flush=True)
    assert domain.g == args.g
    b_prev, t_prev, steps, t0, hist, t90 = 0.0, 0.0, 0, time.time(), [], None
    for t in domain.evolve(yieldstep=300.0, finaltime=args.max_hours * 3600.0):
        steps += domain.number_of_steps
        b = float(domain.get_boundary_flux_integral())
        qout = -(b - b_prev) / (t - t_prev) / W if t > t_prev else 0.0
        b_prev, t_prev = b, t
        hist.append(qout / q)
        if t90 is None and qout > 0.9 * q:
            t90 = t
        if t % 3600.0 < 1e-9:
            print(f"   {t/3600:5.1f} h  outflow/inflow {qout/q:6.3f}  mean depth, mid plane {1000*((w-z)*area)[mid].sum()/area[mid].sum():6.2f} mm", flush=True)
        if len(hist) >= 6 and all(abs(r - 1.0) < args.tol for r in hist[-6:]):
            break
    depth = float(((w - z) * area)[mid].sum() / area[mid].sum())
    spill = float(np.average((w - SLOPE * ylow)[mid & base], weights=area[mid & base]))    # level above the south edge
    apex = float(np.average((w - SLOPE * ylow)[mid & ~base], weights=area[mid & ~base]))   # ... above the south corner
    by_kind = {k: 1000 * float(((w - z) * area)[m].sum() / area[m].sum()) for k, m in part.items() if m.any()}
    rec = dict(solver=args.solver, row=args.row, q_Ls=args.q, standard=args.standard, heights=args.heights, dx=args.dx, beta=args.beta, ditches=args.ditches, slope_subgrid=args.slope_subgrid, level_on_ditch=args.level_on_ditch,
               depth_by_kind_mm=by_kind, g=args.g, start_depth_mm=args.start_depth, p1_min_sub=args.p1_min_sub, ncell=int(n), mode=mode, steady=bool(abs(hist[-1] - 1.0) < args.tol),
               hours=t / 3600.0, t90_hours=None if t90 is None else t90 / 3600.0, out_over_in=hist[-1], manning_depth_mm=1000 * hn,
               mean_depth_mm=1000 * depth, spill_depth_mm=1000 * spill, corner_depth_mm=1000 * apex, overfall_q_Ls=1000 * 1.705 * max(spill, 0.0) ** 1.5,
               mean_qy_Ls=-1000 * float(np.average(ym[mid], weights=area[mid])), steps=int(steps), wall_s=time.time() - t0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.state is not None:
        Q = domain.quantities
        extra = dict(edge_z=domain.subgrid_edge_z, edge_invn=domain.subgrid_edge_invn, neff=domain.subgrid_cell_neff) if sub else {}
        np.savez(args.state, nodes=nodes, tris=tris, neighbours=domain.neighbours, normals=domain.normals, edgelengths=domain.edgelengths,
                 area=area, level=w, bed=z, xmom=Q["xmomentum"].centroid_values, ymom=ym, stage_edge=stage.edge_values,
                 height_edge=Q["height"].edge_values, ymom_edge=Q["ymomentum"].edge_values, g=args.g, q=q, row=args.row, **extra)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"==> {name}: {'steady' if rec['steady'] else 'NOT steady'} after {rec['hours']:.2f} h (90% of the inflow out by "
          f"{rec['t90_hours']} h); mean depth {rec['mean_depth_mm']:.2f} mm (Manning {1000*hn:.2f}); level above the south edge of a cell "
          f"{rec['spill_depth_mm']:.2f} mm (above the south corner of the cells between, {rec['corner_depth_mm']:.2f}); {steps:,} steps, {rec['wall_s']:.0f} s", flush=True)
    if args.solver == "mixed":
        print(f"    mean depth by kind of cell, mm: {({k: round(v, 2) for k, v in by_kind.items()})}; share of cell-steps with the gradient "
              f"cut back: stage {mix.limited[0] / max(mix.calls * standard.sum(), 1):.3f}, depth {mix.limited[1] / max(mix.calls * standard.sum(), 1):.3f}", flush=True)


if __name__ == "__main__":
    main()
