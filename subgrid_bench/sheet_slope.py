"""Thin sheet flow down a bare sloping plane: does a coarse subgrid cell pass it at the Manning rate?

A plane 200 m wide and 400 m long falls south at 0.001, Manning 0.067, with no ditches or channels. A steady inflow
of q (L/s per metre width) enters along the top 25 m and leaves over a free fall at the south side. In uniform flow
the depth is Manning's, h = (q n / sqrt(S))^(3/5): 18 mm at 0.6 L/s per m.

A subgrid cell has one water level. Where the ground falls further across a cell than the water is deep, the level
of each row of cells lies below the south edge of the row above, and that edge sees a drop. The question is what
the edge then passes: the Manning discharge, or a free overfall, q = 1.705 d^1.5, whatever the roughness.

    python sheet_slope.py SOLVER ROW [--q 0.6]

SOLVER  std     standard solver, bed at the centroids (second order)
        sub     subgrid tables, first order, as the ditch test's coarse runs
        subp1   the same with the experimental sloping level in each cell (compute mode legacy)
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


def bed(x, y):
    return SLOPE * np.asarray(y, float) + 0.0 * np.asarray(x, float)


def manning(x, y):
    return MANNING + 0.0 * np.asarray(x, float)


def row_domain(row):
    """Rows of triangles `row` deep and 2 * row wide between east-west lines, by create_domain_from_regions."""
    import anuga
    ys = row * np.arange(1, int(round(LY / row)))
    polygon = [[0.0, 0.0], [W, 0.0]] + [[W, y] for y in ys] + [[W, LY], [0.0, LY]] + [[0.0, y] for y in ys[::-1]]
    tags = {"outlet": [0], "wall": list(range(1, len(polygon)))}
    n = int(round(W / (2.0 * row)))
    lines = [[[x, y] for x in np.unique(np.r_[0.0, 2.0 * row * (np.arange(n) + 0.5 * (k % 2)), W])] for k, y in enumerate(ys)]
    return anuga.create_domain_from_regions(polygon, tags, maximum_triangle_area=1.0001 * row * row, breaklines=lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solver", choices=["std", "sub", "subp1"])
    ap.add_argument("row", type=float)
    ap.add_argument("--q", type=float, default=0.6, help="inflow, L/s per metre width")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--edge-nsub", type=int, default=16)
    ap.add_argument("--mode", default=None, help="compute mode (default: unified; legacy for subp1)")
    ap.add_argument("--p1-beta", type=float, default=1.0, help="subp1: limiter on the level gradient")
    ap.add_argument("--p1-min-sub", type=float, default=0.02, help="subp1: depth over the shared edge for two cells to count as connected")
    ap.add_argument("--max-hours", type=float, default=24.0)
    ap.add_argument("--tol", type=float, default=0.002)
    ap.add_argument("--out", type=Path, default=HERE / "results_sheet" / "results.jsonl")
    args = ap.parse_args()
    import anuga
    q = args.q * 1.0e-3
    domain = row_domain(args.row)
    domain.set_store(False)
    domain.set_flow_algorithm("DE0")
    mode = args.mode or ("legacy" if args.solver == "subp1" else "unified")
    domain.set_compute_mode(mode)
    domain.set_low_froude(1)
    domain.set_tangential_upwind(True)
    n, area, cen, nodes, tris = len(domain), domain.areas, domain.centroid_coordinates, domain.nodes, domain.triangles
    stage, elev = domain.quantities["stage"], domain.quantities["elevation"]
    sub = args.solver != "std"
    if sub:
        sys.path.insert(0, str(HERE))
        from ditch_plane import cell_samples
        from subgrid_tables import SubgridTables, Subgrid_storage_operator, edge_subface_beds
        domain.set_betas(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        zsub, nsub = cell_samples(nodes, tris, bed, manning, args.samples)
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
        op.set_initial_level(tables.zmin)
        if args.solver == "subp1":
            op.enable_p1_level(beta=args.p1_beta, min_sub=args.p1_min_sub)                        # the cell's betas are zero: give the limiter its own
    w, z, ym = stage.centroid_values, elev.centroid_values, domain.quantities["ymomentum"].centroid_values
    vy = nodes[tris][:, :, 1]
    ylow = vy.min(axis=1)                                                # south side of each cell
    base = (np.abs(vy - ylow[:, None]) < 1e-6).sum(axis=1) == 2          # its south side is an edge (not a corner)
    mid = (cen[:, 1] > 100.0) & (cen[:, 1] < 300.0)
    hn = (q * MANNING / np.sqrt(SLOPE)) ** 0.6
    name = f"{args.solver} row {args.row:g} m, q {args.q:g} L/s/m"
    print(f"==> {name}: {n:,} cells, fall across a cell {1000*SLOPE*args.row:.1f} mm, Manning depth {1000*hn:.1f} mm, "
          f"overfall depth {1000*(q/1.705)**(2/3):.1f} mm, mode {mode}", flush=True)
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
    rec = dict(solver=args.solver, row=args.row, q_Ls=args.q, ncell=int(n), mode=mode, steady=bool(abs(hist[-1] - 1.0) < args.tol),
               hours=t / 3600.0, t90_hours=None if t90 is None else t90 / 3600.0, out_over_in=hist[-1], manning_depth_mm=1000 * hn,
               mean_depth_mm=1000 * depth, spill_depth_mm=1000 * spill, corner_depth_mm=1000 * apex, overfall_q_Ls=1000 * 1.705 * max(spill, 0.0) ** 1.5,
               mean_qy_Ls=-1000 * float(np.average(ym[mid], weights=area[mid])), steps=int(steps), wall_s=time.time() - t0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"==> {name}: {'steady' if rec['steady'] else 'NOT steady'} after {rec['hours']:.2f} h (90% of the inflow out by "
          f"{rec['t90_hours']} h); mean depth {rec['mean_depth_mm']:.2f} mm (Manning {1000*hn:.2f}); level above the south edge of a cell "
          f"{rec['spill_depth_mm']:.2f} mm (above the south corner of the cells between, {rec['corner_depth_mm']:.2f}); {steps:,} steps, {rec['wall_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
