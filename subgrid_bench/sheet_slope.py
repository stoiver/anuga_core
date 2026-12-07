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
HOOK = None          # an analysis script may set this: called with main's locals at the steady state, before the record is written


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


def across_tensor(tables, nodes, tris, cen, bed, manning, nlev=64, floor=1.0e-3, top=0.5, fall=0.0, direction=(1.0, 0.0)):
    """The conveyance tensor of cells crossed by level ditches along `direction` (a unit vector; x by default), as
    the ratio to the cell's own conveyance: 1 along the ditches and K_T / Kc across, K_T the conveyance of the
    strips in series (ditch_plane.strip_tensor), turned to (xx, xy, yy).
    fall: the slope of the cell's plane across the ditches, taken off the bed as in the cell's own table (planar
    cells). A third of the levels are below the highest ground and the rest crowd just above it, where K_T rises
    from nothing."""
    zmax, low = tables.z[:, -1], nlev // 3
    lev = np.concatenate([tables.zmin[:, None] + (zmax - tables.zmin)[:, None] * np.linspace(0.0, 1.0, low, endpoint=False)[None, :],
                          zmax[:, None] + top * np.linspace(0.0, 1.0, nlev - low)[None, :] ** 3], axis=1)
    R = np.zeros((len(tris), nlev, 3))
    kc = np.stack([tables.conveyance(np.ascontiguousarray(lev[:, l])) for l in range(nlev)], axis=1)
    c, s = direction
    vt = (nodes[tris] - cen[:, None, :]) @ np.array([-s, c])              # the vertices' distance across the ditches from the centroid
    tau = vt.min(axis=1)[:, None] + (np.arange(2000) + 0.5) / 2000 * np.ptp(vt, axis=1)[:, None]
    x, y = cen[:, :1] - s * tau, cen[:, 1:2] + c * tau                   # a line across the ditches through the centroid
    zb, inv = bed(x, y) - fall * tau, 1.0 / manning(x, y)
    for l in range(nlev):
        h = lev[:, l:l + 1] - zb
        with np.errstate(divide="ignore", invalid="ignore"):
            kt = np.where((h > 0.0).all(axis=1), np.mean((np.maximum(h, 1e-12) ** (5.0 / 3.0) * inv) ** -2.0, axis=1) ** -0.5, 0.0)
            r = np.clip(np.where(kc[:, l] > 0.0, kt / kc[:, l], 0.0), floor, 1.0)
        R[:, l, 0], R[:, l, 1], R[:, l, 2] = c * c + r * s * s, c * s * (1.0 - r), s * s + r * c * c
    return np.ascontiguousarray(lev), np.ascontiguousarray(R)


def row_lines(row, heights=None):
    """The east-west lines between the rows: `row` apart, or the heights given, in turn from the south."""
    if not heights:
        return row * np.arange(1, int(round(LY / row)))
    ys = np.cumsum(np.resize(heights, int(np.ceil(LY / min(heights)))))
    return ys[ys < LY - 1e-6]


def row_domain(row, heights=None, dx=None, turn=None):
    """Rows of triangles between east-west lines, `row` deep and 2 * row wide (or as deep as `heights` in turn and
    dx wide), by create_domain_from_regions. turn: a function (x, y) -> (x, y) applied to every point first (the
    whole mesh turned in the frame)."""
    import anuga
    ys = row_lines(row, heights)
    dx = dx or 2.0 * row
    polygon = [[0.0, 0.0], [W, 0.0]] + [[W, y] for y in ys] + [[W, LY], [0.0, LY]] + [[0.0, y] for y in ys[::-1]]
    tags = {"outlet": [0], "wall": list(range(1, len(polygon)))}
    n = int(round(W / dx))
    lines = [[[x, y] for x in np.unique(np.r_[0.0, dx * (np.arange(n) + 0.5 * (k % 2)), W])] for k, y in enumerate(ys)]
    high = np.diff(np.r_[0.0, ys, LY]).max()
    if turn is not None:
        polygon = [list(map(float, turn(*p))) for p in polygon]
        lines = [[list(map(float, turn(*p))) for p in line] for line in lines]
    return anuga.create_domain_from_regions(polygon, tags, maximum_triangle_area=1.0001 * 0.5 * high * dx, breaklines=lines)


def tilted_domain(row, tilt, dx=None, free=False):
    """The same rectangle with the rows of triangles laid at `tilt` degrees to the x axis (the ground and the
    ditches stay where they are, so the cells cut the ditches at that angle and a cell can hold parts of two), or,
    with free, with no lines at all: Triangle's own mesh of cells no larger than a row cell."""
    import anuga
    dx = dx or 2.0 * row
    area = 1.0001 * 0.5 * row * dx
    if free:
        return anuga.create_domain_from_regions([[0.0, 0.0], [W, 0.0], [W, LY], [0.0, LY]], {"outlet": [0], "wall": [1, 2, 3]}, maximum_triangle_area=area)
    a = np.radians(tilt)
    t, nrm = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    corners = np.array([[0.0, 0.0], [W, 0.0], [W, LY], [0.0, LY]])
    cs = corners @ nrm
    lines, ends = [], []
    for k in range(int(np.ceil(cs.min() / row)), int(np.floor(cs.max() / row)) + 1):
        o = k * row * nrm
        lo, hi = -np.inf, np.inf                              # the stretch of the line inside the rectangle
        for d in range(2):
            if abs(t[d]) > 1e-12:
                s0, s1 = sorted(((0.0 - o[d]) / t[d], ((W, LY)[d] - o[d]) / t[d]))
                lo, hi = max(lo, s0), min(hi, s1)
        if hi - lo < 0.75 * dx:
            continue                                          # a corner cut short: left to Triangle
        ss = dx * (np.arange(np.floor(lo / dx) - 1, np.ceil(hi / dx) + 2) + 0.5 * (k % 2))
        ss = ss[(ss > lo + 0.4 * dx) & (ss < hi - 0.4 * dx)]
        pts = [o + s * t for s in np.r_[lo, ss, hi]]
        for q in (pts[0], pts[-1]):                           # put the ends on the walls exactly
            for d in range(2):
                for v in (0.0, (W, LY)[d]):
                    if abs(q[d] - v) < 1e-7:
                        q[d] = v
        lines.append([[float(q[0]), float(q[1])] for q in pts])
        ends += [lines[-1][0], lines[-1][-1]]
    E = np.array(ends)
    def side(d, v, rev):                                      # the line ends on one wall, in order along it
        m = np.abs(E[:, d] - v) < 1e-9
        q = E[m][np.argsort(E[m][:, 1 - d])]
        q = q[(q[:, 1 - d] > 1e-6) & (q[:, 1 - d] < (LY, W)[d] - 1e-6)]
        return [[float(x), float(y)] for x, y in (q[::-1] if rev else q)]
    polygon = [[0.0, 0.0]] + side(1, 0.0, False) + [[W, 0.0]] + side(0, W, False) + [[W, LY]] + side(1, LY, True) + [[0.0, LY]] + side(0, 0.0, True)
    out = [i for i in range(len(polygon)) if polygon[i][1] == 0.0 and polygon[(i + 1) % len(polygon)][1] == 0.0]
    tags = {"outlet": out, "wall": [i for i in range(len(polygon)) if i not in out]}
    return anuga.create_domain_from_regions(polygon, tags, maximum_triangle_area=area, breaklines=lines)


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
    ap.add_argument("--tilt", type=float, help="the rows of triangles lie at this angle (degrees) to the ditches; the ground stays where it is")
    ap.add_argument("--free-mesh", action="store_true", help="no row lines: Triangle's own mesh of cells no larger than a row cell")
    ap.add_argument("--rotate", type=float, default=0.0, help="the whole test (ground, ditches, mesh) turned by this angle (degrees) in the frame")
    ap.add_argument("--xy-directions", action="store_true", help="--rotate: leave the split and the tensor along x and y, as written for ditches along x")
    ap.add_argument("--dry-uphill-level", action="store_true", help="mixed, --planar (experiment): an unconnected neighbour up the plane counts as level with the cell")
    ap.add_argument("--planar-blend", action="store_true", help="mixed, --planar --tensor --tensor-full (experiment): cells part level pool, part planar sheet, by the friction slope")
    ap.add_argument("--blend-tilt", choices=["plane", "neighbours"], default="plane", help="--planar-blend: the tilt of a cell's surface is theta times its plane's, or theta times the planar cell's own (from its neighbours)")
    ap.add_argument("--split-rule", choices=["fixed", "friction"], default="friction", help="the share across the ditches: the fixed factor, or weighted by the friction slope across (rest by conveyance)")
    ap.add_argument("--split-relax", type=float, default=0.0, help="--split-rule friction: time (s) over which the weight moves")
    ap.add_argument("--blend-source", choices=["momentum", "throughflow", "tailwater"], default="momentum", help="--planar-blend: the discharge that sets theta (of the cell, or from its edge mass fluxes)")
    ap.add_argument("--blend-down", choices=["weighted", "single"], default="weighted", help="--blend-source tailwater: the downhill neighbour (mean over the downhill edges, or the one most downhill)")
    ap.add_argument("--pool-sheet", action="store_true", help="planar (experiment): pool-and-sheet cells, the surface the higher of a level pool at the tailwater and a sheet on the plane (mixed_cells.Pool_tables)")
    ap.add_argument("--blend-relax", type=float, default=0.0, help="--planar-blend: time (s) over which theta moves to its new value")
    ap.add_argument("--var-tilt", action=argparse.BooleanOptionalAction, default=None, help="the variable-tilt planar cell (mixed_cells.Tilt_tables), the default planar cell since 2026-12-04; --no-var-tilt gives the plain planar cell of the earlier runs")
    ap.add_argument("--ground-fit", action="store_true", help="planar: the plane by mixed_cells.fit_planes_ground (the channel left out), 2026-12-04")
    ap.add_argument("--tilt-sheet", type=int, choices=[0, 1, 2, 3], default=0, help="variable tilt: 1 a cell whose water does not reach its plane anywhere takes no one-sided neighbour for alpha; 2 such a cell has alpha 0 (mixed_cells.TILT_SHEET)")
    ap.add_argument("--edge-cap", type=int, choices=[0, 1, 2, 3], default=0, help="the discharge a side sends through an edge is at most |q| x area / inradius (mixed_cells.EDGE_CAP): 1 applied, 2 counted only")
    ap.add_argument("--tilt-over", type=int, default=0, help="storage study: the variable-tilt cell's storage from samples x this many points a cell (0: 64, as it was)")
    ap.add_argument("--tilt-store", type=int, default=2, choices=[0, 1, 2], help="variable-tilt tables: 2 (the default since 2026-12-06) sample arrays for the planar cells only and without the unsorted samples (same numbers but for rounding); 1 for the planar cells only (same numbers); 0 as they were")
    ap.add_argument("--kc-floor", type=float, default=1.0, help="variable tilt: the planar table's conveyance is never less than this share of the conveyance of the cell's own storage samples (1: the default since 2026-12-05; 0.5: 2026-12-04; 0: off, as before)")
    ap.add_argument("--ditch-slope", type=int, default=0, help="experiment (2026-12-05, off): the water of a variable-tilt cell that holds a ditch slopes along the ditch by its one-level share (mixed_cells.DITCH_SLOPE); 1: always, 2: only with its water below its plane; 3, 4: as 1, 2 with the direction from the cell's own bed (cells whose low ground is not a line across them are not marked; 5: as 4 with only the neighbours along the ditch)")
    ap.add_argument("--wall-mirror", choices=["point", "normal"], default="normal", help="the image of a cell behind a boundary edge, for its gradients: across the wall's line (normal, the default since 2026-12-05), or through the middle of the edge (point, as before)")
    ap.add_argument("--tilt-ramp", type=float, nargs=2, default=[0.1, 0.5], help="variable tilt: no tilt below the first share of the plane's slope, all of it from the second (the second below about 0.6: the planar steady state asks for 0.62 and up)")
    ap.add_argument("--thin-layer", action="store_true", help="mixed, cells with one level (experiment): Stelling's thin layer calculation at the edges that fall free (mixed_cells.Mixed_cells, thin)")
    ap.add_argument("--thin-plain", action="store_true", help="--thin-layer: the thin layer depth is volume / area as in the paper, water below the edge's lowest bed included")
    ap.add_argument("--thin-no-friction", action="store_true", help="--thin-layer: leave the friction as it is (the tables' conveyance at the level)")
    ap.add_argument("--probe", type=float, nargs=2, help="--planar-blend: print theta's history in the cell nearest this point (in the frame of the ground)")
    ap.add_argument("--show-mesh", type=Path, help="save a picture of the mesh here and stop")
    ap.add_argument("--ditches", action="store_true", help="a level ditch 0.8 m wide and 0.5 m deep along the middle of every row of the second of --heights")
    ap.add_argument("--planar", action="store_true", help="mixed: the subgrid cells take a reference plane fitted to their bed (stage and depth above it go to the edges)")
    ap.add_argument("--split-across", action="store_true", help="mixed, --ditches: at the edges the southward discharge is uniform along the edge, not shared by conveyance")
    ap.add_argument("--tensor-full", action="store_true", help="mixed, --tensor: the whole tensor friction, not its part along the discharge")
    ap.add_argument("--tensor", action="store_true", help="mixed, --ditches: friction from the conveyance of the ditch and the ground in series, along the discharge")
    ap.add_argument("--edge-breaks", action="store_true", help="mixed: the subfaces of an edge are placed where its bed steps (at most --edge-nsub)")
    ap.add_argument("--planar-friction", choices=["coupled", "uncoupled", "paths"], default="paths", help="mixed, --tensor-full: form of the tensor friction")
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
    import mixed_cells as _mc
    _mc.KC_FLOOR = float(args.kc_floor)
    _mc.TILT_OVER, _mc.TILT_STORE = int(args.tilt_over), int(args.tilt_store)
    _mc.EDGE_CAP = int(args.edge_cap)
    _mc.WALL_MIRROR = args.wall_mirror
    _mc.DITCH_SLOPE = args.ditch_slope
    _mc.TILT_SHEET = int(args.tilt_sheet)
    if args.var_tilt is None:                      # the default planar cell, where it can be built
        args.var_tilt = bool(args.solver == "mixed" and args.planar and args.tensor and args.tensor_full and args.standard == "none"
                             and not args.planar_blend and not args.pool_sheet)
        if args.solver == "mixed" and args.planar and not args.var_tilt:
            print("    plain planar cells: variable tilt needs --tensor --tensor-full --standard none and no blend or pool", flush=True)
    import anuga
    q = args.q * 1.0e-3
    anuga.g = args.g                                                     # read by the subgrid operator
    bed, manning = make_bed()
    ditch_y = np.zeros(0)
    if args.ditches:
        ys = np.r_[0.0, row_lines(args.row, args.heights), LY]
        ditch_y = 0.5 * (ys[1:] + ys[:-1])[1::len(args.heights)]
        bed, manning = make_bed(ditch_y)
    cr, sr = np.cos(np.radians(args.rotate)), np.sin(np.radians(args.rotate))
    turn = lambda x, y: (cr * np.asarray(x, float) - sr * np.asarray(y, float), sr * np.asarray(x, float) + cr * np.asarray(y, float))
    off = np.zeros(2)                                                              # the mesh's origin: anuga moves a mesh with negative coordinates
    back = lambda x, y: (cr * (np.asarray(x, float) + off[0]) + sr * (np.asarray(y, float) + off[1]), cr * (np.asarray(y, float) + off[1]) - sr * (np.asarray(x, float) + off[0]))
    along = (1.0, 0.0) if args.xy_directions else (float(cr), float(sr))          # the direction the code takes the ditches to run in
    down = np.array([-sr * SLOPE, cr * SLOPE])                                     # the gradient of the ground
    if args.rotate:
        assert args.solver == "mixed" and args.standard == "none" and args.tilt is None and not args.free_mesh and not args.level_on_ditch and not args.start_depth
        bed0, manning0 = bed, manning
        bed, manning = (lambda x, y: bed0(*back(x, y))), (lambda x, y: manning0(*back(x, y)))
    domain = row_domain(args.row, args.heights, args.dx, turn if args.rotate else None)
    off[:] = domain.geo_reference.get_xllcorner(), domain.geo_reference.get_yllcorner()
    if args.tilt is not None or args.free_mesh:
        assert args.solver != "mixed" or args.standard == "none"
        domain = tilted_domain(args.row, args.tilt or 0.0, args.dx, args.free_mesh)
        v = domain.nodes[domain.triangles]
        e = np.stack([np.linalg.norm(v[:, (i + 1) % 3] - v[:, (i + 2) % 3], axis=1) for i in range(3)], axis=1)
        ang = np.degrees(np.arccos(np.clip((e[:, [1, 2, 0]] ** 2 + e[:, [2, 0, 1]] ** 2 - e ** 2) / (2 * e[:, [1, 2, 0]] * e[:, [2, 0, 1]]), -1, 1)))
        held = ((ditch_y[None, :] > v[:, :, 1].min(axis=1)[:, None] - 0.5 * DITCH_WIDTH) & (ditch_y[None, :] < v[:, :, 1].max(axis=1)[:, None] + 0.5 * DITCH_WIDTH)).sum(axis=1)
        print(f"    mesh {'free' if args.free_mesh else f'tilted {args.tilt:g} deg'}: {len(domain)} cells, smallest angle {ang.min():.1f} deg, {int((ang.min(axis=1) < 20).sum())} cells under 20 deg, "
              f"area {domain.areas.min():.1f} to {domain.areas.max():.1f} m2; cells holding 0 / 1 / 2 / more ditches: {[int((held == m).sum()) for m in (0, 1, 2)] + [int((held > 2).sum())]}", flush=True)
        if args.show_mesh:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 11))
            ax.triplot(domain.nodes[:, 0], domain.nodes[:, 1], domain.triangles, lw=0.5, color="k")
            for y in ditch_y:
                ax.axhline(y, color="b", lw=0.8)
            ax.set_aspect("equal")
            fig.savefig(args.show_mesh, dpi=70, bbox_inches="tight")
            return
    domain.set_store(False)
    domain.set_flow_algorithm("DE0")
    mode = args.mode or ("legacy" if args.solver in ("subp1", "mixed") else "unified")
    domain.set_compute_mode(mode)
    domain.set_low_froude(1)
    domain.set_tangential_upwind(True)
    domain.g = args.g                                                    # after set_flow_algorithm, which resets it
    n, area, cen, nodes, tris = len(domain), domain.areas, domain.centroid_coordinates, domain.nodes, domain.triangles
    cenu, nodesu = np.stack(back(cen[:, 0], cen[:, 1]), axis=1), np.stack(back(nodes[:, 0], nodes[:, 1]), axis=1)    # in the frame of the ground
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
            kind = np.searchsorted(row_lines(args.row, args.heights), cenu[:, 1]) % len(args.heights or [args.row])
            standard = {"all": np.ones(n, bool), "none": np.zeros(n, bool), "first": kind == 0}[args.standard]
            zlev, nlev = zsub, nsub
            if args.planar:
                plane_c, fitted = mixed_cells.fit_planes(nodes, tris, bed)
                if args.ground_fit:
                    # the plane fitted to the ground with what lies over 0.1 m below it left out; the rule (kept >= 0.5 of the samples, slope <= 0.05) is reported, not applied here
                    plane_c, fitted, kept_g = mixed_cells.fit_planes_ground(nodes, tris, bed)
                    rule_g = (kept_g >= 0.5) & (np.hypot(*fitted.T) <= 0.05)
                    print(f"    ground fit: by the rule planar {int(rule_g.sum()):,} of {len(rule_g):,} cells (kept at least {kept_g.min():.3f}, slope at most {np.hypot(*fitted.T).max():.4f})", flush=True)
                zsub, nsub = mixed_cells.planar_samples(nodes, tris, bed, manning, args.samples, fitted)
                print(f"    planes fitted: level at the centroid within {1000*np.abs(plane_c - SLOPE*cenu[:, 1]).max():.3f} mm of the ground, "
                      f"gradient within {np.abs(fitted - down).max():.2e}", flush=True)
            zsub[standard] = bed(cen[:, 0], cen[:, 1])[standard][:, None]          # a plane: the bed at the centroid
            tables = SubgridTables(zsub, area, nsub)
            ew = None
            if args.edge_breaks:
                assert not standard.any()
                ez, ein, ew = mixed_cells.edge_rows_breaks(domain, tables, bed, manning, args.edge_nsub, clamp=np.full(n, not args.planar))
                print(f"    subfaces at the steps of the bed: {(ew > 0).sum(axis=1).mean():.1f} an edge on average, at most {args.edge_nsub}", flush=True)
            else:
                ez, ein = mixed_cells.edge_rows(domain, tables, bed, manning, args.edge_nsub, standard, clamp=standard | (not args.planar))
            if args.tensor:
                tables.tlev, tables.tR = across_tensor(tables, nodes, tris, cen, bed, manning, fall=SLOPE if args.planar else 0.0, direction=along)
            if args.planar_blend:
                assert args.planar and args.tensor and args.tensor_full and not standard.any()
                tables = mixed_cells.Blend_tables(tables, SubgridTables(zlev, area, nlev))
            if args.pool_sheet:
                assert args.planar and args.tensor and args.tensor_full and not standard.any() and not args.planar_blend
                tables = mixed_cells.Pool_tables(tables, SubgridTables(zlev, area, nlev), nodes, tris, bed, fitted, ~standard, args.samples)
                tables.start = "sheet" if args.start_depth else "level"
            if args.var_tilt:
                assert args.planar and args.tensor and args.tensor_full and not standard.any() and not args.planar_blend and not args.pool_sheet
                tables = mixed_cells.tilt_tables(tables, nodes, tris, bed, manning, fitted, args.samples)
                tables.alpha[:] = 1.0 if args.start_depth else 0.0         # a sheet at the start, or dry (alpha is then set by the first water)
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
    top = np.flatnonzero(cenu[:, 1] > LY - TOP)
    anuga.Rate_operator(domain, rate=q * W / area[top].sum(), indices=top)
    if sub:
        op = Subgrid_storage_operator(domain, tables, cap_min_fraction=0.0, cfl=0.5, conveyance_friction=True, edge_z=ez,
                                      cap_exponent=0.0, drain_limiter=True, edge_invn=ein,
                                      tensor=args.tensor and not args.tensor_full, tensor_form="flow")
        op.set_initial_level(np.maximum(tables.zmin, SLOPE * cenu[:, 1] + 1.0e-3 * args.start_depth if args.start_depth else tables.zmin))
        if args.solver == "subp1":
            op.enable_p1_level(beta=args.p1_beta, min_sub=args.p1_min_sub)                        # the cell's betas are zero: give the limiter its own
        if args.solver == "mixed":
            at = cen.copy()
            if args.level_on_ditch:
                near = ditch_y[np.abs(cen[:, 1:2] - ditch_y).argmin(axis=1)]
                at[:, 1] = np.where(~standard & (np.abs(cen[:, 1] - near) < 0.5 * min(args.heights)), near, cen[:, 1])
            plane = np.tile(down, (n, 1))
            if args.planar:
                plane = np.where(standard[:, None], plane, fitted)
            else:
                plane_c = None
            mix = mixed_cells.Mixed_cells(domain, op, standard, plane, beta=args.beta, min_sub=args.min_sub,
                                          slope_subgrid=args.slope_subgrid, at=at, planar=~standard if args.planar else None, plane_c=plane_c,
                                          split=np.where(standard[:, None], -1.0, [-1.0, 1.0]) if args.split_across else None,
                                          tensor_full=args.tensor and args.tensor_full, widths=ew, friction_form=args.planar_friction,
                                          direction=np.tile(along, (n, 1)), dry_uphill_level=args.dry_uphill_level,
                                          blend=args.planar_blend, blend_relax=args.blend_relax, blend_tilt=args.blend_tilt,
                                          split_rule=args.split_rule, split_relax=args.split_relax, blend_source=args.blend_source, blend_down=args.blend_down, pool=args.pool_sheet, thin=args.thin_layer, thin_sill=not args.thin_plain, thin_friction=not args.thin_no_friction, vtilt=args.var_tilt, tilt_ramp=tuple(args.tilt_ramp))
            if args.planar_blend and args.probe:
                mix.probe = int(np.argmin(np.hypot(*(cenu - args.probe).T)))
    if args.start_depth:
        if not sub:
            domain.set_quantity("stage", elev.centroid_values + 1.0e-3 * args.start_depth, location="centroids")
        domain.set_quantity("ymomentum", -q, location="centroids")
    w, z, ym = stage.centroid_values, elev.centroid_values, domain.quantities["ymomentum"].centroid_values
    xm = domain.quantities["xmomentum"].centroid_values
    vy = nodesu[tris][:, :, 1]
    ylow = vy.min(axis=1)                                                # south side of each cell
    base = (np.abs(vy - ylow[:, None]) < 1e-6).sum(axis=1) == 2          # its south side is an edge (not a corner)
    mid = (cenu[:, 1] > 100.0) & (cenu[:, 1] < 300.0)
    hn = (q * MANNING / np.sqrt(SLOPE)) ** 0.6
    name = f"{args.solver} row {args.row:g} m, q {args.q:g} L/s/m"
    part = {"all": mid}
    if args.solver == "mixed":
        name += (f", standard {args.standard}" + (f", rows {args.heights} m" if args.heights else "") + (", ditches" if args.ditches else "")
                 + (f", mesh tilted {args.tilt:g} deg" if args.tilt is not None else "") + (", free mesh" if args.free_mesh else "") + (f", all turned {args.rotate:g} deg" + (", directions left x and y" if args.xy_directions else "") if args.rotate else "") + (", planar subgrid cells" if args.planar else "") + (", blend (" + args.blend_tilt + ")" + (f" relax {args.blend_relax:g} s" if args.blend_relax else "") if args.planar_blend else "") + (", tensor" if args.tensor else "") + (", pool and sheet" if args.pool_sheet else "") + (f", variable tilt (ramp {args.tilt_ramp[0]:g}-{args.tilt_ramp[1]:g})" if args.var_tilt else "") + (", uniform split across" if args.split_across else "") + (", split rule " + args.split_rule if args.split_rule != "fixed" else "") + (", sloping level in the subgrid cells" if args.slope_subgrid else "") + (", level on the ditch" if args.level_on_ditch else ""))
        part = {"standard": mid & standard, "subgrid": mid & ~standard}
    print(f"==> {name}: {n:,} cells, fall across a cell {1000*SLOPE*args.row:.1f} mm, Manning depth {1000*hn:.1f} mm, "
          f"overfall depth {1000*(q/1.705)**(2/3):.1f} mm, mode {mode}", flush=True)
    assert domain.g == args.g
    b_prev, t_prev, steps, t0, hist, t90 = 0.0, 0.0, 0, time.time(), [], None
    blend = args.solver == "mixed" and args.planar_blend
    vol0, budget, thist, dprev = float(((w - z) * area).sum()), 0.0, [], np.zeros(3)

    def theta_now():
        wetm = mid & (w - z > 1.0e-5)
        th = tables.theta[wetm] if wetm.any() else np.zeros(1)
        return [float(th.min()), float(np.median(th)), float(th.max())]
    for t in domain.evolve(yieldstep=300.0, finaltime=args.max_hours * 3600.0):
        steps += domain.number_of_steps
        b = float(domain.get_boundary_flux_integral())
        qout = -(b - b_prev) / (t - t_prev) / W if t > t_prev else 0.0
        b_prev, t_prev = b, t
        hist.append(qout / q)
        if t90 is None and qout > 0.9 * q:
            t90 = t
        budget = float(((w - z) * area).sum()) - vol0 - q * W * t - (mix.boundary_volume if args.solver == "mixed" and args.tensor_full else b)
        if blend:
            dd, mx = mix.dtheta - dprev, float(mix.dtheta[2])
            mix.dtheta[2] = 0.0                                          # the largest change a step since the last report
            dprev = mix.dtheta.copy()
            thist.append([t] + theta_now() + [float(dd[1] / max(dd[0], 1.0)), mx])
        if t % 3600.0 < 1e-9 or (blend and t <= 3600.0 and t % 600.0 < 1e-9):
            print(f"   {t/3600:5.2f} h  outflow/inflow {qout/q:6.3f}  mean depth, mid plane {1000*((w-z)*area)[mid].sum()/area[mid].sum():6.2f} mm"
                  + (f"  theta (wet cells, mid plane) min {thist[-1][1]:.3f} median {thist[-1][2]:.3f} max {thist[-1][3]:.3f}; change a step, mean {thist[-1][4]:.2e} largest {thist[-1][5]:.2e}; "
                     f"wet cells {int((w - z > 1e-5).sum())}; time step {domain.timestep:.3f} s; volume budget {budget:+.1e} m3" if blend else ""), flush=True)
        if len(hist) >= 6 and all(abs(r - 1.0) < args.tol for r in hist[-6:]):
            break
    if HOOK is not None:
        HOOK(locals())
    depth = float(((w - z) * area)[mid].sum() / area[mid].sum())
    spill = float(np.average((w - SLOPE * ylow)[mid & base], weights=area[mid & base])) if (mid & base).any() else float("nan")    # level above the south edge
    apex = float(np.average((w - SLOPE * ylow)[mid & ~base], weights=area[mid & ~base]))   # ... above the south corner
    ground = 1000 * float(np.average((w - SLOPE * cenu[:, 1])[mid], weights=area[mid]))    # level above the ground at the centroid
    by_kind = {k: 1000 * float(((w - z) * area)[m].sum() / area[m].sum()) for k, m in part.items() if m.any()}
    rec = dict(solver=args.solver, dry_uphill_level=args.dry_uphill_level, rotate=args.rotate, xy_directions=args.xy_directions, tilt=args.tilt, free_mesh=args.free_mesh, tensor_full=args.tensor_full, edge_nsub=args.edge_nsub, samples=args.samples, edge_breaks=args.edge_breaks, planar_friction=args.planar_friction, row=args.row, q_Ls=args.q, standard=args.standard, heights=args.heights, dx=args.dx, beta=args.beta, ditches=args.ditches, planar=args.planar, tensor=args.tensor, split_across=args.split_across, slope_subgrid=args.slope_subgrid, level_on_ditch=args.level_on_ditch,
               depth_by_kind_mm=by_kind, ground_depth_mm=ground, g=args.g, start_depth_mm=args.start_depth, p1_min_sub=args.p1_min_sub, ncell=int(n), mode=mode, steady=bool(abs(hist[-1] - 1.0) < args.tol),
               hours=t / 3600.0, t90_hours=None if t90 is None else t90 / 3600.0, out_over_in=hist[-1], manning_depth_mm=1000 * hn,
               mean_depth_mm=1000 * depth, spill_depth_mm=1000 * spill, corner_depth_mm=1000 * apex, overfall_q_Ls=1000 * 1.705 * max(spill, 0.0) ** 1.5,
               mean_qy_Ls=-1000 * float(np.average((cr * ym - sr * xm)[mid], weights=area[mid])), mean_qx_Ls=1000 * float(np.average((cr * xm + sr * ym)[mid], weights=area[mid])), steps=int(steps), wall_s=time.time() - t0,
               split_rule=args.split_rule, split_relax=args.split_relax, planar_blend=bool(blend), pool_sheet=bool(args.pool_sheet), thin_layer=bool(args.thin_layer), thin_plain=bool(args.thin_plain), thin_no_friction=bool(args.thin_no_friction),
               **(dict(thin_cells_last=int((mix.thin_out[:, 0] < 1.0).sum()), thin_cells_mean=float(mix.thin_stat[1] / max(mix.thin_stat[0], 1.0)),
                       thin_changes_a_step=float(mix.thin_stat[2] / max(mix.thin_stat[0], 1.0)), thin_changes_max=float(mix.thin_stat[3]),
                       thin_factor_mid=[float(v) for v in np.percentile(mix.thin_out[:, 0], [0, 50, 100])]) if args.thin_layer else {}),
               var_tilt=bool(args.var_tilt), tilt_ramp=list(args.tilt_ramp), kc_floor=float(args.kc_floor), tilt_over=int(args.tilt_over), tilt_store=int(args.tilt_store), tilt_sheet=int(args.tilt_sheet), wall_mirror=args.wall_mirror, ditch_slope=int(args.ditch_slope), edge_cap=int(args.edge_cap), **(dict(alpha_mid_min_mean=[float(tables.alpha[mid & (w - z > 1.0e-5)].min(initial=9.0)), float(tables.alpha[mid & (w - z > 1.0e-5)].mean())], alpha_under_1_wet=int((tables.alpha[w - z > 1.0e-5] < 1.0 - 1.0e-9).sum()), alpha_change_mean=float(tables.stat[2] / max(tables.stat[0], 1.0))) if args.var_tilt else {}), **(dict(pool_counts=tables.counts.tolist(), pool_flips=int(tables.flips)) if args.pool_sheet else {}), blend_source=args.blend_source, blend_down=args.blend_down, blend_relax=args.blend_relax, blend_tilt=args.blend_tilt, volume_budget_m3=budget, volume_m3=float(((w - z) * area).sum()))
    if blend:
        rec.update(theta_min_med_max=theta_now(), theta_series=thist)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.state is not None:
        Q = domain.quantities
        extra = dict(edge_z=domain.subgrid_edge_z, edge_invn=domain.subgrid_edge_invn, neff=domain.subgrid_cell_neff) if sub else {}
        if args.solver == "mixed":
            extra.update(slot_flux=domain._subgrid_slot_flux, zeta_edge=mix.zeta_ev, rows=mix.rz, friction=Q["friction"].centroid_values,
                         neighbour_edges=domain.neighbour_edges, cen=cen)
        np.savez(args.state, nodes=nodes, tris=tris, neighbours=domain.neighbours, normals=domain.normals, edgelengths=domain.edgelengths,
                 area=area, level=w, bed=z, xmom=Q["xmomentum"].centroid_values, ymom=ym, stage_edge=stage.edge_values,
                 height_edge=Q["height"].edge_values, ymom_edge=Q["ymomentum"].edge_values, g=args.g, q=q, row=args.row, **extra)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"==> {name}: {'steady' if rec['steady'] else 'NOT steady'} after {rec['hours']:.2f} h (90% of the inflow out by "
          f"{rec['t90_hours']} h); mean depth {rec['mean_depth_mm']:.2f} mm (Manning {1000*hn:.2f}); level above the south edge of a cell "
          f"{rec['spill_depth_mm']:.2f} mm (above the south corner of the cells between, {rec['corner_depth_mm']:.2f}); {steps:,} steps, {rec['wall_s']:.0f} s", flush=True)
    if args.var_tilt:
        print(f"    alpha at the end: mid plane min {rec['alpha_mid_min_mean'][0]:.3f} mean {rec['alpha_mid_min_mean'][1]:.3f}; wet cells under 1: {rec['alpha_under_1_wet']} of {int((w - z > 1.0e-5).sum())}; "
              f"mean change a step {rec['alpha_change_mean']:.2e}; volume budget {budget:+.2e} m3 of {rec['volume_m3']:.1f}", flush=True)
    if blend:
        tm = theta_now()
        last = np.array(thist[-6:])
        print(f"    theta at the end (wet cells, mid plane): min {tm[0]:.4f} median {tm[1]:.4f} max {tm[2]:.4f}; over the last 30 min its change a step was {last[:, 4].mean():.2e} in the mean, "
              f"{last[:, 5].max():.2e} at most; volume budget {budget:+.2e} m3 of {rec['volume_m3']:.1f}", flush=True)
        if mix.probe is not None:
            P = np.array(mix.probe_hist)
            np.save(str(args.out) + ".probe.npy", P)
            print(f"    probe cell at {cenu[mix.probe].round(1).tolist()}: last 12 steps t, dt, theta, theta_raw, h mm, level, qx, qy")
            for r in P[-12:]:
                print(f"      {r[0]:10.2f} {r[1]:.3f} {r[2]:.5f} {r[3]:.5f} {1000*r[4]:8.3f} {r[5]:.5f} {r[6]:+.3e} {r[7]:+.3e}")
    if args.solver == "mixed":
        mix.cap_report({"all cells": np.ones(len(mid), bool), "mid plane cells": mid})
        print(f"    level above the ground at the centroid {ground:.2f} mm; mean depth by kind of cell, mm: {({k: round(v, 2) for k, v in by_kind.items()})}; share of cell-steps with the gradient "
              f"cut back: stage {mix.limited[0] / max(mix.calls * mix.tilt.sum(), 1):.3f}, depth {mix.limited[1] / max(mix.calls * mix.tilt.sum(), 1):.3f}", flush=True)


if __name__ == "__main__":
    main()
