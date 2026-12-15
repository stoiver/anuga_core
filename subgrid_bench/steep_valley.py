"""A stream between two steep slopes inside one cell (#508, phase 2 test, 2026-12-09).

A straight valley 600 m long and 120 m wide runs south. Its section is a trapezoid: a level floor FLOOR wide (4 m)
between side slopes of SIDE (0.2), and the whole falls along its length at S0 (0.02). Manning 0.04 everywhere.
Water enters over the top 20 m of the floor (steps of steady discharge, --q) or as rain on the whole valley
(--rain, mm/h), each step held --hold seconds, and leaves over a free fall at the south side.

    bed(x, y) = S0 y + SIDE max(|x - XC| - FLOOR / 2, 0)

Known exactly: in uniform flow the depth h0 on the floor satisfies
    Q = sqrt(S0) / n (FLOOR h0^(5/3) + (3 / 4) h0^(8/3) / SIDE)
(the shallow water equations' own friction, depth by depth across the section; no side-wall term).

    python steep_valley.py SOLVER MESH [--row 10] [--q 1 3 6] [--rain 0] [--name NAME]

SOLVER  std      standard solver, bed at the centroids, second order (the reference on MESH fine)
        sub      subgrid tables, one level a cell, first order (the production operator, as sheet_slope.py sub)
        subfall  the same with the stream's fall inside each cell taken out of the cell's beds (stream_fall.py),
                 as the Towradgi runs
        planar   the bench kernel's planar cell with variable tilt (mixed_cells.py), every cell; --ditch-slope 5
                 for the water sloping along the channel
MESH    fine     the reference mesh: cells of --fine-area (0.5 m2) within 12 m of the thalweg, 4 m2 outside
        rows     rows of triangles --row deep and twice as wide, the rows square to the valley
        tiltA    the same rows laid at A degrees to that (tilt30, tilt45, ...)
        free     Triangle's own mesh of cells no larger than a row cell

Writes results_steep/<name>/summary.json and series.npz (see main).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

W, LY, TOP = 120.0, 600.0, 20.0
SECTIONS = (500.0, 400.0, 300.0, 200.0, 100.0, 0.0)      # discharge through these lines, by the volume upstream
REACH = (100.0, 500.0)                                   # the reach the profiles are scored on


def normal_depth(Q, floor, side, s0, n):
    """The depth on the floor in uniform flow (see the module's note)."""
    lo, hi = 0.0, 20.0
    for _ in range(80):
        h = 0.5 * (lo + hi)
        if np.sqrt(s0) / n * (floor * h ** (5 / 3) + 0.75 * h ** (8 / 3) / side) < Q:
            lo = h
        else:
            hi = h
    return 0.5 * (lo + hi)


def profile_functions(args):
    """The section across the valley (bed above the thalweg) and Manning's n, as functions of x."""
    xc = args.xc
    if args.profile == "trap":
        return (lambda x: args.side * np.maximum(np.abs(x - xc) - 0.5 * args.floor, 0.0), lambda x: args.manning + 0.0 * x)
    a = 0.5 * args.floor; b = a + args.bank_w; c = b + args.fp_width
    D, fs, sd = args.chan_depth, args.fp_slope, args.side
    def cross(x):
        r = np.abs(x - xc)
        return np.where(r < a, 0.0, np.where(r < b, D * (r - a) / args.bank_w, np.where(r < c, D + fs * (r - b), D + fs * args.fp_width + sd * (r - c))))
    return cross, (lambda x: np.where(np.abs(x - xc) < b, args.n_chan, args.n_fp))


def normal_depth_profile(Q, cross, nfun, s0):
    """Uniform flow on any section, depth by depth across it (no lateral exchange): the depth at the thalweg."""
    xs = np.arange(0.005, W, 0.01); zc, nc = cross(xs), nfun(xs)
    lo, hi = 0.0, 20.0
    for _ in range(80):
        h = 0.5 * (lo + hi)
        if np.sqrt(s0) * (np.maximum(h - zc, 0.0) ** (5 / 3) / nc).sum() * 0.01 < Q:
            lo = h
        else:
            hi = h
    return 0.5 * (lo + hi)


def steps_fn(values, hold):
    v = [float(u) for u in values]
    return lambda t: v[min(int(t // hold), len(v) - 1)]


def build_mesh(args):
    import anuga
    import sheet_slope as SS
    SS.W, SS.LY = W, LY
    if args.mesh == "fine":
        xc, half = args.xc, args.fine_half
        inner = [[xc - half, 0.0], [xc + half, 0.0], [xc + half, LY], [xc - half, LY]]
        # the corner points of the inner strip must be points of the outline
        polygon = [[0.0, 0.0], [xc - half, 0.0], [xc + half, 0.0], [W, 0.0], [W, LY], [xc + half, LY], [xc - half, LY], [0.0, LY]]
        tags = {"outlet": [0, 1, 2], "wall": [3, 4, 5, 6, 7]}
        toe = [[[xc + s * 0.5 * args.floor, 0.0], [xc + s * 0.5 * args.floor, LY]] for s in (-1.0, 1.0)]
        edges = [[inner[0], inner[3]], [inner[1], inner[2]]]
        from anuga.pmesh.size_field import Size_field                      # cells of fine_area in the strip, 4 m2 outside
        cs = 1.0
        gx = np.arange(0.5 * cs, W, cs)
        a = np.where(np.abs(gx - xc) < half, args.fine_area, args.outer_area)
        field = Size_field(np.tile(a, (int(LY / cs), 1)), 0.0, 0.0, cs)
        return anuga.create_domain_from_regions(polygon, tags, maximum_triangle_area=args.outer_area, breaklines=toe + edges, size_field=field)
    if args.mesh == "rows":
        return SS.row_domain(args.row, None, args.dx)
    if args.mesh == "free":
        if args.dam > 0.0:                                               # 2026-12-15: a breakline along the embankment's crest, as the Towradgi crest lines
            area = 1.0001 * 0.5 * args.row * (args.dx or 2.0 * args.row)
            poly = [[0.0, 0.0], [W, 0.0], [W, 55.0], [W, LY], [0.0, LY], [0.0, 55.0]]
            return anuga.create_domain_from_regions(poly, {"outlet": [0], "wall": [1, 2, 3, 4, 5]}, maximum_triangle_area=area, breaklines=[[[0.0, 55.0], [W, 55.0]]])
        return SS.tilted_domain(args.row, 0.0, args.dx, True)
    assert args.mesh.startswith("tilt"), args.mesh
    return SS.tilted_domain(args.row, float(args.mesh[4:]), args.dx)


def mesh_report(domain, args, bed, out):
    v = domain.nodes[domain.triangles]
    e = np.stack([np.linalg.norm(v[:, (i + 1) % 3] - v[:, (i + 2) % 3], axis=1) for i in range(3)], axis=1)
    ang = np.degrees(np.arccos(np.clip((e[:, [1, 2, 0]] ** 2 + e[:, [2, 0, 1]] ** 2 - e ** 2) / (2 * e[:, [1, 2, 0]] * e[:, [2, 0, 1]]), -1, 1)))
    amin = ang.min(axis=1)
    wide = v[:, :, 0].max(axis=1) - v[:, :, 0].min(axis=1)
    on = (v[:, :, 0].min(axis=1) < args.xc) & (v[:, :, 0].max(axis=1) > args.xc)
    rep = dict(cells=int(len(domain)), smallest_angle=float(amin.min()), under_20=int((amin < 20).sum()), under_28=int((amin < 27.9).sum()),
               area_min=float(domain.areas.min()), area_max=float(domain.areas.max()), inradius_min=float(np.asarray(domain.radii).min()),
               thalweg_cells=int(on.sum()), thalweg_cell_width_mean=float(wide[on].mean()), thalweg_cell_area_mean=float(domain.areas[on].mean()))
    print(f"==> mesh {args.mesh}: {rep['cells']:,} cells, smallest angle {rep['smallest_angle']:.1f} deg ({rep['under_28']} under 28, {rep['under_20']} under 20), "
          f"area {rep['area_min']:.2f} to {rep['area_max']:.2f} m2, smallest inradius {rep['inradius_min']:.3f} m; cells on the thalweg {rep['thalweg_cells']}, "
          f"mean width {rep['thalweg_cell_width_mean']:.1f} m ({rep['thalweg_cell_width_mean'] / args.floor:.1f} floors), mean area {rep['thalweg_cell_area_mean']:.1f} m2", flush=True)
    if out is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(11, 9))
        for ax, (y0, y1, x0, x1) in zip(axs, ((0.0, LY, 0.0, W), (280.0, 320.0, args.xc - 20.0, args.xc + 20.0))):
            ax.triplot(domain.nodes[:, 0], domain.nodes[:, 1], domain.triangles, lw=0.3, color="k")
            for s in (-1.0, 1.0):
                ax.axvline(args.xc + s * 0.5 * args.floor, color="b", lw=0.8)
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
        axs[0].set_title(f"{args.mesh}: {rep['cells']:,} cells, smallest angle {rep['smallest_angle']:.1f} deg")
        axs[1].set_title("y 280 to 320 m; blue: the floor's edges")
        fig.savefig(out, dpi=80, bbox_inches="tight")
        plt.close(fig)
    return rep


def fall_samples(domain, bed, args, finder, manning=None):
    """Storage samples with the stream's fall inside each cell taken out, by stream_fall.stream_fall on a raster
    of the bed (the Towradgi recipe: tow_subgrid.py), then the lip clamp of that script. Returns zsub, nsub and
    the largest fall taken out of each cell."""
    from ditch_plane import halton
    from stream_fall import stream_fall
    from subgrid_tables import SubgridTables, edge_subface_beds
    pix = args.fall_pix
    xs, ys = np.arange(0.5 * pix, W, pix), np.arange(0.5 * pix, LY, pix)
    X, Y = np.meshgrid(xs, ys)
    zr = bed(X, Y)
    own = np.asarray(finder(X.ravel(), Y.ravel())).reshape(X.shape)
    seeds = np.zeros(X.shape, bool)
    seeds[0, :] = True
    # routed on the bed with a slight V (1 mm a metre) across the floor: on the level floor every column of pixels
    # drains straight down the valley on its own and none of them drains enough to be the stream (2026-12-09)
    zroute = zr + (1.0e-3 * np.abs(X - args.xc) if args.fall_route_v else 0.0)
    fall, strm, _, zf = stream_fall(zroute.astype(float), own, seeds, pix, args.fall_area * 1.0e4, 0.25)
    fall = np.asarray(fall, float).reshape(X.shape)
    fall = np.where(own >= 0, fall, 0.0)
    wide = np.zeros(len(domain), bool)
    exitz = lowz = np.zeros(0)
    if args.fall_floor is not None:
        # experiment (2026-12-09): every cell whose lowest ground lies within fall_floor of the stream beside it takes the
        # stream's fall abeam of each of its pixels, down to the stream's level abeam of the cell's lowest end
        from scipy.ndimage import distance_transform_edt
        iy, ix = distance_transform_edt(~np.asarray(strm, bool).reshape(X.shape), return_indices=True)[1]
        zab = (np.asarray(zf, float).reshape(X.shape) - (1.0e-3 * np.abs(X - args.xc) if args.fall_route_v else 0.0))[iy, ix]
        ok = own >= 0
        exitz, hmin = np.full(len(domain), np.inf), np.full(len(domain), np.inf)
        np.minimum.at(exitz, own[ok], zab[ok])
        lowz = exitz.copy()
        if args.fall_exit > 0.0:
            # the exit level at the outflow edges (2026-12-09): the mean of the stream's level abeam of the cell's edges, each weighted by its
            # length x its outward normal's component down the stream (the fall of the abeam level across the cell gives the direction)
            nd, tr = domain.nodes, domain.triangles
            n_ = len(domain)

            def look(px, py):
                return zab[np.clip((py / pix).astype(int), 0, len(ys) - 1), np.clip((px / pix).astype(int), 0, len(xs) - 1)]
            Vx, Vy = nd[tr][:, :, 0], nd[tr][:, :, 1]
            cx, cy = Vx.mean(axis=1, keepdims=True), Vy.mean(axis=1, keepdims=True)
            zv = look(Vx + 0.05 * (cx - Vx), Vy + 0.05 * (cy - Vy))               # at the vertices, just inside
            A_ = np.stack([Vx[:, 1] - Vx[:, 0], Vy[:, 1] - Vy[:, 0], Vx[:, 2] - Vx[:, 0], Vy[:, 2] - Vy[:, 0]], axis=1).reshape(n_, 2, 2)
            grad = np.linalg.solve(A_, np.stack([zv[:, 1] - zv[:, 0], zv[:, 2] - zv[:, 0]], axis=1)[:, :, None])[:, :, 0]
            nrm, el = np.asarray(domain.normals).reshape(n_, 3, 2), np.asarray(domain.edgelengths).reshape(n_, 3)
            wgt = el * np.maximum(-(nrm * grad[:, None, :]).sum(axis=2), 0.0)
            tt = (np.arange(8) + 0.5) / 8
            ze = np.zeros((n_, 3))
            for i in range(3):                                # edge i lies opposite vertex i
                ax_, ay_, bx_, by_ = Vx[:, (i + 1) % 3], Vy[:, (i + 1) % 3], Vx[:, (i + 2) % 3], Vy[:, (i + 2) % 3]
                ex_ = ax_[:, None] + tt * (bx_ - ax_)[:, None]
                ey_ = ay_[:, None] + tt * (by_ - ay_)[:, None]
                ze[:, i] = look(ex_ + 0.05 * (cx - ex_), ey_ + 0.05 * (cy - ey_)).mean(axis=1)
            ws = wgt.sum(axis=1)
            eout = np.where(ws > 0.0, (wgt * ze).sum(axis=1) / np.where(ws > 0.0, ws, 1.0), lowz)
            exitz = np.where(np.isfinite(lowz), lowz + args.fall_exit * (eout - lowz), lowz)
        np.minimum.at(hmin, own[ok], (zr - zab)[ok])
        wide = hmin <= args.fall_floor
        fall = np.where(ok & wide[np.maximum(own, 0)], zab - exitz[np.maximum(own, 0)], fall)     # with --fall-exit: negative below the exit level (beds raised to it)
        if args.fall_exit <= 0.0:
            fall = np.maximum(fall, 0.0)
    nodes, tris, n = domain.nodes, domain.triangles, len(domain)
    m, over = args.samples, 64
    u, v = halton(m * over, 2), halton(m * over, 3)
    flip = u + v > 1.0
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    A, B, C = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    x = A[:, None, 0] + u * (B - A)[:, None, 0] + v * (C - A)[:, None, 0]
    y = A[:, None, 1] + u * (B - A)[:, None, 1] + v * (C - A)[:, None, 1]
    z = bed(x, y)
    d = fall[np.clip((y / pix).astype(int), 0, len(ys) - 1), np.clip((x / pix).astype(int), 0, len(xs) - 1)]
    group = lambda a: np.sort(a, axis=1).reshape(n, m, over).mean(axis=2)
    if manning is None:
        manning = lambda x, y: args.manning + 0.0 * np.asarray(x, float)
    nn_ = manning(x, y)
    def group_n(zkey):
        """1/n averaged in the same groups as the sorted bed (as ditch_plane.cell_samples)"""
        o_ = np.argsort(zkey, axis=1)
        return 1.0 / (1.0 / np.take_along_axis(nn_, o_, 1)).reshape(n, m, over).mean(axis=2)
    nsub = group_n(z - d)
    tab0 = SubgridTables(group(z - d), domain.areas, nsub)
    ez0, _ = edge_subface_beds(domain, tab0, args.edge_nsub, bed, ds=0.1, manning=manning)
    lip = ez0.reshape(n, -1).min(axis=1)
    zlow = np.where(d > 0, np.maximum(z - d, np.minimum(lip[:, None], z)), z - d)
    levelled = args.fall_floor is not None and args.fall_exit > 0.0
    if levelled:
        # the lip clamp is for the stream's own fall; a cell levelled to its outflow edges keeps its level floor
        zlow = np.where(wide[:, None], z - d, zlow)
    def point_fall(px, py, cells):
        """The fall taken out of the bed at points in the given cells (the reading adds it back to the level)."""
        zp = bed(px, py)
        dp = fall[np.clip((py / pix).astype(int), 0, len(ys) - 1), np.clip((px / pix).astype(int), 0, len(xs) - 1)]
        if levelled:
            return np.where(wide[cells], dp, zp - np.where(dp > 0, np.maximum(zp - dp, np.minimum(lip[cells], zp)), zp - dp))
        return zp - np.where(dp > 0, np.maximum(zp - dp, np.minimum(lip[cells], zp)), zp - dp)
    point_fall.wide, point_fall.zraw, point_fall.zlow, point_fall.over = wide, z, zlow, over
    point_fall.exitz, point_fall.lowz = exitz, lowz
    return group(zlow), group_n(zlow), (z - zlow).max(axis=1), point_fall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solver", choices=["std", "sub", "subfall", "planar", "mixed"])
    ap.add_argument("mesh")
    ap.add_argument("--row", type=float, default=10.0)
    ap.add_argument("--dx", type=float, default=None)
    ap.add_argument("--fine-area", type=float, default=0.5)
    ap.add_argument("--outer-area", type=float, default=4.0)
    ap.add_argument("--floor", type=float, default=4.0)
    ap.add_argument("--fine-half", type=float, default=12.0, help="mesh fine: the fine cells reach this far each side of the thalweg, m")
    ap.add_argument("--inflow-wide", action="store_true", help="coarse meshes: the inflow enters the cells across the whole floor's width (default: the cells on the thalweg), as the fine mesh")
    ap.add_argument("--fall-floor", type=float, default=None, help="subfall (experiment, 2026-12-09): every cell whose lowest ground is within this height (m) of the stream beside it "
                    "takes the stream's fall abeam (default: only what drains into the stream inside the cell)")
    ap.add_argument("--side", type=float, default=0.2)
    ap.add_argument("--profile", choices=["trap", "compound"], default="trap", help="trap: the level floor between side slopes (the default); compound (2026-12-15, Towradgi Branch 5): "
                    "a channel --floor wide, --chan-depth deep with banks --bank-w wide, Manning --n-chan; then a floodplain --fp-width wide rising at --fp-slope, Manning --n-fp; then the valley side at --side")
    ap.add_argument("--chan-depth", type=float, default=0.4)
    ap.add_argument("--dam", type=float, default=0.0, help="an embankment this high across the valley at y 50-60 m (2026-12-15): a pool held by its crest")
    ap.add_argument("--bank-w", type=float, default=1.0)
    ap.add_argument("--fp-width", type=float, default=35.0)
    ap.add_argument("--fp-slope", type=float, default=0.04)
    ap.add_argument("--n-chan", type=float, default=0.03)
    ap.add_argument("--n-fp", type=float, default=0.15)
    ap.add_argument("--s0", type=float, default=0.02)
    ap.add_argument("--manning", type=float, default=0.04)
    ap.add_argument("--xc", type=float, default=60.0, help="x of the thalweg")
    ap.add_argument("--q", type=float, nargs="+", default=[1.0, 3.0, 6.0], help="inflow at the top, m3/s, one value a step")
    ap.add_argument("--rain", type=float, nargs="+", default=[0.0], help="rain on the whole valley, mm/h, one value a step")
    ap.add_argument("--hold", type=float, default=1200.0, help="length of a step, s")
    ap.add_argument("--yieldstep", type=float, default=10.0)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--edge-nsub", type=int, default=16)
    ap.add_argument("--fall-pix", type=float, default=0.5)
    ap.add_argument("--fall-area", type=float, default=0.5, help="subfall: a stream drains at least this, ha")
    ap.add_argument("--fall-route-v", action=argparse.BooleanOptionalAction, default=True, help="subfall: route the stream on the bed with a slight V across the floor (--no-fall-route-v: the runs before 2026-12-09 10:30, where the floor's middle kept its fall)")
    ap.add_argument("--fall-pool", action="store_true", help="subfall (experiment, 2026-12-09, off): the fall fades out where the water stands in a pool (pool_fall.py; legacy mode)")
    ap.add_argument("--fp-ramp", type=float, nargs=2, default=[0.1, 0.5])
    ap.add_argument("--fp-relax", type=float, default=30.0)
    ap.add_argument("--fall-exit", type=float, default=0.0,
                    help="with --fall-floor (experiment, 2026-12-09): 1 puts each fall cell's exit level at its outflow edges (their mean abeam stream level) and "
                         "levels the cell's beds to it; 0 (default) the lowest abeam level in the cell; between: that share of the way")
    ap.add_argument("--tailwater", type=float, default=-2.0, help="stage held at the foot (default -2: a free fall); 3: a pool reaching 150 m up the valley")
    ap.add_argument("--still", type=float, default=None, help="a lake at rest: the foot closed and a still pool at this level at the start (use with --q 0)")
    ap.add_argument("--design-depth", type=float, default=0.3, help="mixed: the design depth h_d of the switch rule (mixed_rule.py), m")
    ap.add_argument("--mix-fall", type=float, default=0.5, help="mixed: a cell is standard when the fall of its plane across it is at least this x h_d ...")
    ap.add_argument("--mix-rough", type=float, default=0.1, help="mixed: ... and its ground leaves that plane by no more than this x h_d")
    ap.add_argument("--plane", choices=["fit", "stream", "valley"], default="fit", help="planar: every cell planar on the plane fitted to its bed (fit), or (experiment, 2026-12-09) only the cells that hold the stream, on a plane along the thalweg at the stream's slope, the rest one level a cell (stream)")
    ap.add_argument("--ditch-slope", type=int, default=0)
    ap.add_argument("--var-tilt", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--order", type=int, default=2, choices=[1, 2], help="std: 1 for first order (betas zero)")
    ap.add_argument("--p1", action="store_true", help="sub, subfall: the production operator's experimental sloping level at the edges (enable_p1_level; legacy mode)")
    ap.add_argument("--stream-frame", action="store_true", help="subfall (experiment, 2026-12-09, off): stream-frame cells (stream_frame.py; legacy mode)")
    ap.add_argument("--frame-weight", action="store_true", help="--stream-frame with --fall-pool (experiment, 2026-12-09): add the weight of the wedge (edge_frame.py)")
    ap.add_argument("--sf-ramp", type=float, nargs=2, default=[0.1, 0.5], help="--stream-frame: alpha 0 below the first value of r, 1 from the second")
    ap.add_argument("--sf-alpha", type=float, default=None, help="--stream-frame: alpha fixed at this in every wet stream cell (a check)")
    ap.add_argument("--sf-relax", type=float, default=0.0, help="--stream-frame: time (s) over which alpha moves")
    ap.add_argument("--mode", default=None)
    ap.add_argument("--state", action="store_true", help="save the state and the edge tables at the end of every step (state_<step>.npz; the slot fluxes in legacy mode only)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", type=Path, default=HERE / "results_steep")
    ap.add_argument("--mesh-only", action="store_true")
    args = ap.parse_args()

    import anuga
    floor, side, s0, xc = args.floor, args.side, args.s0, args.xc

    cross, nfun = profile_functions(args)

    def bed(x, y):
        y = np.asarray(y, float)
        z = s0 * y + cross(np.asarray(x, float))
        if args.dam > 0.0:                                               # 2026-12-15: an embankment across the valley, crest at y = DAM_Y, 10 m wide at its foot
            z = z + args.dam * np.maximum(0.0, 1.0 - np.abs(y - 55.0) / 5.0)
        return z

    def manning(x, y):
        return nfun(np.asarray(x, float)) + 0.0 * np.asarray(y, float)
    ndepth = lambda q: normal_depth_profile(q, cross, nfun, s0) if args.profile == "compound" else normal_depth(q, floor, side, s0, args.manning)

    nstep = max(len(args.q), len(args.rain))
    qs = list(args.q) + [args.q[-1]] * (nstep - len(args.q))
    rains = list(args.rain) + [args.rain[-1]] * (nstep - len(args.rain))
    q_in, rain = steps_fn(qs, args.hold), steps_fn([r / 3.6e6 for r in rains], args.hold)
    name = args.name or f"{args.solver}_{args.mesh}" + (f"{args.row:g}" if args.mesh != "fine" else "")
    outdir = args.out / name
    outdir.mkdir(parents=True, exist_ok=True)

    domain = build_mesh(args)
    rep = mesh_report(domain, args, bed, outdir / "mesh.png")
    if args.mesh_only:
        return 0
    assert rep["under_20"] == 0, "sliver cells: look at the mesh first"
    domain.set_name(name)
    domain.set_store(False)
    domain.set_flow_algorithm("DE0")
    mode = args.mode or ("legacy" if args.solver in ("planar", "mixed") or args.p1 or args.stream_frame or args.fall_pool else "unified")
    domain.set_compute_mode(mode)
    domain.set_low_froude(1)
    domain.set_tangential_upwind(True)
    n, area, cen, nodes, tris = len(domain), domain.areas, domain.centroid_coordinates, domain.nodes, domain.triangles
    assert abs(domain.geo_reference.get_xllcorner()) + abs(domain.geo_reference.get_yllcorner()) == 0.0
    x, y = cen.T
    Qn = domain.quantities
    from matplotlib.tri import Triangulation
    finder = Triangulation(nodes[:, 0], nodes[:, 1], tris).get_trifinder()

    # --- inflow and rain: before the subgrid operator, which runs last ---------------------------------------------
    ty = np.arange(LY - TOP + 0.25, LY, 0.5)
    if args.mesh == "fine":
        top = np.flatnonzero((np.abs(x - xc) < 0.5 * floor) & (y > LY - TOP))
    else:
        tx = (xc + np.arange(-0.5 * floor + 0.25, 0.5 * floor, 0.5)) if args.inflow_wide else np.array([xc + 1.0e-3])
        top = np.unique(np.asarray(finder(np.repeat(tx, len(ty)), np.tile(ty, len(tx)))))
        top = top[top >= 0]
    atop = float(area[top].sum())
    anuga.Rate_operator(domain, rate=lambda t: q_in(t) / atop, indices=top)
    if any(rains):
        anuga.Rate_operator(domain, rate=rain)

    sub, vt, tables, mix, plane = args.solver != "std", False, None, None, np.zeros((n, 2))
    point_fall, frame, pool = None, None, None
    info = {}
    if not sub:
        if args.order == 1:
            domain.set_betas(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        domain.set_quantity("elevation", bed(x, y), location="centroids")
        domain.set_quantity("friction", manning(x, y), location="centroids")
        domain.set_quantity("stage", Qn["elevation"].centroid_values.copy() if args.still is None else np.maximum(Qn["elevation"].centroid_values, args.still), location="centroids")
    else:
        from ditch_plane import cell_samples
        from subgrid_tables import SubgridTables, Subgrid_storage_operator, edge_subface_beds
        domain.set_betas(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        domain.set_quantity("friction", args.manning, location="centroids")
        t0 = time.time()
        if args.solver == "planar":
            import os
            import mixed_cells
            from valley_mixed import identity_tensor
            mixed_cells.TILT_OVER = int(os.environ.get("TILT_OVER", "0"))   # 2026-12-15: storage samples a cell = samples x this (0: x 64)
            info.update(tilt_over=mixed_cells.TILT_OVER)
            mixed_cells.DITCH_SLOPE = args.ditch_slope
            vt = bool(args.var_tilt)
            pl = np.ones(n, bool)
            if args.plane == "fit":
                plane_c, plane = mixed_cells.fit_planes(nodes, tris, bed)
                zsub, nsub = mixed_cells.planar_samples(nodes, tris, bed, manning, args.samples, plane)
            elif args.plane == "valley":
                # 2026-12-15: every cell planar on a plane that falls down the valley only (the stream's own slope and direction;
                # on a DEM: those of the nearest stream), through the cell's fitted ground at its centroid. Its surface then lies
                # level across the valley, as the water's does, where the fitted plane tilts it up the floodplain and the sides.
                plane_c, _ = mixed_cells.fit_planes(nodes, tris, bed)
                plane = np.tile([0.0, s0], (n, 1))
                zsub, nsub = mixed_cells.planar_samples(nodes, tris, bed, manning, args.samples, plane)
            else:
                # the stream cells: those the stream fall finds (stream_fall.py). Their plane runs along the thalweg at
                # the stream's slope, through the floor under the centroid. Here the direction and the slope are the
                # valley's own; on a DEM they would come from the stream's pixels in the cell.
                _, _, cut, _ = fall_samples(domain, bed, args, finder, manning)
                pl = cut > 0.01
                plane_c, plane = np.where(pl, s0 * y, 0.0), np.where(pl[:, None], [0.0, s0], 0.0)
                zsub, nsub = cell_samples(nodes, tris, bed, manning, args.samples)
                zp, npl = mixed_cells.planar_samples(nodes, tris, bed, manning, args.samples, plane)
                zsub[pl], nsub[pl] = zp[pl], npl[pl]
                info.update(stream_cells=int(pl.sum()))
                print(f"==> plane along the stream: {int(pl.sum())} stream cells planar, {int((~pl).sum())} cells with one level", flush=True)
            tables = SubgridTables(zsub, area, nsub)
            ez, ein, ew = mixed_cells.edge_rows_breaks(domain, tables, bed, manning, args.edge_nsub, clamp=~pl)
            tables.tlev, tables.tR = identity_tensor(tables)
            if vt:
                tables = mixed_cells.tilt_tables(tables, nodes, tris, bed, manning, plane, args.samples, planar=pl)
                tables.alpha[:] = 0.0
            sp = np.hypot(*plane.T)
            info.update(plane_slope_pct=[float(v) for v in np.percentile(sp, [5, 50, 95])])
        else:
            if args.solver in ("subfall", "mixed"):
                zsub, nsub, cut, point_fall = fall_samples(domain, bed, args, finder, manning)
                info.update(fall_floor_cells=int(point_fall.wide.sum()))
                info.update(fall_cells=int((cut > 0.01).sum()), fall_max=float(cut.max()), fall_median=float(np.median(cut[cut > 0.01])) if (cut > 0.01).any() else 0.0)
                print(f"==> stream fall: taken out of {info['fall_cells']} cells, median {info['fall_median']:.3f} m, largest {info['fall_max']:.3f} m", flush=True)
            else:
                zsub, nsub = cell_samples(nodes, tris, bed, manning, args.samples)
            standard = np.zeros(n, bool)
            if args.solver == "mixed":
                # 2026-12-09: standard cells where the ground is a plane and steep for the cell (mixed_rule.py); the stream fall on the stream cells that stay subgrid
                import mixed_cells
                import mixed_rule
                standard, gF, gR, plane_c, plane = mixed_rule.switch(nodes, tris, bed, args.design_depth, args.mix_fall, args.mix_rough)
                zsub = np.where(standard[:, None], plane_c[:, None], zsub)
                info.update(standard_cells=int(standard.sum()), standard_share=float(standard.mean()), fall_cells_subgrid=int(((cut > 0.01) & ~standard).sum()))
                print(f"==> mixed: {int(standard.sum())} of {n} cells standard ({standard.mean():.2f}); design depth {args.design_depth:g} m, fall group >= {args.mix_fall:g}, "
                      f"plane group <= {args.mix_rough:g}; stream-fall cells left subgrid {info['fall_cells_subgrid']}", flush=True)
            tables = SubgridTables(zsub, area, nsub)
            if args.solver == "mixed":
                ez, ein = mixed_cells.edge_rows(domain, tables, bed, manning, args.edge_nsub, standard, clamp=np.ones(n, bool))
            else:
                ez, ein = edge_subface_beds(domain, tables, args.edge_nsub, bed, ds=0.1, manning=manning)
        op = Subgrid_storage_operator(domain, tables, cap_min_fraction=0.0, cfl=0.5, conveyance_friction=True, edge_z=ez,
                                      cap_exponent=0.0, drain_limiter=True, edge_invn=ein, tensor=False, tensor_form="flow")
        op.set_initial_level(tables.zmin if args.still is None else np.maximum(tables.zmin, args.still))
        if args.fall_pool:
            assert args.solver == "subfall" and mode == "legacy" and not args.p1
            from pool_fall import Pool_fall
            pool = Pool_fall(domain, op, tables, point_fall.zraw, point_fall.zlow, args.samples, point_fall.over, ramp=tuple(args.fp_ramp), relax=args.fp_relax)
            if args.still is not None:
                pool.initialise(np.full(n, args.still))
                op.set_initial_level(np.maximum(tables.zmin, args.still))
        eframe = None
        if args.stream_frame and args.fall_pool:
            # 2026-12-09: with the pool rule, the edge levels take the fall averaged along each edge and the pool rule's alpha (edge_frame.py)
            from edge_frame import Edge_frame
            eframe = Edge_frame(domain, point_fall, pool, weight=args.frame_weight, inset=args.fall_pix)
        elif args.stream_frame:
            assert args.solver == "subfall" and mode == "legacy" and not args.p1
            from stream_frame import Stream_frame
            frame = Stream_frame(domain, op, point_fall, bed, ramp=tuple(args.sf_ramp), fixed_alpha=args.sf_alpha, relax=args.sf_relax, inset=args.fall_pix)
        if args.p1:
            assert args.solver in ("sub", "subfall")
            op.enable_p1_level(beta=1.0, min_sub=0.02)
        if args.solver == "mixed":
            assert not (args.fall_pool or args.stream_frame or args.p1)
            mix = mixed_cells.Mixed_cells(domain, op, standard, plane, beta=1.0)
        if args.solver == "planar":
            mix = mixed_cells.Mixed_cells(domain, op, np.zeros(n, bool), plane, planar=pl, plane_c=plane_c, split=None,
                                          tensor_full=True, widths=ew, friction_form="paths", vtilt=vt)
        info.update(table_s=time.time() - t0)
    outlet = anuga.Transmissive_n_momentum_zero_t_momentum_set_stage_boundary(domain, lambda t: args.tailwater)
    domain.set_boundary({"wall": anuga.Reflective_boundary(domain), "outlet": outlet if args.still is None else anuga.Reflective_boundary(domain)})

    w, z, xm, ym = (Qn[k].centroid_values for k in ("stage", "elevation", "xmomentum", "ymomentum"))
    py = np.arange(0.5, LY, 1.0)                                         # thalweg points, 1 m apart
    pc = np.asarray(finder(np.full(len(py), xc + 1.0e-3), py))
    assert (pc >= 0).all()
    pxy = np.column_stack([np.full(len(py), xc + 1.0e-3), py])
    pbed = bed(pxy[:, 0], pxy[:, 1])

    pfall = point_fall(pxy[:, 0], pxy[:, 1], pc) if point_fall is not None else np.zeros(len(py))

    def edge_weights(p, c):
        """weights of a cell's three edge-midpoint values for the value of its linear surface at p: 1 - 2 x (barycentric coordinate of the opposite vertex)"""
        V = nodes[tris[c]]
        T = np.stack([V[:, 0] - V[:, 2], V[:, 1] - V[:, 2]], axis=2)
        l01 = np.linalg.solve(T, (p - V[:, 2])[:, :, None])[:, :, 0]
        return 1.0 - 2.0 * np.column_stack([l01, 1.0 - l01.sum(axis=1)])
    pbw = edge_weights(pxy, pc) if args.solver == "mixed" else None

    def level_points():
        """The water level at the thalweg points: the cell's level (with the cell's tilt, for the planar cells)."""
        if args.solver == "planar":
            a = tables.alpha if vt else np.ones(n)
            return w[pc] + a[pc] * np.einsum("kj,kj->k", plane[pc], pxy - cen[pc])
        if args.solver == "mixed":                                       # a standard cell: its own sloping surface (from its edge levels); a subgrid cell: its level and the stream's fall
            return np.where(standard[pc], (Qn["stage"].edge_values[pc] * pbw).sum(axis=1), w[pc] + pfall)
        if frame is not None:
            return w[pc] + frame.alpha[pc] * pfall                           # the stream-frame surface
        if pool is not None:
            return w[pc] + pool.applied[pc] * pfall                          # the pool rule: the fall put back where the cell is a stream
        return w[pc] + pfall                                             # subfall: the stream's fall inside the cell put back (as the Towradgi readings)

    # the level across the valley: points 1 m apart across, every 2 m along the reach
    gx, gy = np.meshgrid(xc + np.arange(-45.0, 45.01, 1.0) + 1.0e-3, np.arange(REACH[0] + 1.0, REACH[1], 2.0))
    gc = np.asarray(finder(gx.ravel(), gy.ravel()))
    gbed = bed(gx.ravel(), gy.ravel())
    gfall = point_fall(gx.ravel(), gy.ravel(), gc) if point_fall is not None else np.zeros(gx.size)
    gbw = edge_weights(np.column_stack([gx.ravel(), gy.ravel()]), np.maximum(gc, 0)) if args.solver == "mixed" else None
    xsec = []

    def cross_levels():
        """mean over the reach, at each offset across: level less the floor's level there where the point is wet, and the wet share"""
        lev = w[gc] + gfall * (pool.applied[gc] if pool is not None else 1.0)
        if args.solver == "planar":                                      # 2026-12-15: the planar cell's own tilted surface, as level_points (was its centroid level)
            ac = tables.alpha if vt else np.ones(n)
            gp = np.column_stack([gx.ravel(), gy.ravel()])
            lev = w[gc] + ac[gc] * np.einsum("kj,kj->k", plane[gc], gp - cen[gc])
        if args.solver == "mixed":
            lev = np.where(standard[gc], (Qn["stage"].edge_values[gc] * gbw).sum(axis=1), lev)
        wet = ((w - z)[gc] > 1.0e-3) & (lev > gbed + 1.0e-3)
        rel = np.where(wet, lev - s0 * gy.ravel(), np.nan).reshape(gx.shape)
        with np.errstate(all="ignore"):
            return np.nanmean(rel, axis=0), wet.reshape(gx.shape).mean(axis=0), np.nanmean(np.where(wet, w[gc] - s0 * gy.ravel(), np.nan).reshape(gx.shape), axis=0)

    up = [y > s for s in SECTIONS]
    aup = np.array([area[m].sum() for m in up])
    tup = np.array([1.0 if (y[top] > s).all() else float(area[top][y[top] > s].sum() / atop) for s in SECTIONS])
    print(f"==> {name}: {n:,} cells, mode {mode}; inflow into {len(top)} cells ({atop:.0f} m2); steps of {args.hold:g} s: Q {qs} m3/s, rain {rains} mm/h; "
          f"normal depth on the floor {[round(ndepth(q), 3) for q in qs]} m", flush=True)

    times, vols, vtot, dts, profiles, steady, dtw = [], [], [], [], [], [], []
    rad = np.asarray(domain.radii)
    wall0, nsteps = time.time(), 0
    for t in domain.evolve(yieldstep=args.yieldstep, finaltime=nstep * args.hold):
        nsteps += domain.number_of_steps
        if mode == "unified" and args.solver == "planar" and vt:
            mix.gpu_sync()                                   # 2026-12-15: alpha from the device (core_planar.c)
        if not (np.isfinite(w).all() and np.isfinite(xm).all()):
            print(f"==> STOPPED: not finite at t = {t:g} s", flush=True)
            break
        vc = area * (w - z)
        hh_ = np.maximum(w - z, 0.0)
        with np.errstate(all="ignore"):
            dtc = np.where(hh_ > 1.0e-3, rad / (np.hypot(xm, ym) / np.maximum(hh_, 1.0e-3) + np.sqrt(9.8 * hh_)), np.inf)
        kc = int(np.argmin(dtc))                              # the cell that would set the time step from its centroid values
        dtw.append([t, float(domain.timestep), kc, x[kc], y[kc], hh_[kc], float(np.hypot(xm[kc], ym[kc]) / max(hh_[kc], 1.0e-3)), float(dtc[kc])])
        times.append(t); vols.append([float(vc[m].sum()) for m in up]); vtot.append(float(vc.sum())); dts.append(float(domain.timestep))
        k = int(round(t / args.hold))
        if t > 0 and abs(t - k * args.hold) < 1.0e-6:
            lev = level_points()
            xsec.append(cross_levels())
            reach = (y > REACH[0]) & (y < REACH[1])
            profiles.append(dict(step=k - 1, q=qs[k - 1], rain=rains[k - 1], level=lev, volume_reach=float(vc[reach].sum()),
                                 mom_reach=float((-ym * area)[reach].sum())))
            dv = (vols[-1][-1] - vols[-7][-1]) / (times[-1] - times[-7]) if len(times) > 7 else np.nan
            qtot = qs[k - 1] + rains[k - 1] / 3.6e6 * W * LY
            steady.append(float(1.0 - dv / qtot) if qtot > 0.0 else float("nan"))
            if args.state:
                extra = {}
                if sub:
                    extra.update(edge_z=domain.subgrid_edge_z, edge_invn=domain.subgrid_edge_invn, neff=domain.subgrid_cell_neff, table_z=np.asarray(getattr(tables, "z", np.zeros(0))),
                                 table_invn=np.asarray(getattr(tables, "inv_n", np.zeros(0))))
                    if getattr(domain, "_subgrid_slot_flux", None) is not None:
                        extra.update(slot_flux=domain._subgrid_slot_flux, phi=domain._subgrid_phi, cell_pres=domain._subgrid_cell_pres)
                    if sub and eframe is not None:
                        extra.update(wedge=eframe.wedge.copy(), edge_offset=eframe.F)
                    if vt:   # 2026-12-16, downscale.py: the planar surface is tilt_w + tilt_alpha * plane . (x - cen)
                        extra.update(tilt_w=tables.w.copy(), tilt_alpha=tables.alpha.copy(), tilt_planar=tables.planar.copy(), plane=plane.copy())
                np.savez(outdir / f"state_{k}.npz", nodes=nodes, tris=tris, neighbours=domain.neighbours, neighbour_edges=domain.neighbour_edges, normals=domain.normals,
                         edgelengths=domain.edgelengths, area=area, cen=cen, level=w, bed=z, xmom=xm, ymom=ym, height_edge=Qn["height"].edge_values,
                         stage_edge=Qn["stage"].edge_values, xmom_edge=Qn["xmomentum"].edge_values, ymom_edge=Qn["ymomentum"].edge_values,
                         friction=Qn["friction"].centroid_values, pfall=pfall, sf_alpha=(frame.alpha if frame is not None else np.zeros(0)), **extra)
            print(f"   {t:7.0f} s  step {k}: outflow/inflow {steady[-1]:.4f}; thalweg depth in the reach, mean {np.maximum(lev - pbed, 0.0)[(py > REACH[0]) & (py < REACH[1])].mean():.3f} m; "
                  f"volume in the reach {profiles[-1]['volume_reach']:.1f} m3; time step {domain.timestep:.4f} s; wall {time.time() - wall0:.0f} s", flush=True)
    wall = time.time() - wall0
    if args.still is not None:
        hh = w - z
        wetc = hh > 1.0e-3
        sp = np.hypot(xm, ym)[wetc] / hh[wetc]
        info.update(still_max_speed=float(sp.max()), still_level_range=float(w[wetc].max() - w[wetc].min()), still_level_mean_error=float(np.average(w[wetc], weights=area[wetc]) - args.still))
        print(f"==> still pool at {args.still:g} m after {times[-1]:g} s: largest speed {sp.max():.2e} m/s, levels of the wet cells within {info['still_level_range']:.2e} m, "
              f"mean level less the start {info['still_level_mean_error']:+.2e} m ({int(wetc.sum())} wet cells)", flush=True)
    times, vols = np.array(times), np.array(vols)
    # discharge through each section: what enters upstream of it less the rate of change of the volume there
    tm = 0.5 * (times[1:] + times[:-1])
    inflow = np.array([[q_in(u) * tup[j] + rain(u) * aup[j] for j in range(len(SECTIONS))] for u in tm])
    qsec = inflow - np.diff(vols, axis=0) / np.diff(times)[:, None]
    np.savez(outdir / "series.npz", times=times, tm=tm, vols=vols, vtot=np.array(vtot), qsec=qsec, dts=np.array(dts), sections=np.array(SECTIONS),
             xsec_x=gx[0] - xc, xsec_level=np.array([v[0] for v in xsec]), xsec_wet=np.array([v[1] for v in xsec]), xsec_cell_level=np.array([v[2] for v in xsec]),
             pool_alpha=(pool.applied.copy() if pool is not None else np.zeros(0)), pool_alpha_mean=(pool.alpha_sum / max(pool.calls, 1) if pool is not None else np.zeros(0)),
             pool_changes=(pool.changes if pool is not None else 0), fall_cell=(pool.fallc if pool is not None else np.zeros(0, bool)), dt_watch=np.array(dtw), exit_level=(point_fall.exitz if point_fall is not None else np.zeros(0)), exit_low=(point_fall.lowz if point_fall is not None else np.zeros(0)), py=py, pbed=pbed, levels=np.array([p["level"] for p in profiles]), cell_of_point=pc, cell_area=area[pc],
             level_cells=w.copy(), bed_cells=z.copy(), cen=cen, alpha=(tables.alpha.copy() if vt else np.zeros(0)), sf_alpha=(frame.alpha.copy() if frame is not None else np.zeros(0)),
             sf_alpha_mean=(frame.alpha_sum / max(frame.calls, 1) if frame is not None else np.zeros(0)), sf_stream=(frame.stream if frame is not None else np.zeros(0, bool)))
    summary = dict(name=name, args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, mesh=rep, mode=mode, q=qs, rain=rains,
                   normal_depth=[ndepth(q) for q in qs], steady=steady,
                   volume_reach=[p["volume_reach"] for p in profiles], mom_reach=[p["mom_reach"] for p in profiles],
                   steps=int(nsteps), wall_s=wall, dt_min=float(np.min(dts[1:])) if len(dts) > 1 else None, **info)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"==> {name}: done, {nsteps:,} steps, {wall:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
