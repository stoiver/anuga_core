"""The synthetic valley of run_phase0.py through the prototype kernel mixed_cells.Mixed_cells (#508, experiment).

Three kinds of cell, like for like in one code, to set against the fine standard reference (results/fine.npz):

    python valley_mixed.py --kind level                    one level a cell (first-order subgrid cells)
    python valley_mixed.py --kind planar --no-var-tilt     plain planar cells, every cell planar
    python valley_mixed.py --kind planar                   planar cells with variable tilt (mixed_cells.Tilt_tables)

Mesh, hydrograph, friction, inlet, outlet and the conservative discharge are run_phase0's (imported). The tables
are built from the analytic bed terrain.bed and run_phase0.friction, not from the DTM raster. The valley has no
direction of ditches, so the planar cells take the identity conveyance tensor (the cell's own conveyance in every
direction, as the one-level valley variant coarse500_sub8EKLC) and share their discharge among the subfaces of an
edge by conveyance.

    python valley_mixed.py --mesh-only [--area 2000]       mesh statistics and results_valley/mesh_area<AREA>.png
    python valley_mixed.py --kind planar --smoke 20        20 minutes of model time, a line every yieldstep

Writes <out>/<name>/summary.json and series.npz (see main).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FP_OFFSETS = (60.0, 120.0)             # flood plain gauges: this far in y either side of the centreline ...
FP_X = (500.0, 1000.0, 1500.0)         # ... at these x
H_WET = 1.0e-5                         # a wet cell (mean depth), as Mixed_cells.h_dry


def identity_tensor(tables, nlev=4, top=0.5):
    """The conveyance tensor of a cell with no special direction, in the form of ditch_plane.strip_tensor:
    levels (n, nlev) from the lowest bed of the table to `top` above its highest, and the ratio to the cell's own
    conveyance (n, nlev, 3) = (xx, xy, yy) = (1, 0, 1) at every level."""
    zmax = tables.z[:, -1]
    lev = tables.zmin[:, None] + (zmax - tables.zmin + top)[:, None] * np.linspace(0.0, 1.0, nlev)[None, :]
    R = np.zeros((len(zmax), nlev, 3))
    R[:, :, 0] = 1.0
    R[:, :, 2] = 1.0
    return np.ascontiguousarray(lev), np.ascontiguousarray(R)


def build_domain(area):
    """run_phase0's coarse mesh (no interior regions) for 500 and 2000 m2; the same call for any other area."""
    import anuga
    import run_phase0 as P
    import terrain as T
    variant = {500.0: "coarse500_centroid", 2000.0: "coarse2000_centroid"}.get(float(area))
    if variant is not None:
        return P.make_domain(variant)[0]
    domain = anuga.create_domain_from_regions(T.BOUNDING_POLYGON, T.BOUNDARY_TAGS, maximum_triangle_area=area)
    domain.set_store(False)
    x, y = domain.centroid_coordinates.T
    domain.set_quantity("elevation", T.bed(x, y), location="centroids")
    domain.set_quantity("friction", P.friction(x, y), location="centroids")
    return domain


def channel_cells(domain):
    """Bool per cell: the centreline crosses it (as the trench cells of run_phase0.make_domain)."""
    from matplotlib.tri import Triangulation
    import terrain as T
    finder = Triangulation(domain.nodes[:, 0], domain.nodes[:, 1], domain.triangles).get_trifinder()
    xs = np.clip(np.linspace(0, T.LENGTH, 200001), 1e-6, T.LENGTH - 1e-6)
    crossed = np.unique(finder(xs, T.centreline(xs)))
    out = np.zeros(len(domain.triangles), bool)
    out[crossed[crossed >= 0]] = True
    return out, finder


def mesh_report(domain, area, out):
    """Cell count, smallest angles, area ratio; a figure of the mesh over the bed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import terrain as T
    nodes, tris = domain.nodes, domain.triangles
    p = nodes[tris]                                                       # (n, 3, 2)
    e = np.stack([np.hypot(*(p[:, (i + 1) % 3] - p[:, (i + 2) % 3]).T) for i in range(3)], axis=1)   # side opposite vertex i
    a, b, c = e[:, 0], e[:, 1], e[:, 2]
    ang = np.degrees(np.arccos(np.clip(np.stack([(b * b + c * c - a * a) / (2 * b * c), (a * a + c * c - b * b) / (2 * a * c),
                                                 (a * a + b * b - c * c) / (2 * a * b)], axis=1), -1.0, 1.0)))
    amin = ang.min(axis=1)
    ar = domain.areas
    chan, _ = channel_cells(domain)
    stats = dict(area=float(area), ncell=int(len(tris)), smallest_angle_deg=float(amin.min()), under_20_deg=int((amin < 20.0).sum()),
                 under_10_deg=int((amin < 10.0).sum()), area_max=float(ar.max()), area_min=float(ar.min()), area_mean=float(ar.mean()),
                 area_ratio=float(ar.max() / ar.min()), channel_cells=int(chan.sum()), edge_median_m=float(np.median(domain.edgelengths)))
    print(f"==> Mesh, maximum triangle area {area:g} m2: {stats['ncell']:,} cells ({stats['channel_cells']} crossed by the centreline); "
          f"smallest angle {stats['smallest_angle_deg']:.1f} deg; {stats['under_20_deg']} triangles under 20 deg, {stats['under_10_deg']} under 10 deg; "
          f"areas {stats['area_min']:.0f} to {stats['area_max']:.0f} m2 (mean {stats['area_mean']:.0f}), largest / smallest {stats['area_ratio']:.1f}; "
          f"median edge {stats['edge_median_m']:.1f} m", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    gx, gy = np.meshgrid(np.arange(1.0, T.LENGTH, 2.0), np.arange(1.0, T.WIDTH, 2.0))
    # the bed less the valley's fall, so that the channel, the flood plain's rise and the hollows show (one hue, light is high)
    rel = T.bed(gx, gy) - T.valley(gx)
    fig, ax = plt.subplots(figsize=(18, 5.6))
    im = ax.imshow(rel, extent=(0, T.LENGTH, 0, T.WIDTH), origin="lower", cmap="Blues_r", vmin=-2.0, vmax=1.0, interpolation="nearest")
    ax.triplot(nodes[:, 0], nodes[:, 1], tris, color="0.15", lw=0.35)
    xs = np.linspace(0, T.LENGTH, 2001)
    ax.plot(xs, T.centreline(xs), color="#d95f02", lw=1.2, label="channel centreline")
    bad = np.flatnonzero(amin < 20.0)
    if len(bad):
        ax.plot(*domain.centroid_coordinates[bad].T, "o", ms=5, mfc="none", mec="#d95f02", mew=1.2, label="smallest angle under 20 deg")
    ax.set_aspect("equal")
    ax.set_xlim(0, T.LENGTH)
    ax.set_ylim(0, T.WIDTH)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Valley mesh, maximum triangle area {area:g} m2: {stats['ncell']:,} cells, smallest angle {stats['smallest_angle_deg']:.1f} deg, "
                 f"{stats['under_20_deg']} under 20 deg", loc="left", fontsize=11)
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01, label="bed less the valley's fall (m)")
    path = out / f"mesh_area{area:g}.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"==> {path}", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["level", "planar"], default="planar")
    ap.add_argument("--var-tilt", action=argparse.BooleanOptionalAction, default=True, help="planar: variable tilt (mixed_cells.Tilt_tables); --no-var-tilt the plain planar cell")
    ap.add_argument("--fit-share", type=float, default=0.25, help="--planar-cells fit: a cell is planar when less than this share of its bed is more than 0.1 m off its plane (a diagnostic, 2026-12-04)")
    ap.add_argument("--ground", type=float, nargs=3, default=[0.1, 0.5, 0.05], metavar=("DROP", "KEPT", "SLOPE"), help="--planar-cells ground: the plane is fitted to the ground with the samples more than DROP m below it left out (mixed_cells.fit_planes_ground); the cell is planar when at least KEPT of its samples are kept and the plane's slope is at most SLOPE, else it has one level")
    ap.add_argument("--planar-cells", choices=["all", "plain", "fit", "ground"], default="all", help="planar: every cell planar, or only the cells that hold no channel (no point of a 66-point lattice within TOP_WIDTH/2 of the centreline); the others keep one level")
    ap.add_argument("--tilt-sheet", type=int, choices=[0, 1, 2, 3], default=0, help="variable tilt: 1 a cell whose water does not reach its plane anywhere takes no one-sided neighbour for alpha; 2 such a cell has alpha 0 (mixed_cells.TILT_SHEET)")
    ap.add_argument("--edge-cap", type=int, choices=[0, 1, 2, 3], default=0, help="the discharge a side sends through an edge is at most |q| x area / inradius (mixed_cells.EDGE_CAP): 1 applied, 2 counted only")
    ap.add_argument("--tilt-over", type=int, default=0, help="storage study: the variable-tilt cell's storage from samples x this many points a cell (0: 64, as it was)")
    ap.add_argument("--tilt-store", type=int, default=2, choices=[0, 1, 2], help="variable-tilt tables: 2 (the default since 2026-12-06) sample arrays for the planar cells only and without the unsorted samples (same numbers but for rounding); 1 for the planar cells only (same numbers); 0 as they were")
    ap.add_argument("--kc-floor", type=float, default=1.0, help="variable tilt: the planar table's conveyance is never less than this share of the conveyance of the cell's own storage samples (1: the default since 2026-12-05; 0.5: 2026-12-04; 0: off, as before)")
    ap.add_argument("--ditch-slope", type=int, default=0, help="experiment (2026-12-05, off): the water of a variable-tilt cell that holds a ditch slopes along the ditch by its one-level share (mixed_cells.DITCH_SLOPE); 1: always, 2: only with its water below its plane; 3, 4: as 1, 2 with the direction from the cell's own bed (cells whose low ground is not a line across them are not marked; 5: as 4 with only the neighbours along the ditch)")
    ap.add_argument("--wall-mirror", choices=["point", "normal"], default="normal", help="the image of a cell behind a boundary edge, for its gradients: across the wall's line (normal, the default since 2026-12-05), or through the middle of the edge (point, as before)")
    ap.add_argument("--tilt-ramp", type=float, nargs=2, default=[0.1, 0.5], metavar=("LO", "HI"))
    ap.add_argument("--area", type=float, default=500.0, help="maximum triangle area (m2): 500 and 2000 are run_phase0's coarse meshes")
    ap.add_argument("--samples", type=int, default=32, help="bed samples a cell (as lake_rest.py)")
    ap.add_argument("--over", type=int, default=64, help="points behind each table sample (cell_samples groups samples * over points; 1: no grouping)")
    ap.add_argument("--edge-nsub", type=int, default=8, help="subfaces an edge, at the steps of the bed (mixed_cells.edge_rows_breaks)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", type=Path, default=HERE / "results_valley")
    ap.add_argument("--final-time", type=float, default=None, help="s (default: the whole hydrograph, 5.5 h)")
    ap.add_argument("--dt-probe", type=float, default=None, metavar="SECONDS", help="a diagnostic: record what sets every time step limit under this (the cell, its state and its neighbours') to dt_probe.jsonl")
    ap.add_argument("--mom-probe", type=float, nargs=3, default=None, metavar=("CELL", "T0", "T1"), help="a diagnostic: between T0 and T1 (s) write the momentum budget of one cell every step (mom_probe.jsonl) and have the kernel print its subface fluxes to stderr (PROBEF)")
    ap.add_argument("--mesh-only", action="store_true")
    ap.add_argument("--smoke", type=float, default=None, metavar="MINUTES", help="stop after this much model time, a line every yieldstep")
    # not in the brief:
    ap.add_argument("--max-wall", type=float, default=None, metavar="MINUTES", help="stop at the first yieldstep after this much wall time (the outputs are written)")
    ap.add_argument("--spin-up", type=float, default=None, metavar="SECONDS", help="SMOKE TESTS ONLY: shorten run_phase0's 5400 s of base flow so that a short run reaches the flood; not the benchmark's hydrograph")
    ap.add_argument("--low-froude", type=int, default=1, help="as the other Mixed_cells set-ups (lake_rest, ditch_plane, sheet_slope)")
    ap.add_argument("--tangential-upwind", action=argparse.BooleanOptionalAction, default=True, help="likewise")
    args = ap.parse_args()
    import mixed_cells as _mc
    _mc.KC_FLOOR = float(args.kc_floor)
    _mc.TILT_OVER, _mc.TILT_STORE = int(args.tilt_over), int(args.tilt_store)
    _mc.EDGE_CAP = int(args.edge_cap)
    _mc.WALL_MIRROR = args.wall_mirror
    _mc.DITCH_SLOPE = args.ditch_slope
    _mc.TILT_SHEET = int(args.tilt_sheet)

    import anuga
    import run_phase0 as P
    import terrain as T

    if args.mesh_only:
        mesh_report(build_domain(args.area), args.area, args.out)
        return 0

    import mixed_cells
    from ditch_plane import cell_samples
    from subgrid_tables import SubgridTables, Subgrid_storage_operator

    if args.spin_up is not None:
        P.T_SPIN = float(args.spin_up)                                  # read by P.inflow at each call
    t_peak_in = P.T_SPIN + P.T_RISE                                     # the peak of the inflow (2.5 h)
    hydro_end = P.T_SPIN + P.T_RISE + P.T_FALL
    final = hydro_end if args.final_time is None else args.final_time
    if args.smoke is not None:
        final = min(final, args.smoke * 60.0)
    planar = args.kind == "planar"
    vt = planar and args.var_tilt
    kind_name = "level" if not planar else ("planar_vt" if vt else "planar")
    name = args.name or f"{kind_name}_a{args.area:g}" + ("_smoke" if args.smoke is not None else "")
    outdir = args.out / name
    outdir.mkdir(parents=True, exist_ok=True)

    domain = build_domain(args.area)
    domain.set_name(name)
    domain.set_store(False)
    domain.set_flow_algorithm("DE0")
    domain.set_compute_mode("legacy")
    domain.set_low_froude(args.low_froude)
    domain.set_tangential_upwind(args.tangential_upwind)
    domain.set_betas(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    n, area, cen, nodes, tris = len(domain), domain.areas, domain.centroid_coordinates, domain.nodes, domain.triangles
    x, y = cen.T
    bed, manning = T.bed, P.friction
    domain.set_quantity("friction", manning(x, y), location="centroids")
    chan, finder = channel_cells(domain)

    # --- tables -----------------------------------------------------------------------------------------------
    t0 = time.time()
    plane_c, plane, pl = np.zeros(n), np.zeros((n, 2)), np.ones(n, bool)
    if planar:
        plane_c, plane = mixed_cells.fit_planes(nodes, tris, bed)
        if args.planar_cells == "plain":
            bary = np.array([[i, j, 10 - i - j] for i in range(11) for j in range(11 - i)]) / 10.0
            pts = np.einsum("pk,ckd->cpd", bary, nodes[tris])
            pl = (T.distance_to_centreline(pts[:, :, 0], pts[:, :, 1]) > T.TOP_WIDTH / 2).all(axis=1)
            plane[~pl] = 0.0
            print(f"==> Planar cells: {int(pl.sum()):,} that hold no channel; {int((~pl).sum()):,} with one level", flush=True)
        if args.planar_cells == "ground":
            drop, kmin, smax = args.ground
            plane_c, plane, kept = mixed_cells.fit_planes_ground(nodes, tris, bed, drop=drop)
            pl = (kept >= kmin) & (np.hypot(*plane.T) <= smax)
            plane[~pl] = 0.0
            print(f"==> Planar cells: {int(pl.sum()):,} by the ground fit (samples over {drop:g} m below the plane left out; kept at least {kmin:g}, slope at most {smax:g}); {int((~pl).sum()):,} with one level, {int((~pl & ~chan).sum()):,} of them off the centreline; centreline cells planar {int((pl & chan).sum())}", flush=True)
        if args.planar_cells == "fit":
            share = mixed_cells.plane_misfit(nodes, tris, bed, plane_c, plane)
            pl = share < args.fit_share
            plane[~pl] = 0.0
            print(f"==> Planar cells: {int(pl.sum()):,} whose plane fits (under {args.fit_share:g} of the bed over 0.1 m off it); {int((~pl).sum()):,} with one level", flush=True)
        zsub, nsub = cell_samples(nodes, tris, bed, manning, args.samples, over=args.over)
        zp, npl = mixed_cells.planar_samples(nodes, tris, bed, manning, args.samples, plane)
        zsub[pl], nsub[pl] = zp[pl], npl[pl]
    else:
        zsub, nsub = cell_samples(nodes, tris, bed, manning, args.samples, over=args.over)
    tables = SubgridTables(zsub, area, nsub)
    ez, ein, ew = mixed_cells.edge_rows_breaks(domain, tables, bed, manning, args.edge_nsub, clamp=~pl if planar else np.ones(n, bool))
    if planar:
        tables.tlev, tables.tR = identity_tensor(tables)
        s0 = np.hypot(*plane.T)
        ground = T.valley(x) + T.CROSS_SLOPE * T.distance_to_centreline(x, y)        # the flood plain without channel or hollows
        print(f"==> Planes (fit_planes): slope 5/50/95% {np.percentile(s0, [5, 50, 95]).round(5)}, largest {s0.max():.4f}; plane at the centroid less the "
              f"flood plain there: cells off the centreline 5/50/95% {np.percentile((plane_c - ground)[~chan], [5, 50, 95]).round(3)} m, "
              f"cells on it {np.percentile((plane_c - ground)[chan], [5, 50, 95]).round(3)} m; lowest bed of the table below the plane, "
              f"cells on the centreline 5/50/95% {np.percentile((plane_c - tables.zmin)[chan], [5, 50, 95]).round(2)} m", flush=True)
    if vt:
        tables = mixed_cells.tilt_tables(tables, nodes, tris, bed, manning, plane, args.samples, planar=pl)
    print(f"==> {name}: {n:,} cells ({int(chan.sum())} on the centreline); {args.samples} samples a cell, up to {args.edge_nsub} subfaces an edge "
          f"({(ew > 0).sum(axis=1).mean():.1f} on average); tables in {time.time() - t0:.0f} s", flush=True)

    # --- boundaries, inflow, operator (as run_phase0) -------------------------------------------------------------
    outfall_stage = T.channel_bed(T.LENGTH) - 1.0
    br = anuga.Reflective_boundary(domain)
    bo = anuga.Transmissive_n_momentum_zero_t_momentum_set_stage_boundary(domain, function=lambda t: outfall_stage)
    domain.set_boundary({"left": br, "right": bo, "top": br, "bottom": br})
    yc0 = T.centreline(0.0)
    inlet = anuga.Inlet_operator(domain, [[1.0, yc0 - T.TOP_WIDTH / 2], [1.0, yc0 + T.TOP_WIDTH / 2]], Q=P.inflow)
    op = Subgrid_storage_operator(domain, tables, cap_min_fraction=0.0, cfl=0.5, conveyance_friction=True, edge_z=ez,     # after the inlet: runs last
                                  cap_exponent=0.0, drain_limiter=True, edge_invn=ein, tensor=False, tensor_form="flow")
    h0 = P.Rating(0.0).stage(P.Q_BASE) - T.channel_bed(0.0)
    # One level a cell, and variable tilt (alpha 0 at the start): a level pool at run_phase0's initial surface.
    # Plain planar: the cell's table is for a surface parallel to its plane, and that level at the centroid is another
    # volume (7,069 m3 against 15,020 m3 in all on the 500 m2 mesh). It starts with the level pool's volume in each
    # cell: the level table's mean depth, through the planar table.
    level0 = T.water_surface(x, h0)
    if os.environ.get("VALLEY_PERTURB"):          # a diagnostic (2026-12-05): the starting level moved by this much (m), to see what rounding does to the run
        level0 = level0 + float(os.environ["VALLEY_PERTURB"])
    if planar and not vt:
        zl, nl = cell_samples(nodes, tris, bed, manning, args.samples, over=args.over)
        L = SubgridTables(zl, area, nl)
        hl = np.where(level0 > L.zmin, L.depth(np.maximum(level0, L.zmin)), 0.0)
        level0 = np.where(hl > 0.0, tables.eta(hl), tables.zmin)
    op.set_initial_level(level0)
    if planar:
        mix = mixed_cells.Mixed_cells(domain, op, np.zeros(n, bool), plane, planar=pl, plane_c=plane_c, split=None,
                                      tensor_full=True, widths=ew, friction_form="paths", vtilt=vt, tilt_ramp=tuple(args.tilt_ramp))
    else:
        mix = mixed_cells.Mixed_cells(domain, op, np.zeros(n, bool), np.zeros((n, 2)), widths=ew)
        # the volume through the boundary with the draining limiter's scaling: Mixed_cells.tensor_friction keeps it
        # for the planar kinds only (tensor_full); the same sum here, before the operator's own friction
        plain_friction = op._set_friction

        def friction_and_boundary(eta, h, kc=None):
            f0 = domain._subgrid_slot_flux[mix.bedges, 0]
            mix.boundary_volume += (domain.timestep or 0.0) * float((np.where(f0 < 0.0, domain._subgrid_phi[mix.bedges // 3], 1.0) * f0).sum())
            plain_friction(eta, h, kc)
        op._set_friction = friction_and_boundary
    alpha_peak = np.zeros(n)
    if vt:
        # the largest alpha each cell's storage has had while wet, every step
        table_eta = tables.eta

        def eta_and_peak(h):
            out = table_eta(h)
            np.maximum(alpha_peak, np.where(np.asarray(h) > H_WET, tables.alpha, 0.0), out=alpha_peak)
            return out
        tables.eta = eta_and_peak

    Q = domain.quantities
    w, z, xm, ym = (Q[q].centroid_values for q in ("stage", "elevation", "xmomentum", "ymomentum"))

    def tilt_now():
        """The share of its plane's gradient that each cell's storage surface has now."""
        return tables.alpha.copy() if vt else np.full(n, 1.0 if planar else 0.0)

    def wet_area_cells():
        if vt:
            return tables.frac * area                                   # the wet share of the cell's samples
        return tables.wet_area(np.maximum(w, tables.zmin))

    def level_at(cells, pts):
        """The storage's water surface at points inside the given cells: the centroid level and the cell's tilt."""
        return w[cells] + tilt_now()[cells] * np.einsum("kj,kj->k", plane[cells], pts - cen[cells])

    # --- gauges and sections --------------------------------------------------------------------------------------
    gx = np.array(P.GAUGE_X)
    gauge_xy = np.column_stack([gx, T.centreline(gx)])
    gauge_cells = finder(gauge_xy[:, 0], gauge_xy[:, 1])
    fp_xy = np.array([[fx, T.centreline(fx) + s * o] for fx in FP_X for o in FP_OFFSETS for s in (1.0, -1.0)])
    fp_cells = finder(fp_xy[:, 0], fp_xy[:, 1])
    assert (gauge_cells >= 0).all() and (fp_cells >= 0).all()
    budget_x = np.array(P.GAUGE_X + [P.OUTLET_SECTION_X, T.LENGTH])
    upstream = [x < bx for bx in budget_x]
    dcl = T.distance_to_centreline(x, y)
    plain_cells = dcl > T.TOP_WIDTH / 2                                 # the flood plain: centroid more than half the top width off the centreline

    rec = {k: [] for k in ("times", "q_in", "gauge_stage", "gauge_stage_centroid", "volume", "wet_area", "fp_stage", "fp_stage_centroid",
                           "fp_volume", "fp_wet_area", "fp_volume_off_centreline", "dt_last", "dt_mean", "dt_min", "steps", "wall", "alpha_counts",
                           "boundary_volume", "inlet_volume")}
    q_budget, q_times, v_up_prev, t_prev = [], [], None, None
    peak, t_peak = np.full(n, -np.inf), np.zeros(n)
    alpha_at_peak, alpha_at_peak_t = np.full(n, np.nan), np.nan
    nsteps, stopped, vol0 = 0, "", float(((w - z) * area).sum())
    counts = np.zeros(6, int)
    print(f"==> {name}: h0 {h0:.3f} m, volume at the start {vol0:.0f} m3, final time {final / 3600:.3f} h"
          + (f"; SPIN-UP SHORTENED to {P.T_SPIN:g} s (smoke test)" if args.spin_up is not None else ""), flush=True)
    if args.dt_probe is not None:
        # what sets a small step: the operator's cap (cfl r / max(|q|/h + sqrt(g h), the kernel's wave speed)) or the kernel's own (r / wave speed)
        import json as _json
        probe_file = open(outdir / "dt_probe.jsonl", "w")
        limit0 = op._limit_timestep
        a_prev = [tables.alpha.copy() if vt else np.zeros(n)]
        radii = np.asarray(domain.radii)

        def limit_and_probe(eta, h):
            limit0(eta, h)
            ms = np.asarray(domain.max_speed) if getattr(domain, "max_speed", None) is not None else np.zeros(n)
            hh = np.asarray(h); wetc = hh > 1.0e-6
            sp = np.where(wetc, np.hypot(xm, ym) / np.maximum(hh, 1e-300), 0.0)
            c = np.where(wetc, np.maximum(sp + np.sqrt(anuga.g * np.maximum(hh, 0.0)), ms), 0.0)
            cap_cell = np.where(c > 0, 0.5 * radii / np.maximum(c, 1e-300), np.inf)
            kern_cell = np.where(ms > domain.epsilon, radii / np.maximum(ms, 1e-300), np.inf)
            cap, kern = float(domain.evolve_max_timestep), float(domain.flux_timestep)
            al = tables.alpha if vt else np.zeros(n)
            if min(cap, kern) < args.dt_probe:
                which = "operator cap" if cap <= kern else "kernel"
                k = int(np.argmin(cap_cell if cap <= kern else kern_cell))
                js = [int(j) for j in domain.neighbours[k] if j >= 0]
                fr = getattr(tables, "frac", None)
                rec = dict(t=float(domain.get_time()), which=which, cap=cap, kernel=kern, cell=k, x=float(x[k]), y=float(y[k]), d_centreline=float(T.distance_to_centreline(x[k], y[k])),
                           planar=bool(pl[k]) if planar else False, channel=bool(chan[k]), h_mm=1000 * float(hh[k]), speed_q_over_h=float(sp[k]), celerity=float(np.sqrt(anuga.g * max(hh[k], 0.0))),
                           kernel_speed=float(ms[k]), q=float(np.hypot(xm[k], ym[k])), alpha=float(al[k]), alpha_prev=float(a_prev[0][k]),
                           wet_fraction=float(fr[k]) if fr is not None else None, slope_plane=float(np.hypot(*plane[k])), level=float(w[k]), zmin=float(tables.zmin[k] if not vt else tables.P.zmin[k]),
                           nb=[dict(cell=j, h_mm=1000 * float(hh[j]), alpha=float(al[j]), alpha_prev=float(a_prev[0][j]), level=float(w[j]), planar=bool(pl[j]) if planar else False, channel=bool(chan[j]), speed=float(sp[j])) for j in js])
                probe_file.write(_json.dumps(rec) + "\n"); probe_file.flush()
            a_prev[0] = al.copy()
        op._limit_timestep = limit_and_probe
    if args.mom_probe is not None:
        # the momentum budget of one cell, step by step: state and kernel output at the flux call, state after the step
        import ctypes as _ct
        import json as _json2
        K, mp0, mp1 = int(args.mom_probe[0]), float(args.mom_probe[1]), float(args.mom_probe[2])
        dll = _ct.CDLL(str(HERE / "mixed_flux.so"))
        pc, ps = _ct.c_int64.in_dll(dll, "mixed_probe_cell"), _ct.c_double.in_dll(dll, "mixed_probe_speed")
        mom_file = open(outdir / "mom_probe.jsonl", "w")
        cf0, lt0 = domain.compute_fluxes, op._limit_timestep
        nbK = [int(j) for j in domain.neighbours[K]]
        cells = [K] + [j for j in nbK if j >= 0]
        pending = [None]

        def state():
            al = tables.alpha if vt else np.zeros(n)
            return dict(q=[[float(xm[c]), float(ym[c])] for c in cells], h=[float(w[c] - z[c]) for c in cells], w=[float(w[c]) for c in cells],
                        alpha=[float(al[c]) for c in cells], n=[float(op.friction.centroid_values[c]) for c in cells])

        def fluxes_and_probe():
            on = mp0 <= domain.get_time() <= mp1
            pc.value, ps.value = (K, -1.0) if (on and not __import__("os").environ.get("MOM_NO_PRINT")) else (-1, 1.0e300)
            if on and pc.value >= 0:
                import sys as _sys
                print(f"PROBET t {domain.get_time():.9f}", file=_sys.stderr, flush=True)
            cf0()
            if on:
                Xq, Yq, Sq = Q["xmomentum"], Q["ymomentum"], Q["stage"]
                pending[0] = dict(t=float(domain.get_time()), cell=K, nb=nbK, area=float(area[K]), before=state(),
                                  eu=[float(Sq.explicit_update[K]), float(Xq.explicit_update[K]), float(Yq.explicit_update[K])],
                                  slot=domain._subgrid_slot_flux[3 * K:3 * K + 3].tolist(), pres=domain._subgrid_cell_pres[K].tolist(),
                                  grad=mix.grad[K].tolist(), gdepth=float(mix.depth[K]), dref=float(mix.dref[K]), neff=[float(mix.neff[c]) for c in cells],
                                  max_speed=float(domain.max_speed[K]), flux_timestep=float(domain.flux_timestep), ecap=mix.cap_out[3 * K:3 * K + 3].tolist())
        domain.compute_fluxes = fluxes_and_probe

        def limit_and_mom(eta, h):
            lt0(eta, h)
            if pending[0] is not None:
                r = pending[0]; pending[0] = None
                r.update(dt=float(domain.timestep), phi=[float(domain._subgrid_phi[c]) for c in cells], after=state(), cap=float(domain.evolve_max_timestep))
                mom_file.write(_json2.dumps(r) + "\n"); mom_file.flush()
        op._limit_timestep = limit_and_mom
    wall0 = time.time()
    for t in domain.evolve(yieldstep=P.YIELDSTEP, finaltime=final):
        nsteps += domain.number_of_steps
        if not (np.isfinite(w).all() and np.isfinite(xm).all() and np.isfinite(ym).all()):
            bad = np.flatnonzero(~(np.isfinite(w) & np.isfinite(xm) & np.isfinite(ym)))
            stopped = f"not finite at t = {t:g} s in {len(bad)} cells, first at {cen[bad[0]].round(1).tolist()}"
            print(f"==> STOPPED: {stopped}", flush=True)
            break
        h = w - z                                                       # the mean depth: the bed is live under the tables
        vol_cells = area * h
        v_up = np.array([vol_cells[m].sum() for m in upstream])
        if v_up_prev is not None:
            tt = np.linspace(t_prev, t, 61)
            qq = np.array([P.inflow(u) for u in tt])
            vin = np.sum(0.5 * (qq[1:] + qq[:-1]) * np.diff(tt))
            q_budget.append((vin - (v_up - v_up_prev)) / (t - t_prev))
            q_times.append(0.5 * (t + t_prev))
        dt_mean = (t - t_prev) / max(domain.number_of_steps, 1) if t_prev is not None else np.nan
        v_up_prev, t_prev = v_up, t
        wa = wet_area_cells()
        wetc = h > H_WET
        if vt:
            al = tables.alpha
            counts = np.array([(wetc & m & s).sum() for m in (chan, ~chan) for s in (al <= 0.0, (al > 0.0) & (al < 1.0), al >= 1.0)])
            if np.isnan(alpha_at_peak_t) and t >= t_peak_in - 1e-6:
                alpha_at_peak, alpha_at_peak_t = np.where(wetc, al, np.nan), t
        rec["times"].append(t)
        rec["q_in"].append(P.inflow(t))
        rec["gauge_stage"].append(level_at(gauge_cells, gauge_xy))
        rec["gauge_stage_centroid"].append(w[gauge_cells].copy())
        rec["volume"].append(float(vol_cells.sum()))
        rec["wet_area"].append(float(wa.sum()))
        rec["fp_stage"].append(level_at(fp_cells, fp_xy))
        rec["fp_stage_centroid"].append(w[fp_cells].copy())
        rec["fp_volume"].append(float(vol_cells[plain_cells].sum()))
        rec["fp_wet_area"].append(float(wa[plain_cells].sum()))
        rec["fp_volume_off_centreline"].append(float(vol_cells[~chan].sum()))
        rec["dt_last"].append(float(domain.timestep))
        rec["dt_mean"].append(dt_mean)
        rec["dt_min"].append(float(getattr(domain, "recorded_min_timestep", np.nan)) if domain.number_of_steps else np.nan)
        rec["steps"].append(nsteps)
        rec["wall"].append(time.time() - wall0)
        rec["alpha_counts"].append(counts.copy())
        rec["boundary_volume"].append(float(mix.boundary_volume))
        rec["inlet_volume"].append(float(inlet.total_applied_volume))
        higher = w > peak
        peak[higher] = w[higher]
        t_peak[higher] = t
        qb = q_budget[-1] if q_budget else np.zeros(len(budget_x))
        line = (f"   t {t / 3600:5.2f} h  Qin {rec['q_in'][-1]:5.1f}  Qout {qb[-1]:6.2f} m3/s  steps {nsteps:8d}  wall {rec['wall'][-1]:6.0f} s  "
                f"dt {rec['dt_last'][-1]:.4f} s (mean {dt_mean:.4f})"
                + (f"  alpha 0 / between / 1: channel cells {counts[0]} / {counts[1]} / {counts[2]}, others {counts[3]} / {counts[4]} / {counts[5]}" if vt else ""))
        if args.smoke is not None:
            sp = np.hypot(xm, ym) / np.maximum(h, 1e-3)
            j = int(np.argmax(sp))
            budget = rec["volume"][-1] - vol0 - rec["inlet_volume"][-1] - rec["boundary_volume"][-1]
            print(line + f"  held {rec['volume'][-1]:8.0f} m3 (flood plain {rec['fp_volume'][-1]:.0f})  budget {budget:+.2e} m3  max speed {sp[j]:.2f} m/s at "
                  f"{cen[j].round(0).tolist()} depth {h[j]:.4f}", flush=True)
        elif abs(t / 1800.0 - round(t / 1800.0)) < 1e-9:
            print(line, flush=True)
        if args.max_wall is not None and time.time() - wall0 > args.max_wall * 60.0:
            stopped = f"wall time over {args.max_wall:g} min at t = {t:g} s"
            print(f"==> STOPPED: {stopped}", flush=True)
            break
    wall = time.time() - wall0

    times, q_in = np.array(rec["times"]), np.array(rec["q_in"])
    inflow_volume = np.concatenate([[0.0], np.cumsum(0.5 * (q_in[1:] + q_in[:-1]) * np.diff(times))])     # as run_phase0 (trapezium at the yieldsteps)
    volume = np.array(rec["volume"])
    t_end = float(times[-1]) if len(times) else 0.0
    # volume held less what the inlet put in, plus what left through the boundary (the kernel's own fluxes with the
    # draining limiter's scaling, Mixed_cells.boundary_volume: positive into the domain). Zero if volume is conserved.
    outflow = -float(mix.boundary_volume)
    if mixed_cells.KC_FLOOR > 0.0 or mixed_cells.NEFF_GUARD:
        print(f"==> diagnostics: conveyance floor set in {getattr(tables, 'kc_floored', 0):,} of {getattr(tables, 'kc_tilted', 0):,} wet cell-steps with alpha above 0; neff guard bound in {mix.neff_bound:,} cell-steps (most {mix.neff_bound_most:.3g} times the bound) of {nsteps * n:,}", flush=True)
    budget = float(volume[-1] - vol0 - inlet.total_applied_volume + outflow) if len(volume) else float("nan")
    dts = np.diff(times) / np.maximum(np.diff(np.array(rec["steps"])), 1) if len(times) > 1 else np.array([np.nan])
    summary = dict(name=name, kind=args.kind, var_tilt=bool(vt), args={a: (str(v) if isinstance(v, Path) else v) for a, v in vars(args).items()},
                   ncell=int(n), channel_cells=int(chan.sum()), steps=int(nsteps), wall_s=wall, ms_a_step=1000.0 * wall / max(nsteps, 1),
                   model_time_s=t_end, final_time_s=float(final), stopped=stopped,
                   volume_start_m3=vol0, volume_end_m3=float(volume[-1]) if len(volume) else None,
                   inflow_volume_m3=float(inlet.total_applied_volume), inflow_volume_trapezium_m3=float(inflow_volume[-1]) if len(times) else None,
                   outflow_volume_m3=outflow, outflow_volume_domain_integral_m3=-float(domain.get_boundary_flux_integral()),
                   volume_budget_m3=budget, volume_budget_relative=budget / max(float(inlet.total_applied_volume), 1e-300),
                   dt_min_s=float(np.nanmin(rec["dt_min"])) if np.isfinite(rec["dt_min"]).any() else None,
                   dt_mean_s=t_end / max(nsteps, 1), dt_smallest_yield_mean_s=float(np.nanmin(dts)),
                   limited_cell_steps_stage_depth=[float(v) for v in mix.limited],
                   drain_limited_cell_steps=int(getattr(domain, "subgrid_limited_cell_steps", 0)),
                   spin_up_s=float(P.T_SPIN), t_peak_inflow_s=float(t_peak_in), low_froude=int(domain.low_froude),
                   **(dict(alpha_change_mean=float(tables.stat[2] / max(tables.stat[0], 1.0)), alpha_change_max=float(tables.stat[3]),
                           alpha_mean_wet=float(tables.stat[1] / max(tables.stat[0], 1.0)), alpha_at_peak_inflow_t=None if np.isnan(alpha_at_peak_t) else float(alpha_at_peak_t)) if vt else {}))
    json.dump(summary, open(outdir / "summary.json", "w"), indent=1)
    np.savez_compressed(
        outdir / "series.npz",
        times=times, q_in=q_in, gauge_x=gx, gauge_xy=gauge_xy, gauge_cells=gauge_cells,
        gauge_stage=np.array(rec["gauge_stage"]), gauge_stage_centroid=np.array(rec["gauge_stage_centroid"]),
        q_times=np.array(q_times), q_sections=np.array(q_budget), section_x=budget_x,
        volume=volume, inflow_volume=inflow_volume, inlet_volume=np.array(rec["inlet_volume"]), boundary_volume=np.array(rec["boundary_volume"]),
        wet_area=np.array(rec["wet_area"]), peak_stage=peak, t_peak=t_peak,
        centroids=cen, areas=area, nodes=nodes, triangles=tris, bed_centroid=bed(x, y), table_zmin=np.asarray(getattr(tables, "P", tables).zmin),
        fp_xy=fp_xy, fp_cells=fp_cells, fp_ground=bed(fp_xy[:, 0], fp_xy[:, 1]), fp_distance=T.distance_to_centreline(fp_xy[:, 0], fp_xy[:, 1]),
        fp_stage=np.array(rec["fp_stage"]), fp_stage_centroid=np.array(rec["fp_stage_centroid"]),
        fp_volume=np.array(rec["fp_volume"]), fp_wet_area=np.array(rec["fp_wet_area"]), fp_volume_off_centreline=np.array(rec["fp_volume_off_centreline"]),
        flood_plain_cells=plain_cells, channel_cells=chan,
        dt_last=np.array(rec["dt_last"]), dt_mean=np.array(rec["dt_mean"]), dt_min=np.array(rec["dt_min"]), steps=np.array(rec["steps"]), wall=np.array(rec["wall"]),
        plane=plane, plane_c=plane_c, stage_end=w.copy(), elevation_end=z.copy(), xmom_end=xm.copy(), ymom_end=ym.copy(),
        alpha_counts=np.array(rec["alpha_counts"]), alpha_counts_columns=np.array(["channel 0", "channel between", "channel 1", "other 0", "other between", "other 1"]),
        alpha_peak_inflow=alpha_at_peak, alpha_end=np.where(w - z > H_WET, tilt_now(), np.nan) if vt else np.full(n, np.nan),
        alpha_max=alpha_peak if vt else np.full(n, np.nan),
        **(dict(ditch_cell=mix.ditch_cell, ditch_dir=mix.ditch_dir, ditch_elong=tables.ditch_elong, ditch_share=tables.ditch_share,
                ditch_edge=getattr(mix, "ditch_edge", mix.ditch_cell)) if (mixed_cells.DITCH_SLOPE >= 3 and vt) else {}))
    mix.cap_report({"centreline cells": chan, "other cells": ~chan, "planar cells": pl if planar else np.zeros(n, bool)})
    print(f"==> {name}: {t_end / 60:.0f} min of model time, {nsteps:,} steps in {wall:,.0f} s ({summary['ms_a_step']:.2f} ms a step); time step mean "
          f"{summary['dt_mean_s']:.4f} s, smallest {summary['dt_min_s']}; volume budget {budget:+.3e} m3 of {inlet.total_applied_volume:.0f} m3 in "
          f"(held {volume[-1] - vol0:+.0f}, out {outflow:.0f}); {outdir}", flush=True)
    return 1 if stopped.startswith("not finite") else 0


if __name__ == "__main__":
    sys.exit(main())
