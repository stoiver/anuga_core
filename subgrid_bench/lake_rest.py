"""A still pond on tilted ground: do planar cells keep a lake at rest?

The plane of sheet_slope.py (200 m by 400 m, rows of triangles 25 m deep) with every side a wall, no rain and no
inflow. A pond with a level surface stands against the south wall up to the shoreline y = SHORE: the cells south
of it are wet all over, the row that holds the shoreline is wet in part, the rest is dry. With --ditches a level
ditch (0.8 m by 0.5 m) runs along the middle of every row; the ditches above the pond start empty.

A planar cell's storage is for a surface parallel to its plane, so it cannot hold the wedge of water of the
shoreline row: a cell is wet all over to one depth above its plane, or dry above its ditch. Two starts:

  --start level   every cell whose ground at the centroid is below the pond level stands at that level, the rest
                  are dry, their ditch too (both kinds of cell)
  --start wedge   as level, and the cells of the shoreline row whose centroid is above the pond level hold the
                  true wedge of water: as a film in a planar cell (not at rest: it must drain into the pond and
                  stop), as a level pool in a level cell (at rest, the ditch of the shoreline row full)

    python lake_rest.py planar --slope 0.001 [--ditches] [--start level] [--hours 1]
    python lake_rest.py level  ...          one level a cell (first-order subgrid cells), the control

Reported every 10 minutes: the largest discharge and speed, the departure of the pond's level, the water above
the shoreline row, and the change in the volume held.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["planar", "level"])
    ap.add_argument("--slope", type=float, default=0.001)
    ap.add_argument("--ditches", action="store_true")
    ap.add_argument("--shore", type=float, default=187.5, help="y of the shoreline (m)")
    ap.add_argument("--start", choices=["level", "wedge"], default="level")
    ap.add_argument("--thin-layer", action="store_true", help="level (experiment): Stelling's thin layer calculation at the edges that fall free")
    ap.add_argument("--thin-plain", action="store_true", help="--thin-layer: the thin layer depth is volume / area, as in the paper")
    ap.add_argument("--row", type=float, default=25.0)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--edge-nsub", type=int, default=8)
    ap.add_argument("--no-edge-breaks", action="store_true")
    ap.add_argument("--planar-friction", choices=["coupled", "uncoupled", "paths"], default="paths")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--dry-uphill-level", action="store_true", help="planar (experiment): an unconnected neighbour up the plane counts as level with the cell")
    ap.add_argument("--planar-blend", action="store_true", help="planar (experiment): cells part level pool, part planar sheet, by the friction slope (mixed_cells.Blend_tables)")
    ap.add_argument("--blend-tilt", choices=["plane", "neighbours"], default="plane", help="--planar-blend: the tilt of a cell's surface is theta times its plane's, or theta times the planar cell's own (from its neighbours)")
    ap.add_argument("--blend-cap", type=float, default=1.0, help="--planar-blend (diagnostics): theta no larger than this")
    ap.add_argument("--split-conveyance", action="store_true", help="planar (diagnostics): the discharge across the ditches is shared among the subfaces by conveyance, as in a level cell")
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
    ap.add_argument("--probe", type=float, nargs=2, help="--planar-blend: keep theta's history in the cell nearest this point (saved with --state)")
    ap.add_argument("--state", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=HERE / "results_sheet" / "lake_rest.jsonl")
    args = ap.parse_args()
    import mixed_cells as _mc
    _mc.KC_FLOOR = float(args.kc_floor)
    _mc.TILT_OVER, _mc.TILT_STORE = int(args.tilt_over), int(args.tilt_store)
    _mc.EDGE_CAP = int(args.edge_cap)
    _mc.WALL_MIRROR = args.wall_mirror
    _mc.DITCH_SLOPE = args.ditch_slope
    _mc.TILT_SHEET = int(args.tilt_sheet)
    import anuga
    sys.path.insert(0, str(HERE))
    import mixed_cells
    import sheet_slope
    from ditch_plane import cell_samples
    from subgrid_tables import SubgridTables, Subgrid_storage_operator
    S = sheet_slope.SLOPE = args.slope                                   # read by make_bed when it is called
    LY, MANNING = sheet_slope.LY, sheet_slope.MANNING
    ditch_y = np.zeros(0)
    if args.ditches:
        ys = np.r_[0.0, sheet_slope.row_lines(args.row), LY]
        ditch_y = 0.5 * (ys[1:] + ys[:-1])
    bed, manning = sheet_slope.make_bed(ditch_y)
    domain = sheet_slope.row_domain(args.row)
    domain.set_store(False)
    domain.set_flow_algorithm("DE0")
    domain.set_compute_mode("legacy")
    domain.set_low_froude(1)
    domain.set_tangential_upwind(True)
    domain.set_betas(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    n, area, cen, nodes, tris = len(domain), domain.areas, domain.centroid_coordinates, domain.nodes, domain.triangles
    planar = args.kind == "planar"
    zsub, nsub = cell_samples(nodes, tris, bed, manning, args.samples)
    plane_c, fitted = S * cen[:, 1], np.tile([0.0, S], (n, 1))
    if planar:
        plane_c, fitted = mixed_cells.fit_planes(nodes, tris, bed)
        if args.ground_fit:
            # the plane fitted to the ground with what lies over 0.1 m below it left out; the rule (kept >= 0.5 of the samples, slope <= 0.05) is reported, not applied here
            plane_c, fitted, kept_g = mixed_cells.fit_planes_ground(nodes, tris, bed)
            rule_g = (kept_g >= 0.5) & (np.hypot(*fitted.T) <= 0.05)
            print(f"    ground fit: by the rule planar {int(rule_g.sum()):,} of {len(rule_g):,} cells (kept at least {kept_g.min():.3f}, slope at most {np.hypot(*fitted.T).max():.4f})", flush=True)
        zsub, nsub = mixed_cells.planar_samples(nodes, tris, bed, manning, args.samples, fitted)
    zlev, nlev = cell_samples(nodes, tris, bed, manning, args.samples)
    tables = SubgridTables(zsub, area, nsub)
    ew = None
    if args.no_edge_breaks:
        ez, ein = mixed_cells.edge_rows(domain, tables, bed, manning, args.edge_nsub, clamp=np.full(n, not planar))
    else:
        ez, ein, ew = mixed_cells.edge_rows_breaks(domain, tables, bed, manning, args.edge_nsub, clamp=np.full(n, not planar))
    if planar:
        tables.tlev, tables.tR = sheet_slope.across_tensor(tables, nodes, tris, cen, bed, manning, fall=S)
    blend = planar and args.planar_blend
    if blend:
        tables = mixed_cells.Blend_tables(tables, SubgridTables(zlev, area, nlev))
    pool = planar and args.pool_sheet
    if pool:
        tables = mixed_cells.Pool_tables(tables, SubgridTables(zlev, area, nlev), nodes, tris, bed, fitted, np.ones(n, bool), args.samples)
    vt = planar and (args.var_tilt if args.var_tilt is not None else not blend and not pool)     # the default planar cell
    if vt:
        assert not blend and not pool
        tables = mixed_cells.tilt_tables(tables, nodes, tris, bed, manning, fitted, args.samples)
    domain.set_quantity("friction", MANNING, location="centroids")
    wall = anuga.Reflective_boundary(domain)
    domain.set_boundary({"wall": wall, "outlet": wall})
    op = Subgrid_storage_operator(domain, tables, cap_min_fraction=0.0, cfl=0.5, conveyance_friction=True, edge_z=ez,
                                  cap_exponent=0.0, drain_limiter=True, edge_invn=ein, tensor=False, tensor_form="flow")
    pond = S * args.shore
    vy = nodes[tris][:, :, 1]
    if planar and not pool and not vt:
        wet0 = plane_c < pond                                            # the plane at the centroid is under water
        level = np.where(wet0, np.maximum(tables.zmin, pond), tables.zmin)   # blend: theta is 0 at the start, the cells are level cells
        if args.start == "wedge":
            assert not blend
            # the true volume of a level pond in each cell, held as a film above the plane where the cell cannot stand
            # at the pond level
            zt, _ = cell_samples(nodes, tris, bed, manning, args.samples)
            true = SubgridTables(zt, area, nsub).depth(np.full(n, pond))
            part = ~wet0 & (vy.min(axis=1) < args.shore) & (true > 0.0)
            level = np.where(part, plane_c + true, level)
    else:
        wet0 = S * cen[:, 1] < pond                                      # the same cells as the planar start
        level = np.where(wet0, np.maximum(tables.zmin, pond), tables.zmin)
        if args.start == "wedge":
            level = np.maximum(tables.zmin, pond)                        # a level pool in every cell: the wedge too
    if args.ditches:                                                     # the ditches above the pond start empty
        above = vy.min(axis=1) >= args.shore - 1e-9
        level = np.where(above, tables.zmin, level)
    op.set_initial_level(level)
    if planar:
        mix = mixed_cells.Mixed_cells(domain, op, np.zeros(n, bool), fitted, planar=np.ones(n, bool), plane_c=plane_c,
                                      split=np.tile([-1.0, -1.0 if args.split_conveyance else 1.0], (n, 1)), tensor_full=True, widths=ew, friction_form=args.planar_friction, dry_uphill_level=args.dry_uphill_level,
                                      blend=blend, blend_relax=args.blend_relax, blend_tilt=args.blend_tilt, blend_cap=args.blend_cap,
                                      split_rule=args.split_rule, split_relax=args.split_relax, blend_source=args.blend_source, blend_down=args.blend_down, pool=pool, vtilt=vt, tilt_ramp=tuple(args.tilt_ramp))
        if blend and args.probe:
            mix.probe = int(np.argmin(np.hypot(*(cen - args.probe).T)))
    else:
        mix = mixed_cells.Mixed_cells(domain, op, np.zeros(n, bool), np.zeros((n, 2)), widths=ew, thin=args.thin_layer, thin_sill=not args.thin_plain)
    Q = domain.quantities
    w, z, xm, ym = (Q[q].centroid_values for q in ("stage", "elevation", "xmomentum", "ymomentum"))
    inpond = vy.max(axis=1) <= args.shore + 1e-9                         # cells wholly under the pond's surface
    shore = (vy.min(axis=1) < args.shore) & ~inpond                      # the row that holds the shoreline
    upland = ~inpond & ~shore
    vol0 = float(((w - z) * area).sum())
    name = (f"{args.kind}{' (dry uphill level)' if args.dry_uphill_level else ''}{' blend (' + args.blend_tilt + ')' if blend else ''}{' pool and sheet' if pool else ''}{f' variable tilt (ramp {args.tilt_ramp[0]:g}-{args.tilt_ramp[1]:g})' if vt else ''}{f' relax {args.blend_relax:g} s' if blend and args.blend_relax else ''}, {' split ' + args.split_rule if args.split_rule != 'fixed' else ''}, slope {S:g}, {'ditches' if args.ditches else 'no ditches'}, start {args.start}, shoreline y {args.shore:g} m "
            f"(pond level {pond:.4f} m)")
    print(f"==> {name}: {n} cells: {int(inpond.sum())} under the pond, {int(shore.sum())} on the shoreline, {int(upland.sum())} above; "
          f"fall across a cell {1000*S*args.row:.0f} mm; volume {vol0:.3f} m3; wet at the start {int((w - z > 1e-9).sum())}", flush=True)
    rows, steps, t0 = [], 0, time.time()
    for t in domain.evolve(yieldstep=60.0, finaltime=args.hours * 3600.0):
        steps += domain.number_of_steps
        h = w - z
        q = np.hypot(xm, ym)
        sp = np.where(h > 1.0e-3, q / np.maximum(h, 1e-12), 0.0)
        k, j = int(np.argmax(q)), int(np.argmax(sp))
        vol = float((h * area).sum())
        dit = float((np.minimum(h, np.maximum(S * cen[:, 1] - z, 0.0)) * area)[~wet0].sum())    # held in cells that started dry
        rec = dict(t=t, started_dry_vol=dit, qmax=float(q[k]), q_at=cen[k].round(1).tolist(), speed_max=float(sp[j]), speed_at=cen[j].round(1).tolist(),
                   pond_dev_mm=float(1000 * np.abs(w - pond)[inpond].max()), pond_mean_mm=float(1000 * np.average((w - pond)[inpond], weights=area[inpond])),
                   shore_vol=float((h * area)[shore].sum()), upland_vol=float((h * area)[upland].sum()), dvol=vol - vol0,
                   flux_to=float(np.abs(Q["stage"].explicit_update * area).max()))
        if blend:
            th = tables.theta[h > 1.0e-5]
            rec.update(theta_max=float(th.max(initial=0.0)), theta_n=int((th > 1.0e-3).sum()))
        if vt:
            th = tables.alpha[h > 1.0e-5]
            rec.update(alpha_max=float(th.max(initial=0.0)), alpha_n=int((th > 0.0).sum()))
        rows.append(rec)
        every = max(600.0, args.hours * 300.0)
        if abs(t / every - round(t / every)) < 1e-9:
            print(f"   {t/60:5.0f} min  |q| max {rec['qmax']:.3e} m2/s at {rec['q_at']}  speed max {rec['speed_max']:.3e} m/s at {rec['speed_at']}  "
                  f"pond level: largest departure {rec['pond_dev_mm']:.4f} mm, mean {rec['pond_mean_mm']:+.4f} mm  shoreline row {rec['shore_vol']:.4f} m3  "
                  f"above {rec['upland_vol']:.2e} m3  in cells that started dry {rec['started_dry_vol']:.3f} m3  volume change {rec['dvol']:+.2e} m3 ({rec['dvol']/vol0:+.1e})", flush=True)
    out = dict(kind=args.kind, dry_uphill_level=args.dry_uphill_level, slope=S, ditches=args.ditches, start=args.start, shore=args.shore, row=args.row, samples=args.samples,
               edge_nsub=args.edge_nsub, edge_breaks=not args.no_edge_breaks, planar_friction=args.planar_friction, hours=args.hours, ncell=int(n),
               vol0=vol0, steps=int(steps), wall_s=time.time() - t0, qmax_run=max(r["qmax"] for r in rows), speed_max_run=max(r["speed_max"] for r in rows),
               qmax_last10=max(r["qmax"] for r in rows[-10:]), speed_last10=max(r["speed_max"] for r in rows[-10:]),
               pond_dev_end_mm=rows[-1]["pond_dev_mm"], started_dry_vol_end=rows[-1]["started_dry_vol"], pond_mean_end_mm=rows[-1]["pond_mean_mm"], dvol_rel=rows[-1]["dvol"] / vol0,
               planar_blend=bool(blend), thin_layer=bool(args.thin_layer), thin_plain=bool(args.thin_plain),
               **(dict(thin_cells_last=int((mix.thin_out[:, 0] < 1.0).sum()), thin_cells_mean=float(mix.thin_stat[1] / max(mix.thin_stat[0], 1.0)),
                       thin_changes_a_step=float(mix.thin_stat[2] / max(mix.thin_stat[0], 1.0)), thin_changes_max=float(mix.thin_stat[3])) if args.thin_layer else {}),
               pool_sheet=bool(pool), var_tilt=bool(vt), tilt_ramp=list(args.tilt_ramp), kc_floor=float(args.kc_floor), tilt_over=int(args.tilt_over), tilt_store=int(args.tilt_store), tilt_sheet=int(args.tilt_sheet), wall_mirror=args.wall_mirror, ditch_slope=int(args.ditch_slope), edge_cap=int(args.edge_cap), **(dict(alpha_max_run=max(r['alpha_max'] for r in rows), alpha_max_last10=max(r['alpha_max'] for r in rows[-10:]), alpha_cells_last=rows[-1]['alpha_n'], alpha_change_mean=float(tables.stat[2] / max(tables.stat[0], 1.0))) if vt else {}), **(dict(pool_counts=tables.counts.tolist(), pool_flips=int(tables.flips)) if pool else {}), blend_source=args.blend_source, blend_down=args.blend_down, blend_relax=args.blend_relax, blend_tilt=args.blend_tilt, blend_cap=args.blend_cap, split_conveyance=args.split_conveyance, split_rule=args.split_rule, split_relax=args.split_relax, omega_max=float(mix.omega[mix.planar].max()) if mix is not None and mix.planar.any() else None, **(dict(theta_max_run=mix.theta_seen, theta_max_last10=max(r["theta_max"] for r in rows[-10:]),
                                                                              theta_change_mean=mix.dtheta[1] / max(mix.dtheta[0], 1.0), theta_change_max=mix.dtheta[2]) if blend else {}),
               series=[[r["t"], r["qmax"], r["speed_max"], r["pond_dev_mm"], r["pond_mean_mm"], r["shore_vol"], r["upland_vol"], r["dvol"]] for r in rows])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(out) + "\n")
    if args.state is not None:
        np.savez(args.state, cen=cen, area=area, stage=w, elevation=z, xmom=xm, ymom=ym, plane_c=plane_c, nodes=nodes, tris=tris,
                 grad=mix.grad, stage_edge=Q["stage"].edge_values, zeta_edge=mix.zeta_ev, pres=domain._subgrid_cell_pres,
                 xeu=Q["xmomentum"].explicit_update, yeu=Q["ymomentum"].explicit_update, seu=Q["stage"].explicit_update,
                 slot=domain._subgrid_slot_flux, neighbours=domain.neighbours, inpond=inpond, shore=shore,
                 **(dict(theta=tables.theta, theta_raw=mix.theta_raw, probe=np.array(mix.probe_hist[-200000:])) if blend else {}),
                 **(dict(kind=tables.kind, pool=tables.pl, sheet=tables.es, tail=tables.T, lev=tables.lev, vs=tables.vs) if pool else {}),
                 **(dict(alpha=tables.alpha, wet_level=tables.wl, wet_fraction=tables.frac) if vt else {}))
    print(f"==> {name}: over {args.hours:g} h largest |q| {out['qmax_run']:.3e} m2/s (last 10 min {out['qmax_last10']:.3e}), largest speed "
          f"{out['speed_max_run']:.3e} m/s (last 10 min {out['speed_last10']:.3e}); pond level at the end within {out['pond_dev_end_mm']:.4f} mm, "
          f"mean {out['pond_mean_end_mm']:+.4f} mm; water above the shoreline row {rows[-1]['upland_vol']:.3e} m3; "
          + (f"alpha: largest in the run {out['alpha_max_run']:.3g}, in the last 10 min {out['alpha_max_last10']:.3g} ({out['alpha_cells_last']} cells above 0 at the end); " if vt else "")
          + (f"theta: largest in the run {out['theta_max_run']:.3g}, in the last 10 min {out['theta_max_last10']:.3g}, change a step mean {out['theta_change_mean']:.2e} largest {out['theta_change_max']:.3g}; " if blend else "")
          + f"{out['started_dry_vol_end']:.3f} m3 in cells that started dry; volume change {out['dvol_rel']:+.1e}; {steps:,} steps, {out['wall_s']:.0f} s", flush=True)
    mix.cap_report({"all cells": np.ones(n, bool)})


if __name__ == "__main__":
    main()
