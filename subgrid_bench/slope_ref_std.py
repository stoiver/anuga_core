"""Fine-mesh run of the slope with ditches of sheet_slope.py by the standard solver, as a check on slope_ref_gvf.py.

The flow is the same at every x, so the mesh is a narrow strip (4 cells wide) of rows of right triangles: rows about
DY deep on the ground, the ditch ND rows deep, lines on both lips of every ditch. Bed at the centroids, Manning 0.067
everywhere, inflow over the top 25 m, free fall at y = 0: as `sheet_slope.py std`. Mean depth for 100 < y < 300.

    python slope_ref_std.py DY [--q 0.6] [--nd 2] [--dx DX] [--first-ditch 37.5]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from sheet_slope import DITCH_WIDTH, LY, MANNING, SLOPE, TOP, make_bed

HERE = Path(__file__).resolve().parent


def strip_mesh(dy, nd, dx, ditches, ncol=4):
    lines = [0.0]
    for lo, hi in [(d - 0.5 * DITCH_WIDTH, d + 0.5 * DITCH_WIDTH) for d in ditches] + [(LY, LY)]:
        n = max(int(round((lo - lines[-1]) / dy)), 1)
        lines += list(np.linspace(lines[-1], lo, n + 1)[1:])
        if hi > lo:
            lines += list(np.linspace(lo, hi, nd + 1)[1:])
    ys = np.array(lines)
    xs = dx * np.arange(ncol + 1)
    pts = np.array([[x, y] for y in ys for x in xs])
    idx = lambda i, j: j * (ncol + 1) + i
    tris = []
    for j in range(len(ys) - 1):
        for i in range(ncol):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tris += [[a, b, c], [a, c, d]] if (i + j) % 2 == 0 else [[a, b, d], [b, c, d]]
    tris = np.array(tris)
    boundary = {}
    for k, t in enumerate(tris):
        for e in range(3):
            p, r = pts[t[(e + 1) % 3]], pts[t[(e + 2) % 3]]
            if abs(p[1]) < 1e-9 and abs(r[1]) < 1e-9:
                boundary[(k, e)] = "outlet"
            elif (abs(p[1] - LY) < 1e-9 and abs(r[1] - LY) < 1e-9) or (abs(p[0] - r[0]) < 1e-9 and (abs(p[0]) < 1e-9 or abs(p[0] - xs[-1]) < 1e-9)):
                boundary[(k, e)] = "wall"
    return pts, tris, boundary, ys, xs[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dy", type=float)
    ap.add_argument("--q", type=float, default=0.6)
    ap.add_argument("--nd", type=int, default=2)
    ap.add_argument("--dx", type=float, default=None)
    ap.add_argument("--first-ditch", type=float, default=37.5)
    ap.add_argument("--bare", action="store_true")
    ap.add_argument("--max-hours", type=float, default=24.0)
    ap.add_argument("--tol", type=float, default=1.0e-4, help="outflow / inflow within this of 1 for six reports and the mean depth moving under 1e-3 mm a report")
    ap.add_argument("--out", type=Path, default=HERE / "results_sheet" / "ref" / "std.jsonl")
    args = ap.parse_args()
    import anuga
    q = 1e-3 * args.q
    ditches = np.zeros(0) if args.bare else np.arange(args.first_ditch, LY, 25.0)
    bed, _ = make_bed(ditches)
    dx = args.dx or min(args.dy, 2.0 / args.nd)
    pts, tris, boundary, ys, width = strip_mesh(args.dy, args.nd, dx, ditches)
    domain = anuga.Domain(pts.tolist(), tris.tolist(), boundary)
    v = domain.nodes[domain.triangles]
    e = np.stack([np.linalg.norm(v[:, (i + 1) % 3] - v[:, (i + 2) % 3], axis=1) for i in range(3)], axis=1)
    ang = np.degrees(np.arccos(np.clip((e[:, [1, 2, 0]] ** 2 + e[:, [2, 0, 1]] ** 2 - e ** 2) / (2 * e[:, [1, 2, 0]] * e[:, [2, 0, 1]]), -1, 1)))
    rows = np.diff(ys)
    print(f"==> strip {width:g} m wide, {len(domain):,} cells, rows {rows.min():.3f} to {rows.max():.3f} m deep, dx {dx:g} m; smallest angle {ang.min():.1f} deg, "
          f"{int((ang.min(axis=1) < 20).sum())} cells under 20 deg", flush=True)
    domain.set_store(False)
    domain.set_flow_algorithm("DE0")
    domain.set_compute_mode("legacy")
    domain.set_low_froude(1)
    domain.set_tangential_upwind(True)
    n, area, cen = len(domain), domain.areas, domain.centroid_coordinates
    stage, elev = domain.quantities["stage"], domain.quantities["elevation"]
    domain.set_quantity("elevation", bed(cen[:, 0], cen[:, 1]), location="centroids")
    domain.set_quantity("friction", MANNING, location="centroids")
    domain.set_quantity("stage", elev.centroid_values.copy(), location="centroids")
    outlet = anuga.Transmissive_n_momentum_zero_t_momentum_set_stage_boundary(domain, lambda t: -0.5)
    domain.set_boundary({"wall": anuga.Reflective_boundary(domain), "outlet": outlet})
    top = np.flatnonzero(cen[:, 1] > LY - TOP)
    anuga.Rate_operator(domain, rate=q * width / area[top].sum(), indices=top)
    w, z, ym = stage.centroid_values, elev.centroid_values, domain.quantities["ymomentum"].centroid_values
    mid = (cen[:, 1] > 100.0) & (cen[:, 1] < 300.0)
    assert abs(area[mid].sum() - 200.0 * width) < 1e-6, "the lines y = 100 and 300 are not mesh lines"
    b_prev, t_prev, steps, t0, hist, dhist = 0.0, 0.0, 0, time.time(), [], []
    for t in domain.evolve(yieldstep=300.0, finaltime=args.max_hours * 3600.0):
        steps += domain.number_of_steps
        b = float(domain.get_boundary_flux_integral())
        qout = -(b - b_prev) / (t - t_prev) / width if t > t_prev else 0.0
        b_prev, t_prev = b, t
        hist.append(qout / q)
        dhist.append(1000 * float(((w - z) * area)[mid].sum() / area[mid].sum()))
        if t % 3600.0 < 1e-9:
            print(f"   {t/3600:5.2f} h  outflow/inflow {hist[-1]:8.5f}  mean depth, mid plane {dhist[-1]:8.4f} mm  steps {steps}", flush=True)
        if len(hist) >= 7 and all(abs(r - 1.0) < args.tol for r in hist[-6:]) and abs(dhist[-1] - dhist[-7]) < 6e-3:
            break
    onground = mid & (z > SLOPE * cen[:, 1] - 0.1)
    sheet = 1000 * (w - z)[onground]
    rec = dict(dy=args.dy, nd=args.nd, dx=dx, q_Ls=args.q, bare=args.bare, first_ditch=args.first_ditch, ncell=int(n), min_angle=float(ang.min()), hours=t / 3600.0, out_over_in=hist[-1],
               mean_depth_mm=dhist[-1], moved_last_half_hour_mm=dhist[-1] - dhist[-min(7, len(dhist))], sheet_mm=[float(sheet.min()), float(np.average(sheet, weights=area[onground])), float(sheet.max())],
               mean_qy_Ls=-1000 * float(np.average(ym[mid], weights=area[mid])), steps=int(steps), wall_s=time.time() - t0, steady=bool(t < args.max_hours * 3600.0 - 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"==> std strip dy {args.dy:g} (ditch {args.nd} rows), q {args.q:g}{', bare' if args.bare else ''}: {'steady' if rec['steady'] else 'NOT steady'} after {t/3600:.2f} h; mean depth {dhist[-1]:.4f} mm "
          f"(moved {rec['moved_last_half_hour_mm']:+.4f} in the last half hour); sheet on the ground {sheet.min():.3f} / {rec['sheet_mm'][1]:.3f} / {sheet.max():.3f} mm (least / mean / most); "
          f"mean momentum {rec['mean_qy_Ls']:.4f} L/s/m; {steps:,} steps, {rec['wall_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
