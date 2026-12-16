"""b5dem_diag.py RUN [REF] [STEP] (2026-12-16): where a b5dem.py coarse run misses the reference's water, cell by cell.

For each coarse cell, on the 1 m pixels it owns:
  V_run, V_ref      the water each holds there (the run's downscaled surface, the reference's cells)
  w*                the level at which the run's own surface shape (w + alpha * rise) would hold V_ref
  level part        w_run - w*: the cell stands too low or too high for the reference's water, its shape aside
  shape             the reference's surface over the cell's wet pixels, fitted by a plane: its gradient g against the
                    cell's plane p gives alpha* = g.p / |p|^2 (the tilt that fits best), the misfit |g - alpha* p|
                    (a direction the cell's plane cannot take), and the rms of the reference's surface about its own
                    plane (what no plane can follow)
Totals: the missing water split by where it is, and the level part weighted by volume.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b5dem  # noqa: E402
import b5dem_score as sc  # noqa: E402
import downscale as ds  # noqa: E402


def diag(run, ref="ref", step=3, verbose=True):
    gx, gy, ins, t, lo, hi = sc.grid()
    px, py = gx[ins], gy[ins]
    bed, _ = b5dem.ground()
    z = bed(px, py)
    s = np.load(b5dem.OUT / run / f"state_{step}.npz")
    from matplotlib.tri import Triangulation
    own = np.asarray(Triangulation(s["nodes"][:, 0], s["nodes"][:, 1], s["tris"]).get_trifinder()(px, py))
    ok = own >= 0
    px, py, z, own = px[ok], py[ok], z[ok], own[ok]
    n = len(s["area"])
    r = ds.field(ref, step, px, py, root=b5dem.OUT)
    f = ds.field(run, step, px, py, root=b5dem.OUT)
    planar = "tilt_alpha" in s.files
    al = np.where(s["tilt_planar"], s["tilt_alpha"], 0.0) if planar else np.zeros(n)
    pl = s["plane"] if planar else np.zeros((n, 2))
    rise = pl[own, 0] * (px - s["cen"][own, 0]) + pl[own, 1] * (py - s["cen"][own, 1])
    shape = al[own] * rise - z                         # surface - w at each pixel is shape; depth = max(0, w + shape)
    w_run = s["level"]
    Vr = np.bincount(own, r["h"], n)
    Vf = np.bincount(own, f["h"], n)
    cnt = np.bincount(own, minlength=n)
    # w*: bisection per cell on V(w) = sum max(0, w + shape) = Vr
    lo_w = np.full(n, -1e3); hi_w = np.full(n, 1e3)
    zmin = np.full(n, np.inf); np.minimum.at(zmin, own, -shape)
    zmax = np.full(n, -np.inf); np.maximum.at(zmax, own, -shape)
    lo_w = np.where(np.isfinite(zmin), zmin, 0.0); hi_w = np.where(np.isfinite(zmax), zmax + Vr / np.maximum(cnt, 1) + 1.0, 1.0)
    for _ in range(50):
        mid = 0.5 * (lo_w + hi_w)
        v = np.bincount(own, np.maximum(0.0, mid[own] + shape), n)
        big = v > Vr
        hi_w = np.where(big, mid, hi_w); lo_w = np.where(big, lo_w, mid)
    wstar = 0.5 * (lo_w + hi_w)
    # the reference's surface over the cell's wet pixels, fitted by a plane
    wet = r["h"] > 0.01
    g = np.full((n, 2), np.nan); rms = np.full(n, np.nan); nw = np.bincount(own[wet], minlength=n)
    for c in np.flatnonzero(nw >= 10):
        m = wet & (own == c)
        A = np.c_[np.ones(m.sum()), px[m] - s["cen"][c, 0], py[m] - s["cen"][c, 1]]
        coef, *_ = np.linalg.lstsq(A, r["level"][m], rcond=None)
        g[c] = coef[1:]; rms[c] = np.sqrt(np.mean((A @ coef - r["level"][m]) ** 2))
    p2 = (pl ** 2).sum(1)
    astar = np.where(p2 > 0, (g * pl).sum(1) / np.where(p2 > 0, p2, 1), np.nan)
    mis = np.hypot(*(g - astar[:, None] * pl).T)
    dw = w_run - wstar
    cellw = Vr > 0.5
    D = Vf - Vr
    out = dict(Vr=Vr, Vf=Vf, wstar=wstar, dw=dw, astar=astar, alpha=al, mis=mis, rms=rms, cnt=cnt, g=g, plane=pl, cen=s["cen"])
    if verbose:
        tot = D[cellw].sum()
        print(f"{run} step {step}: water ref {Vr.sum():.0f} m3, run {Vf.sum():.0f} m3, missing {Vr.sum() - Vf.sum():.0f}; cells holding ref water {int(cellw.sum())}")
        wts = Vr[cellw]
        q = lambda a, w: np.round([np.average(a, weights=w)] + list(np.percentile(a, [10, 50, 90])), 3)
        print(f"  level part w_run - w*: ref-volume-weighted mean, 10/50/90% {q(dw[cellw], wts)} m")
        lowc = cellw & (dw < -0.05)
        print(f"  cells over 5 cm too low: {int(lowc.sum())}, holding {Vr[lowc].sum() / Vr[cellw].sum():.0%} of the ref's water and {-D[lowc].sum() / -tot:.0%} of the missing")
        fitc = cellw & np.isfinite(astar) if planar else cellw & np.isfinite(rms)
        if planar: print(f"  tilt: alpha used 10/50/90% {np.percentile(al[fitc], [10, 50, 90]).round(2)}; alpha* (fits the ref) {np.nanpercentile(astar[fitc], [10, 50, 90]).round(2)}")
        print(f"  ref surface over a cell: misfit to the cell's plane direction (m/m) 50/90% {np.nanpercentile(mis[fitc], [50, 90]).round(4)}; rms about its own plane 50/90% {np.nanpercentile(rms[fitc], [50, 90]).round(3)} m")
        # where the missing water is: by the cell's lowest-to-highest ground relief and by distance to the thalweg
        from scipy.spatial import cKDTree
        dth = cKDTree(t[:, :2]).query(s["cen"])[0]
        for nm, m in (("within 20 m of the thalweg", dth <= 20), ("20-40 m", (dth > 20) & (dth <= 40)), ("beyond 40 m", dth > 40)):
            mm = m & cellw
            print(f"  {nm:28s}: {int(mm.sum()):3d} cells, missing {-D[mm].sum():6.0f} m3 ({-D[mm].sum() / -tot:.0%}); level part mean {np.average(dw[mm], weights=Vr[mm]) if mm.any() else 0:+.3f} m")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    diag(a[0], a[1] if len(a) > 1 else "ref", int(a[2]) if len(a) > 2 else 3)
