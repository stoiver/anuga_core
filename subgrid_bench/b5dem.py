"""b5dem.py (2026-12-16): the Branch 5 creek of Towradgi on its own 1 m DEM, as a steady bench (the real-ground twin of
steep_valley.py --profile compound).

The reach runs down the 5 ha stream from just below the confluence at mark 40 (drainage distance 5,240 m) to 60 m above
the Collins St road (4,915 m; the road stands about 1 m over the creek and would hold a pool). It holds the 3 m drop at
(306155, 6194996) and its plunge pool. The domain is the stream's line buffered 70 m each side; walls along the sides and
at the top, a free outfall at the foot (stage held 2 m below the lowest ground there). The inflow enters the cells under
the first 15 m of the stream, within 12 m of it, in steps (default 5 / 15 / 35 m3/s, 1200 s each). No rain, no culverts.
Local coordinates: x - 306000, y - 6194700 (ORIGIN).

Ground: the 1 m DEM read bilinearly, Manning's n from the friction raster (nearest pixel, capped at 1 for the buildings as
the Towradgi runs); the same functions for every solver.

    python b5dem.py mesh                        # the meshes, their quality, the planes: results_b5dem/mesh_*.png
    python b5dem.py run std fine1 --name ref    # standard ANUGA on the 1 m2 mesh (unified, CPU)
    python b5dem.py run sub coarse --name sub   # one level a cell (legacy, edge fluxes saved)
    MIXED_ALPHA_CONNECT=1 python b5dem.py run planar coarse --name planar   # planar cells, 512 storage samples

Each run writes results_b5dem/NAME/{summary.json, series.npz, state_K.npz}; downscale.py draws them.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOW = HERE / "results_towradgi"
OUT = HERE / "results_b5dem"
ORIGIN = np.array([306000.0, 6194700.0])
D_TOP, D_FOOT = 5240.0, 4915.0                  # drainage distance of the reach's ends (m to the outlet)
HALF = 70.0                                     # half width of the corridor
MESHES = {"coarse": 250.0, "coarse2": 500.0, "fine1": 1.0, "fine2": 2.0}     # largest triangle area, m2
MESHES["coarse_ctrl"] = 250.0       # wider control detection (channel_controls): small riffles, constrictions, lips, rims
MESHES["coarse_xs"] = 250.0         # coarse_rim plus a straight cross-section line every XS_STEP m down the creek (a test)
XS_STEP = 20.0
MESHES["coarse_lip"] = 250.0        # coarse_rim plus an edge on each drop's lip (drop_lips)
MESHES["coarse_rim"] = 250.0        # coarse_crest plus the ridges that hold each sill's pool from the side (pool_rims)
MESHES["coarse_crest"] = 250.0      # coarse, with cell edges on the sill crests found by channel_sills()
MESHES["coarse_sills"] = 250.0      # coarse, with cell edges along the controls: the drop's lip and the two sills (b5dem_diag.py's profile)
SILLS = (72.0, 117.0, 236.0)        # distance down the smoothed thalweg, m


def rasters():
    R = np.load(TOW / "prep_rasters.npz")
    return R["z"].astype(float), np.minimum(R["n"].astype(float), 1.0), float(R["x0"]) - ORIGIN[0], float(R["ytop"]) - ORIGIN[1]


def ground():
    """bed(x, y), manning(x, y) in local coordinates."""
    from scipy.interpolate import RegularGridInterpolator
    zg, ng, x0, ytop = rasters()
    ys = ytop - (np.arange(zg.shape[0]) + 0.5); xs = x0 + (np.arange(zg.shape[1]) + 0.5)
    bi = RegularGridInterpolator((ys[::-1], xs), zg[::-1], bounds_error=False, fill_value=None)
    ni = RegularGridInterpolator((ys[::-1], xs), (1.0 / ng)[::-1], method="nearest", bounds_error=False, fill_value=None)
    bed = lambda x, y: bi(np.stack([np.ravel(y), np.ravel(x)], -1)).reshape(np.shape(x))
    man = lambda x, y: 1.0 / ni(np.stack([np.ravel(y), np.ravel(x)], -1)).reshape(np.shape(x))
    return bed, man


def thalweg():
    """The main stem of the 5 ha stream between the reach's ends, as a line every 5 m of drainage distance (local coords)."""
    zg, _, x0, ytop = rasters()
    strm = np.load(TOW / "fall_300_600_1500_3000_5_p.npz")["stream"]
    dist = np.load(TOW / "drain_cache.npz")["dist"].astype(float)
    r, c = np.nonzero(strm)
    x, y, d = x0 + c + 0.5, ytop - r - 0.5, dist[r, c]
    keep = (d >= D_FOOT - 10) & (d <= D_TOP + 10) & (np.hypot(x - 155.0, y - 296.0) < 400.0)
    # the southern tributary (x 0-80, y below 220) does not join inside the reach
    keep &= ~((x > -10) & (x < 80) & (y < 220))
    x, y, d = x[keep], y[keep], d[keep]
    bins = np.arange(D_FOOT, D_TOP + 5.0, 5.0)
    pts = []
    for a, b in zip(bins[::-1][1:], bins[::-1][:-1]):              # top to foot
        s = (d >= a) & (d < b)
        if s.any():
            pts.append([x[s].mean(), y[s].mean(), 0.5 * (a + b)])
    return np.array(pts)


def corridor():
    """The domain polygon (local coords) and its boundary tags: the foot's cap is the outlet."""
    from shapely.geometry import LineString, Polygon
    from shapely.ops import unary_union
    from scipy.ndimage import uniform_filter1d
    t = thalweg()
    sm = np.c_[uniform_filter1d(t[:, 0], 5, mode="nearest"), uniform_filter1d(t[:, 1], 5, mode="nearest")]   # 25 m running mean
    raw = LineString(sm)
    line = LineString([raw.interpolate(s).coords[0] for s in np.r_[np.arange(0.0, raw.length, 10.0), raw.length]])
    poly = line.buffer(HALF, cap_style="flat", join_style="round", quad_segs=4).simplify(2.0)
    poly = Polygon(poly.exterior).buffer(0)
    xy = np.asarray(poly.exterior.coords)[:-1]
    lc = np.asarray(line.coords)
    p_end, p_prev = lc[-1], lc[-2]                                   # the flat cap is square to the line's last segment
    tang = (p_end - p_prev) / np.linalg.norm(p_end - p_prev)
    on_cap = np.abs((xy - p_end) @ tang) < 0.5                       # the vertices on the foot's cap line
    m = len(xy)
    outlet = [i for i in range(m) if on_cap[i] and on_cap[(i + 1) % m]]
    tags = {"outlet": outlet, "wall": [i for i in range(m) if i not in outlet]}
    assert len(outlet) >= 1, "no outlet edge found"
    return xy.tolist(), tags, np.c_[np.asarray(line.coords), np.zeros(len(line.coords))]


def crest_coarsen(path, bed, spacing, drop=0.05, ds=0.5):
    """A crest line at the mesh's resolution (2026-12-17): from the 1 m crest path keep as few vertices as
    possible, segments up to `spacing` long, such that the ground along each straight segment never falls more
    than `drop` below the lowest ground of the path it replaces. An edge on the coarse line then stands on the
    crest, and the mesh has no small cells on the wiggles of a 1 m line."""
    from shapely.geometry import LineString
    path = np.asarray(path, float)
    sp = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    zp = bed(*path.T)
    keep, i = [0], 0
    while i < len(path) - 1:
        best = i + 1
        for j in range(i + 2, len(path)):
            if sp[j] - sp[i] > spacing:
                break
            seg = LineString([path[i], path[j]])
            q = np.array([seg.interpolate(t).coords[0] for t in np.arange(0.0, seg.length + 1e-9, ds)])
            if bed(*q.T).min() >= zp[i:j + 1].min() - drop:
                best = j
        keep.append(best)
        i = best
    return path[keep]


def channel_sills(rise=0.3, upstream=40.0, half=30.0, reach=8.0, spacing=None):
    """Sills across the creek, found from the DEM alone (2026-12-17). Along the smoothed thalweg, every 1 m, the
    lowest bed within 10 m across it; a sill is a point that is the highest of this bed within 7 m each way and
    stands `rise` above the lowest bed within `upstream` upstream (a pool behind it). A line square to the thalweg,
    `half` each way, is moved on to the crest by dtm_lines.snap_to_crest (1 m vertices) and then coarsened to the
    mesh's edge length (crest_coarsen; spacing, default 0.8 of an equilateral edge of the coarse cell area).
    Returns [(s, crest, rise, line)]."""
    if spacing is None:
        spacing = 0.8 * np.sqrt(4.0 * MESHES["coarse"] / np.sqrt(3.0))
    import dtm_lines
    from shapely.geometry import LineString
    bed, _ = ground()
    tt = corridor()[2][:, :2]
    s_ = np.r_[0.0, np.cumsum(np.hypot(*np.diff(tt, axis=0).T))]
    S = np.arange(0.0, s_[-1], 1.0)
    P = np.c_[np.interp(S, s_, tt[:, 0]), np.interp(S, s_, tt[:, 1])]
    T = np.gradient(P, axis=0); T /= np.hypot(*T.T)[:, None]
    N = np.c_[-T[:, 1], T[:, 0]]
    off = np.arange(-10.0, 10.5, 1.0)
    zl = np.array([bed(P[i, 0] + off * N[i, 0], P[i, 1] + off * N[i, 1]).min() for i in range(len(S))])
    x0, y0 = P.min(0) - 80.0
    nx, ny = (np.ptp(P, 0) + 160.0).astype(int)
    X, Y = np.meshgrid(x0 + np.arange(nx) + 0.5, y0 + np.arange(ny) + 0.5)
    Z = bed(X.ravel(), Y.ravel()).reshape(X.shape)
    out = []
    for i in range(len(S)):
        up = zl[max(0, i - int(upstream)):i + 1].min()
        if zl[i] - up >= rise and zl[i] == zl[max(0, i - 7):i + 8].max():
            seed = np.array([P[i] + o * N[i] for o in np.arange(-half, half + 0.1, 1.0)])
            ln = dtm_lines.snap_to_crest(Z, 1.0, (x0, y0), seed, reach=reach, window=1.0, smooth=5)[0]
            ln = np.array(LineString(ln).simplify(0.01).coords)          # drop repeated points only
            zon = bed(*ln.T)                                             # trim the ends that fall below the crest: not a sill
            ok = np.flatnonzero(zon >= zl[i] - 0.05)
            ln = ln[ok[0]:ok[-1] + 1]
            out.append((float(S[i]), float(zl[i]), float(zl[i] - up), crest_coarsen(ln, bed, spacing)))
    return out


def drop_lips(fall=1.0, within=6.0, half=20.0, spacing=None):
    """The lip of each drop in the creek (2026-12-17): along the smoothed thalweg, every 1 m, the lowest bed within
    10 m across it; a lip is the first point of a run where the bed falls `fall` or more within `within` m
    downstream. A straight line square to the thalweg there, `half` each way, coarsened (crest_coarsen) and cut to
    the corridor. Returns [(s, lip bed, line)]."""
    from shapely.geometry import LineString, Polygon
    if spacing is None:
        spacing = 0.8 * np.sqrt(4.0 * MESHES["coarse"] / np.sqrt(3.0))
    bed, _ = ground()
    P = Polygon(corridor()[0]).buffer(-15.0)               # end well inside: no small cells against the outline
    tt = corridor()[2][:, :2]
    s_ = np.r_[0.0, np.cumsum(np.hypot(*np.diff(tt, axis=0).T))]
    S = np.arange(0.0, s_[-1], 1.0)
    Pt = np.c_[np.interp(S, s_, tt[:, 0]), np.interp(S, s_, tt[:, 1])]
    T = np.gradient(Pt, axis=0); T /= np.hypot(*T.T)[:, None]
    N = np.c_[-T[:, 1], T[:, 0]]
    off = np.arange(-10.0, 10.5, 1.0)
    zl = np.array([bed(Pt[i, 0] + off * N[i, 0], Pt[i, 1] + off * N[i, 1]).min() for i in range(len(S))])
    w = int(within)
    steep = np.array([zl[i] - zl[min(i + w, len(S) - 1)] >= fall for i in range(len(S))])
    out = []
    for i in np.flatnonzero(steep & ~np.r_[False, steep[:-1]]):
        seed = np.array([Pt[i] + o * N[i] for o in np.arange(-half, half + 0.1, 1.0)])
        g = LineString(seed).intersection(P)
        if g.is_empty or g.geom_type != "LineString":
            continue
        L = np.array(g.coords)
        out.append((float(S[i]), float(zl[i]), L[[0, -1]]))      # straight: its two ends (the mesh splits it)
    return out


def pool_rims(sills=None, near=15.0, width=20.0, prominence=0.3, min_length=15.0, spacing=None, join=4.0):
    """Ridges that hold a sill's pool from the side (2026-12-17): crest_lines ridges within `near` of the sill's
    line whose lowest ground is no more than 5 cm below the sill's crest, so the pool cannot leave over them
    before it tops the sill. Coarsened like the sills (crest_coarsen). Returns a list of (n, 2) arrays."""
    from crest_lines import crest_lines
    from shapely.geometry import LineString, Point, Polygon
    sills = channel_sills() if sills is None else sills
    if spacing is None:
        spacing = 0.8 * np.sqrt(4.0 * MESHES["coarse"] / np.sqrt(3.0))
    bed, _ = ground()
    P = Polygon(corridor()[0])
    x0, y0, x1, y1 = np.floor(P.bounds)
    X, Y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    Z = bed(X.ravel(), Y.ravel()).reshape(X.shape)
    out = []
    for c in crest_lines(Z, 1.0, width=width, prominence=prominence, min_length=min_length, tol=1.0, origin=(x0, y0)):
        L = LineString(c)
        if not P.contains(L):
            continue
        path = np.array([L.interpolate(t).coords[0] for t in np.arange(0.0, L.length + 1e-9, 1.0)])
        zp = bed(*path.T)
        for _, crest, _, ln in sills:
            if LineString(ln).distance(L) > near:
                continue
            # the longest stretch of the ridge that stands on or above the sill's crest
            ok = np.r_[False, zp >= crest - 0.05, False].astype(int)
            st, en = np.flatnonzero(np.diff(ok) == 1), np.flatnonzero(np.diff(ok) == -1)
            if len(st) == 0:
                continue
            k = np.argmax(en - st)
            if en[k] - st[k] >= min_length:
                r = crest_coarsen(path[st[k]:en[k]], bed, spacing)
                # meet the sill line only at its vertices: split the rim where it comes within `join` of the line,
                # keep the pieces off it, and end each cut piece on the nearest sill vertex (no side-by-side lines)
                sv = np.asarray(ln)
                off_line = np.array([LineString(sv).distance(Point(p)) >= join for p in r])
                lab = np.cumsum(np.r_[True, off_line[1:] != off_line[:-1]])
                for g in np.unique(lab[off_line]):
                    idx = np.flatnonzero(lab == g)
                    piece = r[idx]
                    if idx[0] > 0:
                        piece = np.vstack([sv[np.argmin(np.hypot(*(sv - piece[0]).T))], piece])
                    if idx[-1] < len(r) - 1:
                        piece = np.vstack([piece, sv[np.argmin(np.hypot(*(sv - piece[-1]).T))]])
                    for end in (0, -1):                     # an end within `join` of a sill vertex goes on to it
                        dv = np.hypot(*(sv - piece[end]).T)
                        if dv.min() < join:
                            piece[end] = sv[np.argmin(dv)]
                    if len(piece) >= 2 and LineString(piece).length >= min_length:
                        out.append(piece)
                break
    return out


def channel_controls(rise=0.05, narrow=0.6, dh=1.0, half=60.0, step=0.5):
    """Wider control detection (2026-12-17), from the DEM alone, along the smoothed thalweg every 1 m:
      riffles        as channel_sills with a smaller rise (default 0.05 m): returned through channel_sills
      constrictions  the width of the section below (bed + dh), counting the ground connected to the thalweg,
                     is a local minimum within 7 m each way and less than `narrow` of the widest within 30 m
                     upstream, and the point is not in a pool (no bed more than 0.15 m above its own in the 40 m
                     downstream). A straight line across the section's width there.
    Returns (riffles, constrictions), the latter [(s, width, line)]."""
    from shapely.geometry import LineString, Polygon
    bed, _ = ground()
    Pg = Polygon(corridor()[0]).buffer(-10.0)
    tt = corridor()[2][:, :2]
    s_ = np.r_[0.0, np.cumsum(np.hypot(*np.diff(tt, axis=0).T))]
    S = np.arange(0.0, s_[-1], 1.0)
    P = np.c_[np.interp(S, s_, tt[:, 0]), np.interp(S, s_, tt[:, 1])]
    T = np.gradient(P, axis=0); T /= np.hypot(*T.T)[:, None]
    N = np.c_[-T[:, 1], T[:, 0]]
    zl = np.array([bed(P[i, 0] + np.arange(-10.0, 10.5) * N[i, 0], P[i, 1] + np.arange(-10.0, 10.5) * N[i, 1]).min() for i in range(len(S))])
    off = np.arange(-half, half + 1e-9, step)
    W, ends = np.zeros(len(S)), []
    for i in range(len(S)):
        z = bed(P[i, 0] + off * N[i, 0], P[i, 1] + off * N[i, 1])
        c = np.argmin(np.where(np.abs(off) <= 10.0, z, 1e9))
        wet = z < zl[i] + dh
        a_, b_ = c, c
        while a_ > 0 and wet[a_ - 1]: a_ -= 1
        while b_ < len(off) - 1 and wet[b_ + 1]: b_ += 1
        W[i] = (b_ - a_ + 1) * step
        ends.append((P[i] + off[a_] * N[i], P[i] + off[b_] * N[i]))
    out = []
    for i in range(len(S)):
        up = W[max(0, i - 30):i + 1].max()
        pool = zl[i] < zl[i:i + 41].max() - 0.15                  # higher bed downstream: a sill holds it
        if W[i] == W[max(0, i - 7):i + 8].min() and W[i] < narrow * up and not pool:
            if out and S[i] - out[-1][0] < 15.0:
                continue
            g = LineString(ends[i]).intersection(Pg)
            if g.geom_type == "LineString" and g.length > 4.0:
                out.append((float(S[i]), float(W[i]), np.array(g.coords)))
    return channel_sills(rise=rise), out


def crest_lines_of(mesh):
    """The sill and rim lines of a mesh (not the lips): the lines whose edges stand on a crest."""
    if mesh == "coarse_crest":
        return [ln for *_, ln in channel_sills()]
    if mesh == "coarse_ctrl":
        sl = channel_controls()[0]
        return [ln for *_, ln in sl] + list(pool_rims(sl))
    if mesh in ("coarse_rim", "coarse_lip"):
        sl = channel_sills()
        return [ln for *_, ln in sl] + list(pool_rims(sl))
    return []


def crest_raise(domain, rows, widths, lines, bed, r=1.5, ds=0.05, tol=0.5):
    """Set the crest heights of the sills explicitly (2026-12-17): on every edge that lies along one of `lines`
    (both ends and the midpoint within `tol`), each sub-face bed becomes the higher of itself and the crest there,
    the crest at a point being the highest ground within `r` either side of the edge, averaged over the sub-face.
    rows (3n, nsub) unsorted, in order along the edge (vertex i+1 to i+2); widths the sub-faces' shares of the
    edge (None: equal). Changed in place, the neighbour's row too (the same edge the other way). Returns the number
    of edges raised and the mean raise of their sub-faces."""
    from shapely.geometry import LineString, Point
    nodes, tris = domain.nodes, domain.triangles
    n, nsub = len(tris), rows.shape[1]
    Ls = [LineString(l) for l in lines]
    nb, ne = domain.neighbours.reshape(-1), domain.neighbour_edges.reshape(-1)
    a = nodes[tris[:, [1, 2, 0]]].reshape(-1, 2)
    b = nodes[tris[:, [2, 0, 1]]].reshape(-1, 2)
    off = np.arange(-r, r + 1e-9, 0.25)
    done, rise = 0, []
    for e in range(3 * n):
        if nb[e] >= 0 and nb[e] < e // 3:
            continue
        pts = (a[e], b[e], 0.5 * (a[e] + b[e]))
        if not any(all(L.distance(Point(p)) <= tol for p in pts) for L in Ls):
            continue
        d = b[e] - a[e]; Le = np.hypot(*d); t = d / Le; nrm = np.array([-t[1], t[0]])
        m = max(int(np.ceil(Le / ds)), nsub)
        sv = (np.arange(m) + 0.5) / m
        P = a[e] + sv[:, None] * d
        crest = np.max([bed(P[:, 0] + o * nrm[0], P[:, 1] + o * nrm[1]) for o in off], axis=0)
        w = np.full(nsub, 1.0 / nsub) if widths is None else widths[e]
        cuts = np.r_[0, np.round(np.cumsum(w) * m).astype(int)]
        new = rows[e].copy()
        for j in range(nsub):
            if cuts[j + 1] > cuts[j]:
                new[j] = max(new[j], crest[cuts[j]:cuts[j + 1]].mean())
        rise.append((new - rows[e]).mean())
        rows[e] = new
        if nb[e] >= 0:
            o = 3 * nb[e] + ne[e]
            rows[o] = np.maximum(rows[o], new[::-1])
        done += 1
    return done, (float(np.mean(rise)) if rise else 0.0)


def build(mesh):
    import anuga
    poly, tags, _ = corridor()
    g = anuga.Geo_reference(56, 0.0, 0.0)                # keep the local frame (the default moves the origin to the polygon's corner)
    brk = None
    if mesh == "coarse_sills":                          # a line square to the thalweg across each control, 60 m each way
        tt = corridor()[2][:, :2]
        s_ = np.r_[0.0, np.cumsum(np.hypot(*np.diff(tt, axis=0).T))]
        brk = []
        for sv in SILLS:
            p = np.array([np.interp(sv, s_, tt[:, 0]), np.interp(sv, s_, tt[:, 1])])
            j = min(np.searchsorted(s_, sv), len(tt) - 1)
            tg = tt[j] - tt[j - 1]; tg /= np.hypot(*tg); nn = np.array([-tg[1], tg[0]])
            brk.append([list(p - 60.0 * nn), list(p + 60.0 * nn)])
    if mesh == "coarse_crest":
        brk = [ln.tolist() for *_, ln in channel_sills()]
    if mesh == "coarse_rim":
        sl = channel_sills()
        lines = [ln.tolist() for *_, ln in sl] + [r.tolist() for r in pool_rims(sl)]
        brk = anuga.clean_breaklines(lines, bounding_polygon=poly, gap=8.0, minimum_length=10.0)[0]
    if mesh == "coarse_ctrl":
        sl, cons = channel_controls()
        lines = [ln.tolist() for *_, ln in sl] + [r.tolist() for r in pool_rims(sl)] + [ln.tolist() for *_, ln in drop_lips()] \
            + [ln.tolist() for *_, ln in cons]
        brk = anuga.clean_breaklines(lines, bounding_polygon=poly, gap=8.0, minimum_length=10.0)[0]
    if mesh == "coarse_xs":
        from shapely.geometry import LineString, Polygon
        sl = channel_sills()
        crest = [ln.tolist() for *_, ln in sl] + [r.tolist() for r in pool_rims(sl)]
        tt = corridor()[2][:, :2]
        s_ = np.r_[0.0, np.cumsum(np.hypot(*np.diff(tt, axis=0).T))]
        P = Polygon(poly).buffer(-10.0)
        xs = []
        for sv in np.arange(XS_STEP, s_[-1] - 10.0, XS_STEP):
            p = np.array([np.interp(sv, s_, tt[:, 0]), np.interp(sv, s_, tt[:, 1])])
            j = min(max(np.searchsorted(s_, sv), 1), len(tt) - 1)
            tg = tt[j] - tt[j - 1]; tg /= np.hypot(*tg); nn = np.array([-tg[1], tg[0]])
            gx = LineString([p - 80.0 * nn, p + 80.0 * nn]).intersection(P)
            if gx.geom_type == "LineString" and min(LineString(c).distance(gx) for c in crest) > 10.0:
                xs.append([list(c) for c in gx.coords])
        brk = anuga.clean_breaklines(crest + xs, bounding_polygon=poly, gap=8.0, minimum_length=10.0)[0]
    if mesh == "coarse_lip":
        sl = channel_sills()
        lines = [ln.tolist() for *_, ln in sl] + [r.tolist() for r in pool_rims(sl)] + [ln.tolist() for *_, ln in drop_lips()]
        brk = anuga.clean_breaklines(lines, bounding_polygon=poly, gap=8.0, minimum_length=10.0)[0]
    d = anuga.create_domain_from_regions(poly, tags, maximum_triangle_area=MESHES[mesh], poly_geo_reference=g, mesh_geo_reference=g,
                                         breaklines=brk)
    assert abs(d.geo_reference.get_xllcorner()) + abs(d.geo_reference.get_yllcorner()) == 0.0
    return d


def quality(domain):
    V = domain.get_vertex_coordinates().reshape(-1, 3, 2)
    ang = []
    for i in range(3):
        a, b, c = V[:, i], V[:, (i + 1) % 3], V[:, (i + 2) % 3]
        u, v = b - a, c - a
        ang.append(np.degrees(np.arccos(np.clip((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1))))
    mn = np.min(ang, axis=0)
    return dict(cells=len(domain), smallest_angle=float(mn.min()), under_20=int((mn < 20).sum()), under_28=int((mn < 27.9).sum()),
                area_min=float(domain.areas.min()), area_max=float(domain.areas.max()), area_median=float(np.median(domain.areas)))


def stream_planes(cen, nodes, tris, bed):
    """tow_planar_timing.py's planes: a cell within 60 m of the 5 ha stream takes a plane falling down that stream only
    (its slope over +-30 m of drainage distance, its direction from the drainage distance); other cells the plane fitted to
    their ground. Returns plane_c, plane (n, 2), near (n,), slope (n,)."""
    from scipy.ndimage import distance_transform_edt, uniform_filter
    from scipy.spatial import cKDTree
    import mixed_cells
    zg, _, x0, ytop = rasters()
    strm = np.load(TOW / "fall_300_600_1500_3000_5_p.npz")["stream"]
    dist = np.load(TOW / "drain_cache.npz")["dist"].astype(float)
    dsm = uniform_filter(np.where(np.isfinite(dist), dist, 0.0), 5)
    gy_, gx_ = np.gradient(dsm)
    d_, (iy, ix) = distance_transform_edt(~strm, return_indices=True)
    rc = np.clip((ytop - cen[:, 1]).astype(int), 0, zg.shape[0] - 1); cc = np.clip((cen[:, 0] - x0).astype(int), 0, zg.shape[1] - 1)
    near = d_[rc, cc] <= 60.0
    sr, sc = iy[rc, cc], ix[rc, cc]
    sp = np.argwhere(strm); tr = cKDTree(sp)
    n = len(cen)
    slope = np.zeros(n)
    for k in np.flatnonzero(near):
        j = tr.query_ball_point([sr[k], sc[k]], 30.0); q = sp[j]
        dd = dist[q[:, 0], q[:, 1]]; ok = np.abs(dd - dist[sr[k], sc[k]]) < 45.0
        if ok.sum() >= 5:
            slope[k] = np.polyfit(dd[ok], zg[q[ok, 0], q[ok, 1]], 1)[0]
    slope = np.clip(slope, 0.0, 0.3)
    up = np.c_[gx_[sr, sc], -gy_[sr, sc]]
    up = up / np.maximum(np.hypot(*up.T), 1e-12)[:, None]
    plane_c, plane_fit = mixed_cells.fit_planes(nodes, tris, bed)
    plane = np.where(near[:, None], slope[:, None] * up, plane_fit)
    return plane_c, plane, near, slope


def cmd_mesh(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    OUT.mkdir(exist_ok=True)
    bed, man = ground()
    poly, tags, t = corridor()
    poly = np.array(poly)
    zg, ng, x0, ytop = rasters()
    print(f"==> reach: {len(t)} thalweg points, {np.hypot(*np.diff(t[:, :2], axis=0).T).sum():.0f} m along the stream; ground {bed(t[0, 0], t[0, 1]):.2f} to {bed(t[-1, 0], t[-1, 1]):.2f} m; "
          f"outlet edges {tags['outlet']}; corridor {len(poly)} vertices")
    rep = {}
    for mesh in args.meshes:
        d = build(mesh)
        q = quality(d); rep[mesh] = q
        print(f"==> {mesh}: {q}")
        if mesh.startswith("coarse"):
            cen, nodes, tris = d.centroid_coordinates, d.nodes, d.triangles
            plane_c, plane, near, slope = stream_planes(cen, nodes, tris, bed)
            sl = np.hypot(*plane.T)
            print(f"    planes: {int(near.sum())} of {len(cen)} cells down the stream (slope 10/50/90% {np.percentile(slope[near], [10, 50, 90]).round(3) if near.any() else '-'}), "
                  f"{int((~near).sum())} fitted (slope 10/50/90% {np.percentile(sl[~near], [10, 50, 90]).round(3) if (~near).any() else '-'}); stream cells with slope 0: {int((near & (slope <= 0)).sum())}")
            fig, ax = plt.subplots(figsize=(11, 10))
            ext = (x0, x0 + zg.shape[1], ytop - zg.shape[0], ytop)
            lo, hi = poly.min(0) - 20, poly.max(0) + 20
            r0, r1 = int(ytop - hi[1]), int(ytop - lo[1]); c0, c1 = int(lo[0] - x0), int(hi[0] - x0)
            sub = zg[r0:r1, c0:c1]
            ax.imshow(LightSource(315, 45).shade(sub, plt.cm.terrain, vert_exag=2, blend_mode="soft"), extent=(lo[0], hi[0], lo[1], hi[1]))
            ax.triplot(nodes[:, 0], nodes[:, 1], tris, lw=0.5, color="k")
            ax.plot(*np.r_[poly, poly[:1]].T, "r", lw=1.5)
            ax.plot(t[:, 0], t[:, 1], "m", lw=1)
            qv = ax.quiver(cen[:, 0], cen[:, 1], -plane[:, 0], -plane[:, 1], np.where(near, 1.0, 0.0), cmap="coolwarm", scale=1.5, width=0.003)
            ax.set_title(f"{mesh}: {len(cen)} cells, smallest angle {q['smallest_angle']:.1f}°, area {q['area_min']:.0f}-{q['area_max']:.0f} m²; arrows: downhill along each cell's plane (red: stream planes)")
            ax.set_aspect("equal")
            fig.tight_layout(); fig.savefig(OUT / f"mesh_{mesh}.png", dpi=80); plt.close(fig)
            print(f"    wrote {OUT / f'mesh_{mesh}.png'}")
    (OUT / "meshes.json").write_text(json.dumps(rep, indent=1))


def cmd_run(args):
    import anuga
    from matplotlib.tri import Triangulation
    name = args.name or f"{args.solver}_{args.mesh}"
    outdir = OUT / name
    outdir.mkdir(parents=True, exist_ok=True)
    bed, man0 = ground()
    man = (lambda xx, yy: args.nscale * man0(xx, yy)) if args.nscale != 1.0 else man0    # a check: the coarse cells' roughness scaled
    domain = build(args.mesh)
    rep = quality(domain)
    assert rep["under_20"] == 0, "sliver cells: look at the mesh first"
    domain.set_name(name); domain.set_store(False); domain.set_flow_algorithm("DE0")
    mode = args.mode or ("unified" if args.solver == "std" else "legacy")
    n, area, cen, nodes, tris = len(domain), domain.areas, domain.centroid_coordinates, domain.nodes, domain.triangles
    x, y = cen.T
    _, _, t = corridor()
    # boundaries before set_compute_mode (the settings reach the device then; 2026-12-15)
    cp, ctags, _ = corridor(); cp = np.asarray(cp)
    zfoot = np.inf
    for i in ctags["outlet"]:                            # the lowest ground along the outlet edges (not their end vertices, up the sides)
        a_, b_ = cp[i], cp[(i + 1) % len(cp)]
        s_ = np.linspace(0.0, 1.0, int(np.hypot(*(b_ - a_)) / 0.5) + 2)[:, None]
        q_ = a_ + s_ * (b_ - a_)
        zfoot = min(zfoot, float(bed(q_[:, 0], q_[:, 1]).min()))
    if args.outlet == "normal":                          # uniform flow at the edge's depth on the creek's slope near the foot
        outlet = anuga.Normal_depth_boundary(domain, slope=args.outlet_slope)
    else:                                                # free outfall: the stage outside 2 m below the lowest ground
        outlet = anuga.Transmissive_n_momentum_zero_t_momentum_set_stage_boundary(domain, lambda tt: zfoot - 2.0)
    domain.set_boundary({"wall": anuga.Reflective_boundary(domain), "outlet": outlet})
    domain.set_low_froude(1)
    domain.set_tangential_upwind(True)
    domain.set_compute_mode(mode)
    Qn = domain.quantities
    finder = Triangulation(nodes[:, 0], nodes[:, 1], tris).get_trifinder()
    # inflow footprint on the ground: the first 15 m of the stream, within 12 m of it (points 0.5 m apart)
    p0, p1 = t[0, :2], t[3, :2]
    tg = (p1 - p0) / np.linalg.norm(p1 - p0); nr = np.array([-tg[1], tg[0]])
    ss, rr = np.meshgrid(np.arange(0.25, 15.0, 0.5), np.arange(-12.0, 12.0, 0.5))
    fp = p0 + ss.ravel()[:, None] * tg + rr.ravel()[:, None] * nr
    top = np.unique(np.asarray(finder(fp[:, 0], fp[:, 1]))); top = top[top >= 0]
    atop = float(area[top].sum())
    nstep = len(args.q)
    qfun = lambda tt: args.q[min(int(tt // args.hold), nstep - 1)]
    anuga.Rate_operator(domain, rate=lambda tt: qfun(tt) / atop, indices=top)
    info = dict(inflow_cells=int(len(top)), inflow_area=atop, zfoot=zfoot)
    vt, tables, plane, mix = False, None, None, None
    t0 = time.time()
    if args.solver == "std":
        domain.set_quantity("elevation", bed(x, y), location="centroids")
        domain.set_quantity("friction", man(x, y), location="centroids")
        domain.set_quantity("stage", Qn["elevation"].centroid_values.copy(), location="centroids")
    else:
        from subgrid_tables import SubgridTables, Subgrid_storage_operator, edge_subface_beds
        domain.set_betas(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        domain.set_quantity("friction", man(x, y), location="centroids")
        if args.solver == "sub":
            from ditch_plane import cell_samples
            zsub, nsub = cell_samples(nodes, tris, bed, man, args.samples)
            tables = SubgridTables(zsub, area, nsub)
            ez, ein = edge_subface_beds(domain, tables, 16, bed, ds=0.1, manning=man, sort=args.crest_raise <= 0.0)
            if args.crest_raise > 0.0:
                ne_, rr = crest_raise(domain, ez, None, crest_lines_of(args.mesh), bed, r=args.crest_raise)
                order = np.argsort(ez, axis=1)
                ez = np.ascontiguousarray(np.take_along_axis(ez, order, axis=1))
                ein = np.ascontiguousarray(np.take_along_axis(ein, order, axis=1))
                info.update(crest_edges=ne_, crest_rise=rr)
                print(f"==> crest heights set on {ne_} edges (sub-faces raised {rr:.3f} m on average)", flush=True)
        else:
            import mixed_cells
            from valley_mixed import identity_tensor
            mixed_cells.TILT_OVER = int(os.environ.get("TILT_OVER", "16"))
            plane_c, plane, near, slope = stream_planes(cen, nodes, tris, bed)
            info.update(stream_planes=int(near.sum()), tilt_over=mixed_cells.TILT_OVER, plane_rule=args.plane_rule)
            pl = np.ones(n, bool)
            if args.plane_rule == "fit":                # every cell's plane fitted to its own ground
                plane_c, plane = mixed_cells.fit_planes(nodes, tris, bed)
            elif args.plane_rule == "creek":            # stream planes' slopes, their direction down the creek line (2026-12-17)
                from scipy.spatial import cKDTree
                tt = corridor()[2][:, :2]
                s_ = np.r_[0.0, np.cumsum(np.hypot(*np.diff(tt, axis=0).T))]
                S = np.arange(0.0, s_[-1] + 0.5, 1.0)
                L = np.c_[np.interp(S, s_, tt[:, 0]), np.interp(S, s_, tt[:, 1])]
                tg = np.array([L[min(i + 10, len(S) - 1)] - L[max(i - 10, 0)] for i in range(len(S))])   # over +-10 m
                tg /= np.hypot(*tg.T)[:, None]
                dl, j = cKDTree(L).query(cen)
                mag = np.hypot(*plane.T)
                if args.creek_slope > 0.0:                # the slope from the creek's own bed over +-creek_slope m
                    nr = np.c_[-tg[:, 1], tg[:, 0]]
                    zl = np.array([bed(L[i, 0] + np.arange(-5.0, 5.5) * nr[i, 0], L[i, 1] + np.arange(-5.0, 5.5) * nr[i, 1]).min()
                                   for i in range(len(S))])
                    R_ = int(args.creek_slope)
                    sl_ = np.array([-np.polyfit(S[max(i - R_, 0):i + R_ + 1], zl[max(i - R_, 0):i + R_ + 1], 1)[0] for i in range(len(S))])
                    mag = np.where(near & (dl <= args.creek_within), np.clip(sl_[j], 0.0, 0.3), mag)
                old = plane.copy()
                on = near & (dl <= args.creek_within)
                plane = np.where(on[:, None], -mag[:, None] * tg[j], plane)       # plane is the rise: up the creek
                turned = on & (mag > 0) & ((old * plane).sum(axis=1) < np.cos(np.radians(30.0)) * mag ** 2)
                info.update(creek_turned=int(turned.sum()))
                print(f"==> creek: {int(turned.sum())} of {int(on.sum())} stream planes within {args.creek_within:g} m turned more than 30 degrees", flush=True)
            elif args.plane_rule == "bends":            # one level where the creek turns more than 30 degrees within +-20 m
                from scipy.spatial import cKDTree
                tt = corridor()[2][:, :2]
                hd = np.arctan2(*np.gradient(tt, axis=0)[:, ::-1].T)
                s_ = np.r_[0.0, np.cumsum(np.hypot(*np.diff(tt, axis=0).T))]
                turn = np.array([np.ptp(np.unwrap(hd[np.abs(s_ - s_[i]) <= 20.0])) for i in range(len(tt))])
                j = cKDTree(tt).query(cen)[1]
                pl = ~(near & (np.degrees(turn[j]) > 30.0))
                plane = np.where(pl[:, None], plane, 0.0)
                info.update(bend_cells=int((~pl).sum()))
                print(f"==> bends: {int((~pl).sum())} cells on bends kept one level", flush=True)
            zsub, nsub = mixed_cells.planar_samples(nodes, tris, bed, man, args.samples, plane)
            tables = SubgridTables(zsub, area, nsub)
            ez, ein, ew = mixed_cells.edge_rows_breaks(domain, tables, bed, man, 16, clamp=~pl)
            if args.crest_raise > 0.0:
                ne_, rr = crest_raise(domain, ez, ew, crest_lines_of(args.mesh), bed, r=args.crest_raise)
                info.update(crest_edges=ne_, crest_rise=rr)
                print(f"==> crest heights set on {ne_} edges (sub-faces raised {rr:.3f} m on average)", flush=True)
            tables.tlev, tables.tR = identity_tensor(tables)
            tables = mixed_cells.tilt_tables(tables, nodes, tris, bed, man, plane, args.samples, planar=pl)
            tables.alpha[:] = 0.0
            if args.fixed_alpha is not None:
                tables.fixed = args.fixed_alpha
            vt = True
        op = Subgrid_storage_operator(domain, tables, cap_min_fraction=0.0, cfl=0.5, conveyance_friction=True, edge_z=ez,
                                      cap_exponent=0.0, drain_limiter=True, edge_invn=ein, tensor=False, tensor_form="flow")
        op.set_initial_level(tables.zmin)
        if args.solver == "planar":
            mix = mixed_cells.Mixed_cells(domain, op, np.zeros(n, bool), plane, planar=pl, plane_c=plane_c, split=None,
                                          tensor_full=True, widths=ew, friction_form="paths", vtilt=True)
    info.update(setup_s=time.time() - t0)
    w, z, xm, ym = (Qn[k].centroid_values for k in ("stage", "elevation", "xmomentum", "ymomentum"))
    times, vols, bflux, dts = [], [], [], []
    wall0 = time.time()
    steady = []
    nsteps = 0
    for tt in domain.evolve(yieldstep=args.yieldstep, finaltime=args.hold * nstep):
        nsteps += domain.number_of_steps                 # the steps since the last yield
        vol = float((area * (w - z)).sum())
        times.append(tt); vols.append(vol); bflux.append(float(domain.get_boundary_flux_integral())); dts.append(domain.timestep)
        k = int(round(tt / args.hold))
        if tt > 0 and abs(tt - k * args.hold) < 1e-6:
            # outflow / inflow over the last 60 s of the hold, from the volume's change
            j = max(0, len(times) - 1 - int(60.0 / args.yieldstep))
            dv = (vols[-1] - vols[j]) / (times[-1] - times[j])
            steady.append(float(1.0 - dv / args.q[k - 1]))
            extra = {}
            if args.solver != "std" and getattr(domain, "_subgrid_slot_flux", None) is not None:
                extra.update(slot_flux=domain._subgrid_slot_flux.copy())
            if vt:
                extra.update(tilt_w=tables.w.copy(), tilt_alpha=tables.alpha.copy(), tilt_planar=tables.planar.copy(), plane=plane.copy())
            np.savez(outdir / f"state_{k}.npz", nodes=nodes, tris=tris, area=area, cen=cen, level=w, bed=z, xmom=xm, ymom=ym,
                     friction=Qn["friction"].centroid_values, **extra)
            print(f"   {tt:6.0f} s  hold {k} (Q {args.q[k - 1]:g}): outflow/inflow {steady[-1]:.4f}; volume {vol:.1f} m3; dt {domain.timestep:.4f} s; wall {time.time() - wall0:.0f} s", flush=True)
    np.savez(outdir / "series.npz", times=np.array(times), vols=np.array(vols), bflux=np.array(bflux), dts=np.array(dts))
    summary = dict(name=name, bench="b5dem", args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, mesh=rep, mode=mode,
                   q=list(args.q), steady=steady, steps=int(nsteps), wall_s=time.time() - wall0, origin=ORIGIN.tolist(), **info)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"==> {name}: done, {summary['steps']:,} steps, {summary['wall_s']:.0f} s", flush=True)


def main():
    sys.path.insert(0, str(HERE))
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("mesh"); m.add_argument("meshes", nargs="*", default=["coarse", "coarse2", "fine2", "fine1"])
    r = sp.add_parser("run")
    r.add_argument("solver", choices=["std", "sub", "planar"]); r.add_argument("mesh", choices=list(MESHES))
    r.add_argument("--q", type=float, nargs="+", default=[5.0, 15.0, 35.0]); r.add_argument("--hold", type=float, default=1200.0)
    r.add_argument("--yieldstep", type=float, default=10.0); r.add_argument("--samples", type=int, default=32)
    r.add_argument("--mode", default=None); r.add_argument("--name", default=None)
    r.add_argument("--plane-rule", choices=["stream", "fit", "bends", "creek"], default="stream", help="planar: stream planes within 60 m of the 5 ha stream (default), "
                   "every cell's plane fitted to its ground, or stream planes with the cells on bends one level")
    r.add_argument("--creek-within", type=float, default=30.0, help="plane rule creek: only cells this close to the creek line")
    r.add_argument("--creek-slope", type=float, default=0.0, help="plane rule creek: the planes' slope from the creek bed over "
                   "+- this many m (0: the stream planes' slope)")
    r.add_argument("--crest-raise", type=float, default=0.0, help="set the sills' crest heights explicitly: sub-faces of the "
                   "edges on sill and rim lines raised to the highest ground within this many m across (0: off)")
    r.add_argument("--outlet", choices=["free", "normal"], default="free", help="outlet boundary: free outfall (default) or "
                   "Normal_depth_boundary on --outlet-slope")
    r.add_argument("--outlet-slope", type=float, default=0.035, help="slope of the normal-depth outlet (the bed falls ~0.035 "
                   "over the last 30 m of the creek)")
    r.add_argument("--nscale", type=float, default=1.0, help="Manning's n times this (a check on the losses the coarse cells miss)")
    r.add_argument("--fixed-alpha", type=float, default=None, help="planar: hold alpha at this value (a check on the tilt rule)")
    args = ap.parse_args()
    (cmd_mesh if args.cmd == "mesh" else cmd_run)(args)


if __name__ == "__main__":
    main()
