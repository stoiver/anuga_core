"""stream_controls.py (2026-12-17): the flow controls along a catchment's streams, from the DEM alone, as cell-edge lines.

The Branch 5 bench (b5dem.py) found that a coarse subgrid or planar cell needs an edge on each control that holds
a pool: the crest of a sill across the creek, the ridges that hold the pool from the side (rims), and the lip at
the top of a drop. There the creek was one hand-traced thalweg. Here the same rules run along every stream of a
stream raster, so they can be used on a whole catchment:

  trace_streams    the stream pixels, linked downstream by the drainage parent raster, cut at junctions into
                   polylines (heads and junctions start one), smoothed
  sills            along a polyline every 1 m, the lowest bed within 10 m across; a sill is the highest of this
                   bed within 7 m each way and stands `rise` above the lowest within `upstream` m upstream. A line
                   square to the stream is moved on to the crest (dtm_lines.snap_to_crest), its ends trimmed where
                   the ground falls below the crest, coarsened to the mesh's edge length (crest_coarsen)
  lips             the first point of a run where that bed falls `fall` within `within` m: a straight line across
  rims             crest_lines ridges within `near` of a sill line that stand at or above the sill's crest (the
                   longest such stretch), coarsened, split where they come within `join` of the sill line; of two side by side the higher is kept
  max_slope        sills and lips only where the bed's fitted slope over +-50 m (above a lip: the 50 m above it) is under this (default 0.06): on a
                   steep stream every metre falls like a drop and step-pools pass for sills
  controls         all three for every stream polyline, with the line ends cut to a region polygon

Coordinates are those of bed(x, y); the rasters are given with their top-left corner (x0, ytop) in that frame and
1 m pixels. No mesh is built and nothing is written here.
"""
import numpy as np


def crest_coarsen(path, bed, spacing, drop=0.05, ds=0.5):
    """A crest line at the mesh's resolution: from a 1 m crest path keep as few vertices as possible, segments up to
    `spacing` long, such that the ground along each straight segment never falls more than `drop` below the lowest
    ground of the path it replaces (as b5dem.crest_coarsen)."""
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


def trace_streams(stream, par, x0, ytop, min_length=60.0, smooth=11):
    """Stream polylines from a stream mask (ny, nx) and the drainage parent raster (flat index of each pixel's
    downstream pixel, negative at an outlet). A polyline starts at a head (no stream pixel drains into it) or just
    below a junction (two or more do) and runs downstream to the next junction or outlet, which it includes.
    Pixel centres in the bed frame; a running mean over `smooth` pixels; polylines shorter than `min_length` m
    are dropped. Returns a list of (n, 2) arrays ordered downstream."""
    from scipy.ndimage import uniform_filter1d
    ny, nx = stream.shape
    idx = np.flatnonzero(stream.ravel())
    p = par.ravel()[idx]
    on = np.zeros(ny * nx, bool); on[idx] = True
    down = np.where((p >= 0) & on[np.clip(p, 0, None)], p, -1)
    nup = np.zeros(ny * nx, int)
    np.add.at(nup, down[down >= 0], 1)
    nxt = np.full(ny * nx, -1); nxt[idx] = down
    starts = np.r_[idx[nup[idx] == 0], idx[nup[idx] >= 2]]     # heads, and each junction pixel starts the reach below it
    out = []
    for s0 in starts:
        chain = [s0]
        c = nxt[s0]
        while c >= 0:
            chain.append(c)
            if nup[c] >= 2:
                break
            c = nxt[c]
        r, cc = np.divmod(np.asarray(chain), nx)
        xy = np.c_[x0 + cc + 0.5, ytop - r - 0.5]
        if len(xy) >= 3:
            k = min(smooth, len(xy) - (1 - len(xy) % 2))
            if k >= 3:
                xy = np.c_[uniform_filter1d(xy[:, 0], k, mode="nearest"), uniform_filter1d(xy[:, 1], k, mode="nearest")]
        if np.hypot(*np.diff(xy, axis=0).T).sum() >= min_length:
            out.append(xy)
    return out


def _sections(path, bed, across=10.0):
    """Every 1 m along a polyline: the points, their unit normals and the lowest bed within `across` m across."""
    s_ = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    S = np.arange(0.0, s_[-1], 1.0)
    P = np.c_[np.interp(S, s_, path[:, 0]), np.interp(S, s_, path[:, 1])]
    T = np.gradient(P, axis=0); T /= np.maximum(np.hypot(*T.T), 1e-12)[:, None]
    N = np.c_[-T[:, 1], T[:, 0]]
    off = np.arange(-across, across + 0.5, 1.0)
    zl = bed(P[:, 0, None] + off[None, :] * N[:, 0, None], P[:, 1, None] + off[None, :] * N[:, 1, None]).min(axis=1)
    return S, P, N, zl


def _reach_slope(S, zl, i, half=50.0, above=False):
    """The bed's fall per metre over +-half m around section i (a least-squares line through the lowest bed), or
    over the `half` m above it (above=True: a lip, whose own drop would count otherwise)."""
    m = ((S >= S[i] - half) & (S <= S[i])) if above else (np.abs(S - S[i]) <= half)
    return -np.polyfit(S[m], zl[m], 1)[0] if m.sum() >= 5 else 0.0


def _window(bed, c, half):
    x0, y0 = np.floor(np.asarray(c) - half)
    n = int(2 * half)
    X, Y = np.meshgrid(x0 + np.arange(n) + 0.5, y0 + np.arange(n) + 0.5)
    return bed(X.ravel(), Y.ravel()).reshape(X.shape), (x0, y0)


def sills(path, bed, spacing, rise=0.3, upstream=40.0, half=30.0, reach=8.0, gap=15.0, max_slope=0.06):
    """Sills across one stream polyline (as b5dem.channel_sills). Returns [(s, crest, rise, line)]."""
    import dtm_lines
    from shapely.geometry import LineString
    S, P, N, zl = _sections(np.asarray(path, float), bed)
    out = []
    last = -np.inf
    for i in range(len(S)):
        up = zl[max(0, i - int(upstream)):i + 1].min()
        # the highest within 7 m each way, the first point of a flat top, at least `gap` m below the last sill
        if zl[i] - up >= rise and zl[i] == zl[max(0, i - 7):i + 8].max() and (i == 0 or zl[i] > zl[i - 1]) and S[i] - last >= gap \
                and _reach_slope(S, zl, i) < max_slope:
            last = S[i]
            Z, org = _window(bed, P[i], half + reach + 20.0)
            seed = np.array([P[i] + o * N[i] for o in np.arange(-half, half + 0.1, 1.0)])
            ln = dtm_lines.snap_to_crest(Z, 1.0, org, seed, reach=reach, window=1.0, smooth=5)[0]
            ln = np.array(LineString(ln).simplify(0.01).coords)
            ok = np.flatnonzero(bed(*ln.T) >= zl[i] - 0.05)
            if len(ok) < 2:
                continue
            ln = ln[ok[0]:ok[-1] + 1]
            out.append((float(S[i]), float(zl[i]), float(zl[i] - up), crest_coarsen(ln, bed, spacing)))
    return out


def lips(path, bed, fall=1.0, within=6.0, half=20.0, max_slope=0.06):
    """The lip of each drop along one stream polyline (as b5dem.drop_lips, before the cut to a region).
    Returns [(s, lip bed, line)], each line straight (two points)."""
    S, P, N, zl = _sections(np.asarray(path, float), bed)
    w = int(within)
    steep = np.array([zl[i] - zl[min(i + w, len(S) - 1)] >= fall for i in range(len(S))])
    return [(float(S[i]), float(zl[i]), np.array([P[i] - half * N[i], P[i] + half * N[i]]))
            for i in np.flatnonzero(steep & ~np.r_[False, steep[:-1]]) if _reach_slope(S, zl, i, above=True) < max_slope]


def rims(sill_list, bed, spacing, near=15.0, width=20.0, prominence=0.3, min_length=15.0, join=4.0, region=None, half=60.0):
    """Ridges that hold each sill's pool from the side (as b5dem.pool_rims), searched in a window `half` m around
    each sill. region: an optional shapely polygon a rim must lie in. Returns a list of (n, 2) arrays."""
    from crest_lines import crest_lines
    from shapely.geometry import LineString, Point
    cand = []
    for _, crest, _, ln in sill_list:
        sv = np.asarray(ln)
        Z, org = _window(bed, sv.mean(0), half)
        for c in crest_lines(Z, 1.0, width=width, prominence=prominence, min_length=min_length, tol=1.0, origin=org):
            L = LineString(c)
            if (region is not None and not region.contains(L)) or LineString(sv).distance(L) > near:
                continue
            path = np.array([L.interpolate(t).coords[0] for t in np.arange(0.0, L.length + 1e-9, 1.0)])
            zp = bed(*path.T)
            ok = np.r_[False, zp >= crest - 0.05, False].astype(int)
            st, en = np.flatnonzero(np.diff(ok) == 1), np.flatnonzero(np.diff(ok) == -1)
            if len(st) == 0:
                continue
            k = np.argmax(en - st)
            if en[k] - st[k] < min_length:
                continue
            r = crest_coarsen(path[st[k]:en[k]], bed, spacing)
            off_line = np.array([LineString(sv).distance(Point(p)) >= join for p in r])
            lab = np.cumsum(np.r_[True, off_line[1:] != off_line[:-1]])
            for g in np.unique(lab[off_line]):
                ii = np.flatnonzero(lab == g)
                piece = r[ii]
                if ii[0] > 0:
                    piece = np.vstack([sv[np.argmin(np.hypot(*(sv - piece[0]).T))], piece])
                if ii[-1] < len(r) - 1:
                    piece = np.vstack([piece, sv[np.argmin(np.hypot(*(sv - piece[-1]).T))]])
                for end in (0, -1):
                    dv = np.hypot(*(sv - piece[end]).T)
                    if dv.min() < join:
                        piece[end] = sv[np.argmin(dv)]
                if len(piece) >= 2 and LineString(piece).length >= min_length:
                    cand.append(piece)
    # two rims side by side (a ridge found twice, or both shoulders of one) would make thin cells between them:
    # keep the higher (its lowest ground), drop a rim whose vertices lie within 2 join of a kept one on average
    def low(r):
        L = LineString(r)
        return bed(*np.array([L.interpolate(t).coords[0] for t in np.arange(0.0, L.length + 1e-9, 0.5)]).T).min()
    out = []
    for r in sorted(cand, key=low, reverse=True):
        if all(np.mean([LineString(o).distance(Point(p)) for p in r]) >= 2.0 * join for o in out):
            out.append(r)
    return out


def controls(paths, bed, spacing, region=None, inset=15.0, sill_kw=None, lip_kw=None, rim_kw=None):
    """Sills, rims and lips along every polyline in `paths`. region: an optional shapely polygon; lines are cut to
    it shrunk by `inset` m (no small cells against the outline) and pieces under 4 m are dropped.
    Returns dict(sills=[(path index, s, crest, rise, line)], lips=[(path index, s, bed, line)], rims=[line])."""
    from shapely.geometry import LineString
    inner = region.buffer(-inset) if region is not None else None

    def cut(ln):
        if inner is None:
            return [np.asarray(ln)]
        g = LineString(ln).intersection(inner)
        parts = [g] if g.geom_type == "LineString" else list(getattr(g, "geoms", []))
        return [np.array(p.coords) for p in parts if p.geom_type == "LineString" and p.length >= 4.0]

    S_, L_, R_ = [], [], []
    for k, p in enumerate(paths):
        sl = sills(p, bed, spacing, **(sill_kw or {}))
        for s, cr, ri, ln in sl:
            for piece in cut(ln):
                S_.append((k, s, cr, ri, piece))
        for s, z, ln in lips(p, bed, **(lip_kw or {})):
            for piece in cut(ln):
                L_.append((k, s, z, piece[[0, -1]]))
        for r in rims(sl, bed, spacing, region=region, **(rim_kw or {})):
            R_ += cut(r)
    return dict(sills=S_, lips=L_, rims=R_)
