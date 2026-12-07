"""Rain on a mildly sloping plane crossed by ditches: Test 2 of Viero & Valipour (2017), Advances in Water
Resources 104, 1-14 (their Fig. 9 and Table 3). Does the model send the water along the ditches?

A 1000 m square plane falls south at 0.001 (ground 1 m at the north side, 0 m at the south). Ditches 0.8 m wide and
0.5 m deep run east-west every 25 m, level along their length. Two drainage channels, 1 m wide and 1 m deep, run
along the south and east sides and meet at the south-east corner, where the level is held at -0.1 m; every other
side is a wall. Manning 0.067 on the ground, 0.033 in the ditches and channels. Steady rain of 1.8, 3.6 and
7.2 mm/h (0.5, 1 and 2 m3/s) until the outflow is steady.

The measure is the share of the outflow that arrives down the eastern channel. Each ditch can only empty into the
eastern channel, so while the ditches hold the runoff the share is 1 - 25/1000 = 97.5% (the strip south of the last
ditch drains to the southern channel). A model that lets the water run down the slope sends nearly all of it to the
southern channel. The paper: reference 97.6, 97.5, 70.0%; isotropic 6.8, 6.8, 10.3%; their subgrid model on a coarse
mesh 98.7, 98.6, 71.1%. Their model also has a 0.1 m "macro-roughness" layer that this one does not, so the 7.2 mm/h
figures are compared against our own reference.

    python ditch_plane.py --reference                      ditches resolved, standard solver (GPU: --mode unified)
    python ditch_plane.py --flat --cell 12.5               no ditches, standard solver: the isotropic answer
    python ditch_plane.py --cell 50                        coarse cells, subgrid tables, no tensor
    python ditch_plane.py --cell 50 --tensor --tensor-form full --mode unified

Not as in the paper: the three rain rates follow one another in one run, each held until steady; the channels
start filled to the outlet level. The ditches are centred on y = 25, 50, ..., 975 m.

The test turns on the eastern channel, which only just carries 1 m3/s (0.96 m3/s at the brim in uniform flow; the
drawdown to the outlet makes up the rest). What the set-up needs, each found by getting it wrong:
  - the outlet sets the stage and lets the momentum through; a fixed stage with no momentum backs it up by 0.1 m;
  - the channels are one cell across with cells no longer than 2 m (standard solver) or 5 m (subgrid);
  - the reference ditches are one cell across with cells no longer than 2.5 m (see reference_lines);
  - the standard solver uses the low Froude and tangential upwind fluxes, or the channel loses a sixth of its flow;
  - in the subgrid runs an edge on a channel bank takes the bed of the ground beside it;
  - in the subgrid runs a cell holds one ditch at most (--ditch-rows). A cell has one water level, and the ditches
    are 0.025 m apart in level, so a cell that holds or shares two joins them: on a 50 m mesh laid without regard
    to the ditches, a third of the rain at 1.8 mm/h ran south from ditch to ditch and reached the eastern channel
    only by the lowest ditches, which the share at the outlet (92.8%) did not show; at 3.6 mm/h it fell to 57%;
  - the subgrid runs use low_froude 1: with 0 the share on that mesh fell to 51% at 1.8 mm/h;
  - the subgrid runs need the tangential upwind flux as well (--tangential-upwind). Without it the eastern channel
    stands 4 cm too high above the outlet, where its fast flow passes the still end of the southern channel, and
    spills: the share at 3.6 mm/h is 94.8% (50 m cells) instead of 98.7%. The standard solver on 1 m channel cells
    shows the same 3 cm at the outlet when the flux is switched off;
  - the outlet corner can be left to cells of the strip's width (--wide-corner), a fifth of the time steps of
    channel-only corner cells, if the corner square is cut so that each half holds one mouth. Cut the other way
    (both mouths in one cell) the eastern channel backs up by 8 cm;
  - the row lines lie 10 m south of each ditch (--size-field). At 1 m south (--row-south 1) every second cell
    holds only 2 m of ditch, the water surface rises 16 cm along a ditch where the reference rises 1 cm, and the
    share at 3.6 mm/h falls to 87%. With the lines 10 m south the lowest 15 m of the plane drains to the southern
    channel, not 25 m, so the share while the ditches hold is 98.5%, a point above the true 97.5%;
  - no cell may have its neighbours' centroids in line (the gradient at a wall divides by zero).

The set-up that holds, at 50 m or 85 m cells, with or without the tensor (98.6, 98.7% at 1.8 and 3.6 mm/h):

    python ditch_plane.py --cell 50 --ditch-rows --strip 5 --size-field --chan 12.5 --edge-nsub 256 \
        --wide-corner --tangential-upwind

The tensor is the exact one for strips: conveyance along the ditches is the cell's own (in parallel), across them
the strips are in series, K_T = mean(k^-2)^-1/2 over the cell's extent in y, which is zero until the whole cell is
wet. It is given to the model as the ratio to the cell's conveyance at 48 levels per cell.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HOOK = None          # an analysis script may set this: called with main's locals once the set-up is complete, in place of the run
SIDE, SLOPE = 1000.0, 0.001
SPACING, WIDTH, DEPTH = 25.0, 0.8, 0.5
CHANNEL, CHANNEL_DEPTH = 1.0, 1.0
N_GROUND, N_DITCH = 0.067, 0.033
OUTLET = -0.1
XE, YS = SIDE - CHANNEL, CHANNEL                    # inner edges of the eastern and southern channels
RAINS = (1.8, 3.6, 7.2)                             # mm/h
PAPER = {"reference (paper)": (97.6, 97.5, 70.0), "isotropic (paper)": (6.8, 6.8, 10.3),
         "subgrid, coarse (paper)": (98.7, 98.6, 71.1)}


def ditch_score(state, ref, alpha=None):
    """Ditch depths of a saved state of a subgrid run against the reference's (both the npz files a run saves),
    the score of record at low rain since 2026-12-05 (the reference's sheet between the ditches is not converged,
    so held volume and the band are not; its ditches are).

    For each of the 39 ditches the depth of water in it at x = 37.5 m and its mean over x = 12.5, 37.5, ... 962.5.
    Run: the level of the cell that holds the point of the ditch, plus alpha x SLOPE x (the ditch's y - the
    centroid's) for a tilted cell. Reference: its ditch cells (one across), interpolated in x. A ditch is "free"
    when the reference's east channel at its mouth stands no more than 50 mm above the ditch's bed, "backed up" otherwise;
    the two groups are scored apart (at 3.6 mm/h their errors cancel in the held volume), the ditch below the
    north wall (y 975) apart from both.
    Returns a dict (depths in mm): per group the count, the reference's and the run's mean depth at x 37.5, and
    the mean, least and largest of (run - reference) of the ditches' mean depths; `rows` holds every ditch."""
    r, c = np.load(ref), np.load(state)
    x, y, w, z, a = [r[k] for k in ("x", "y", "stage", "elevation", "area")]
    nodes, tris, W, cy = c["nodes"], c["tris"], c["stage"], c["y"]
    al = np.zeros(len(W)) if alpha is None else np.load(alpha)
    xs = np.arange(12.5, 980.0, SPACING)
    v = nodes[tris]
    rows = []
    for k in range(1, int(SIDE / SPACING)):
        yd = k * SPACING
        zb = SLOPE * yd - DEPTH
        m = (np.abs(y - yd) < 0.5 * WIDTH) & (x < XE) & (z < zb + 0.01)
        o = np.argsort(x[m])
        hr = np.interp(xs, x[m][o], (w - z)[m][o])
        near = np.flatnonzero((v[:, :, 1].min(axis=1) <= yd) & (v[:, :, 1].max(axis=1) >= yd))
        hc = np.full(len(xs), np.nan)
        for i, xx in enumerate(xs):
            p = np.array([xx, yd])
            t = v[near]
            e, f = [t[:, (j + 1) % 3] - t[:, j] for j in range(3)], [p - t[:, j] for j in range(3)]
            d1, d2, d3 = [e[j][:, 0] * f[j][:, 1] - e[j][:, 1] * f[j][:, 0] for j in range(3)]
            inside = near[((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))]
            if len(inside):
                q = inside[0]
                hc[i] = W[q] + al[q] * SLOPE * (yd - cy[q]) - zb
        ch = (x > XE) & (np.abs(y - yd) < 2.0)
        free = bool(np.average(w[ch], weights=a[ch]) <= zb + 0.05)        # the reference ditch stands about 50 mm deep at a free mouth
        rows.append(dict(y=float(yd), free=free, ref_x37=float(1e3 * hr[1]), run_x37=float(1e3 * hc[1]),
                         ref_mean=float(1e3 * hr.mean()), run_mean=float(1e3 * np.nanmean(hc))))
    out = dict(rows=rows, wall=rows[-1])       # the last ditch (y 975, below the north wall) is reported apart
    for name, sel in (("free", True), ("backed", False)):
        g = [q for q in rows[:-1] if q["free"] == sel]
        d = np.array([q["run_mean"] - q["ref_mean"] for q in g])
        out[name] = (dict(count=len(g), ref_x37=float(np.mean([q["ref_x37"] for q in g])), run_x37=float(np.mean([q["run_x37"] for q in g])),
                          diff_mean=float(d.mean()), diff_min=float(d.min()), diff_max=float(d.max())) if g else dict(count=0))
    return out


def ditch_score_line(sc):
    parts = []
    for name, label in (("free", "free ditches"), ("backed", "backed-up ditches")):
        g = sc[name]
        parts.append(f"{label}: none" if not g["count"] else
                     f"{g['count']} {label}: depth at x 37 {g['run_x37']:.1f} mm (reference {g['ref_x37']:.1f}), mean depth less the reference's "
                     f"{g['diff_mean']:+.1f} mm ({g['diff_min']:+.1f} to {g['diff_max']:+.1f})")
    q = sc["wall"]
    parts.append(f"ditch y {q['y']:g} (north wall): {q['run_x37']:.1f} mm at x 37 (reference {q['ref_x37']:.1f})")
    return "; ".join(parts)


def make_bed(ditches=True, stop=None):
    """bed(x, y), manning(x, y) of the plane; ditches=False leaves the tilted plane and the two channels.
    stop (a diagnostic): the ditches end at x = stop (their mouths stay open on that line), plain ground beyond."""
    def parts(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        chan = (x >= XE) | (y <= YS)
        k = np.rint(y / SPACING)
        ditch = (np.abs(y - k * SPACING) < 0.5 * WIDTH) & (k >= 1) & (k <= SIDE / SPACING - 1) & ~chan
        if not ditches:
            ditch = np.zeros(ditch.shape, bool)
        if stop is not None:
            ditch = ditch & (x <= stop + 1e-6)
        return x, y, chan, k, ditch

    def bed(x, y):
        x, y, chan, k, ditch = parts(x, y)
        z = SLOPE * y
        z = np.where(ditch, SLOPE * k * SPACING - DEPTH, z)
        return np.where(chan, SLOPE * np.maximum(y, YS) - CHANNEL_DEPTH - SLOPE * YS, z)

    def manning(x, y):
        x, y, chan, k, ditch = parts(x, y)
        return np.where(chan | ditch, N_DITCH, N_GROUND)
    return bed, manning


def graded(a, b, h0, hmax, lo=True, hi=True):
    """Lines from a to b: h0, 2 h0, 4 h0 ... in from the low and the high end (each if asked), the rest in equal
    parts no larger than hmax."""
    ends, h, nend = [], h0, int(lo) + int(hi)
    while nend and h < hmax and nend * (sum(ends) + h) < (b - a) - h:
        ends.append(h)
        h *= 2
    mid = (b - a) - nend * sum(ends)
    nmid = max(int(np.ceil(mid / hmax - 1e-9)), 1)
    steps = (ends if lo else []) + [mid / nmid] * nmid + (ends[::-1] if hi else [])
    return a + np.cumsum(steps)


def refine(lines, hmax):
    """`lines` with every interval longer than hmax cut into equal parts no longer than hmax."""
    out = [float(lines[0])]
    for a, b in zip(lines[:-1], lines[1:]):
        m = max(int(np.ceil((b - a) / hmax - 1e-9)), 1)
        out += list(a + (b - a) * np.arange(1, m + 1) / m)
    return np.array(out)


def reference_lines(dx, rows, h0, hmax):
    """Grid lines of the reference ground (x from 0 to XE, y from YS to SIDE): the ditches `rows` cells across with
    their walls on grid lines, the ground between graded away from them; columns no wider than dx, finer towards the
    eastern channel.

    A ditch must be one cell across, with cells no longer than about 2.5 m. Two cells across (0.4 m by 5 m) goes
    unstable where the eastern channel backs water into the ditch, with low_froude 1 at the time step the channel
    sets (with or without tangential upwinding; low_froude 0 is stable): the ditch then delivers nothing east and its
    water crosses to the next strip. See anuga_core issue 548, and 547 for the solver's cell radius, which for such a
    cell is four times its inradius."""
    ys = [YS]
    edge = YS
    for k in range(1, int(SIDE / SPACING)):
        lo, hi = k * SPACING - 0.5 * WIDTH, k * SPACING + 0.5 * WIDTH
        ys += list(graded(edge, lo, h0, hmax, lo=k > 1)) + list(lo + (np.arange(rows) + 1) * WIDTH / rows)
        edge = hi
    ys += list(graded(edge, SIDE, h0, hmax, hi=False))
    fine = np.array([h for h in (4.0, 3.0, 2.5, 2.0, 1.5, 1.0) if h < dx])
    x0 = XE - fine.sum()
    xs = list(np.linspace(0.0, x0, int(np.ceil(x0 / dx - 1e-9)) + 1)) + list(x0 + np.cumsum(fine))
    return np.array(xs), np.array(ys)


def coarse_lines(cell, ditch_rows=False, channel_cells=True, strip=CHANNEL):
    """Grid lines of a coarse ground mesh: cells of about `cell`.

    channel_cells=False: the lines cover the whole square, and the two channels lie inside the cells of the last
    column and the first row.
    strip: width of the strip of cells along the south and east sides that holds each channel (the channel's own
    width: channel cells).

    ditch_rows: the east-west lines lie midway between the ditches instead, so that each row of cells holds one
    ditch along its middle and no ditch lies on or across the boundary between two rows (with a jitter below 0.4).
    A cell has one water level: a cell that holds or shares two ditches joins them."""
    def run(a, b):
        return np.linspace(a, b, max(int(round((b - a) / cell)), 1) + 1)
    x1, y0 = (SIDE - strip, strip) if channel_cells else (SIDE, 0.0)
    if ditch_rows:
        return run(0.0, x1), np.concatenate([[y0], SPACING * (np.arange(int(SIDE / SPACING)) + 0.5), [SIDE]])
    return run(0.0, x1), run(y0, SIDE)


def plane_mesh(xs, ys, chan=2.0, jitter=0.0, seed=1, yscale=1.0, channel_cells=True, strip=CHANNEL, corner=True):
    """The ground on the grid lines xs (0 to XE) and ys (YS to SIDE), and the two channels one cell across with cells
    no longer than `chan`, the same in every mesh apart from the nodes where ground lines meet them. Delaunay joins
    the two. (Channel cells much longer than they are wide lose conveyance: 15% at 1 m by 5 m in the standard solver,
    and the flow breaks up at 1 m by 25 m in either solver.)

    jitter: interior nodes of the ground are moved by up to this fraction of the local spacing, so that no edge runs
    along a ditch; nodes on the west and north walls slide along them.
    yscale: the triangulation is Delaunay with y stretched by this, so that rows closer together than the columns
    still join row to row and no cell reaches across two rows.
    channel_cells=False: xs and ys cover the whole square and there are no channel cells: the channels lie inside
    the cells of the last column and the first row, in their tables. The outlet is then the boundary edge that
    holds the mouth of each channel; edge_bed_no_channel_cells() closes the rest of those two edges.
    strip: the channels lie in a strip of cells this wide along the south and east sides, one cell across, with
    cells no longer than `chan`; xs and ys then end at the strip. With the channel's own width these are channel
    cells; wider, each strip cell holds the channel in its tables and the bank beside it."""
    from scipy.spatial import Delaunay
    X, Y = np.meshgrid(xs, ys)
    xb, yb = SIDE - strip, strip
    if jitter:
        rng = np.random.default_rng(seed)
        hx = np.minimum(np.diff(xs, prepend=xs[0] - 1e9), np.diff(xs, append=xs[-1] + 1e9))
        hy = np.minimum(np.diff(ys, prepend=ys[0] - 1e9), np.diff(ys, append=ys[-1] + 1e9))
        inside = (X < (xb if channel_cells else SIDE) - 1e-6) & (Y > (yb if channel_cells else 0.0) + 1e-6)
        X = X + (inside & (X > 1e-6)) * jitter * hx[None, :] * rng.uniform(-1, 1, X.shape)
        Y = Y + (inside & (Y < SIDE - 1e-6)) * jitter * hy[:, None] * rng.uniform(-1, 1, Y.shape)
    pts = np.c_[X.ravel(), Y.ravel()]
    if channel_cells:
        ye, xn = refine(ys, chan), refine(xs, chan)
        pts = np.concatenate([pts, np.c_[np.full(ye.shape, xb), ye], np.c_[np.full(ye.shape, SIDE), ye],
                              np.c_[xn, np.full(xn.shape, yb)], np.c_[xn, np.zeros(xn.shape)], [[SIDE, 0.0]]])
    if channel_cells and strip > CHANNEL and corner:
        # where the two channels meet and leave, the cells are the channels' own, as in the reference: left as two
        # cells of the strip's width, the corner holds both mouths and backs the outlet up (0.04 m at 0.5 m3/s)
        pts = np.concatenate([pts, [[XE, 0.0], [XE, YS], [SIDE, YS], [xb, YS], [XE, yb]]])
    pts = np.unique(pts.round(9), axis=0)
    tri = Delaunay(pts * np.array([1.0, yscale])).simplices.astype(np.int64)
    p0, p1, p2 = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    a2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    tri[a2 < 0] = tri[a2 < 0][:, [0, 2, 1]]
    tri = tri[np.abs(a2) > 1e-9]
    # no cell may lie across the bank of a channel
    v = pts[tri]
    area = 0.5 * np.abs(a2[np.abs(a2) > 1e-9])
    cen = v.mean(axis=1)
    inchan = (cen[:, 0] > xb) | (cen[:, 1] < yb)
    vchan = (v[:, :, 0] >= xb - 1e-9) | (v[:, :, 1] <= yb + 1e-9)
    vground = (v[:, :, 0] <= xb + 1e-9) & (v[:, :, 1] >= yb - 1e-9)
    assert abs(area.sum() - SIDE * SIDE) < 1e-3, area.sum()
    if channel_cells:
        assert vchan[inchan].all() and vground[~inchan].all(), "a cell lies across a channel bank"
        assert abs(area[inchan].sum() - (SIDE * SIDE - (xb * (SIDE - yb)))) < 1e-6
    # boundary edges: edge i is opposite vertex i
    tags = {}
    for i in range(3):
        p, q = pts[tri[:, (i + 1) % 3]], pts[tri[:, (i + 2) % 3]]
        mid = 0.5 * (p + q)
        for side in ((np.abs(p[:, 0]) < 1e-9) & (np.abs(q[:, 0]) < 1e-9), (np.abs(p[:, 0] - SIDE) < 1e-9) & (np.abs(q[:, 0] - SIDE) < 1e-9),
                     (np.abs(p[:, 1]) < 1e-9) & (np.abs(q[:, 1]) < 1e-9), (np.abs(p[:, 1] - SIDE) < 1e-9) & (np.abs(q[:, 1] - SIDE) < 1e-9)):
            for k in np.flatnonzero(side):
                out = ((max(p[k, 0], q[k, 0]) > XE + 1e-9 and mid[k, 1] < 1e-9)
                       or (min(p[k, 1], q[k, 1]) < YS - 1e-9 and mid[k, 0] > SIDE - 1e-9))
                tags[(int(k), i)] = "outlet" if out else "wall"
    return pts, tri, tags


def region_domain(cell, strip, chan, grade=1.0, below=0.4, south=None, wide_corner=False, ditch_strip=None, ditch_chan=None,
                  corner_parts=0, corner_reach=200.0, corner_gap=0.0):
    """The coarse subgrid mesh in rows, from anuga.create_domain_from_regions with a size field.

    Breaklines, which no cell crosses: the banks of the strip of width `strip` that holds each channel; the banks
    of the channels themselves in the outlet corner, where the cells are the channels' own; and a line between each
    pair of ditches, so that each row of cells holds one ditch. The row lines carry a node every `cell`, half a cell
    along on every second line, so that the ground cells are `cell` long and SPACING high.

    Each ditch lies `below` of the way up its row, not half way: where the cells are smaller than a row is high,
    Triangle puts its nodes along the middle of the row, and a ditch there has nodes on it and edges along it.
    That keeps most nodes off the ditches, not all: the mesh is refused if one lies on a ditch, which happens for
    many choices of `chan`, `grade` and `below` (with grade 0.5, two nodes on the ditch at y = 25).

    south: the row lines lie this many metres south of each ditch instead (and none below the north wall), so that
    a cell holds a ditch and the ground that drains into it, and its south edge is at the ditch's brim. With the
    line `below` of a row down the slope the edge is 0.01 m under the brim, and the cell spills before the ditch
    is full.

    wide_corner: the outlet corner is left to two cells of the strip's width, cut so that each holds one mouth
    (the upper one the eastern channel and the east mouth), with the mouths in their edge tables. Channel-only
    cells there are 0.5 m2 and set the time step, five times shorter. Cut the other way, one cell holds both
    mouths and the other a corner of the eastern channel: that backs the outlet up by 0.08 m at 1 m3/s.

    ditch_strip: every ditch lies in a strip of cells this wide instead, with cells ditch_chan long, and the ground
    between two ditches has cells of its own (for mixed cells: mixed_cells.py). The lines are then the two banks of
    each strip.

    corner_parts (with wide_corner): within corner_reach of the outlet corner the strip cells are shorter: each 25 m
    of the east strip between two row lines is cut into this many (4: 6.25 m; 8: 3.125 m; not 5, which puts a node on
    each ditch), with the same nodes on the bank and on the wall, and the south strip likewise in x. The size field is
    left alone, so the ground is refined only as far as the bank's nodes make Triangle do it. corner_gap: the bank's
    nodes nearest a ditch lie this far either side of it, so that the ground cell beside the bank that holds the
    ditch's mouth is 2 * corner_gap long. With equal parts of 3.125 m that cell is 5 to 9 m2, the ditch is a third
    of it, and fit_planes gives it a plane tilted at 0.3.

    Size field: cells of area strip * chan / 2 along the banks, growing away from them at `grade` (metres of edge
    a metre) to ground cells of area cell * SPACING / 2."""
    import anuga
    xb, yb = SIDE - strip, strip
    if south is None:
        rows, high = SPACING * (np.arange(int(SIDE / SPACING)) + 1.0 - below), SPACING
    else:
        rows = SPACING * np.arange(1, int(SIDE / SPACING)) - south
        high = 1.0001 * np.diff(np.r_[yb, rows, SIDE]).max()                # the tallest row
    n = max(int(round(xb / cell)), 1)
    if ditch_strip:
        kd = SPACING * np.arange(1, int(SIDE / SPACING))
        rows = np.sort(np.r_[kd - 0.5 * ditch_strip, kd + 0.5 * ditch_strip])
        high, n = SPACING - ditch_strip, max(int(round(xb / ditch_chan)), 1)
    mouths = [[xb, 0.0], [SIDE, 0.0], [SIDE, yb]] if wide_corner else [[xb, 0.0], [XE, 0.0], [SIDE, 0.0], [SIDE, YS], [SIDE, yb]]
    fy, fx = [], []
    if corner_parts:
        assert wide_corner and not ditch_strip
        hc = SPACING / corner_parts
        knots = np.r_[yb, rows[rows < corner_reach + SPACING]]
        if corner_gap:                                       # the bank's nodes nearest a ditch lie corner_gap either side of it
            kd = SPACING * np.arange(1, int(SIDE / SPACING))
            kd = kd[(kd > knots[0]) & (kd < knots[-1])]
            knots = np.sort(np.r_[knots, kd - corner_gap, kd + corner_gap])
        fy = [float(v) for a, b in zip(knots[:-1], knots[1:]) for v in a + (b - a) * np.arange(1, max(int(round((b - a) / hc)), 1) + 1) / max(int(round((b - a) / hc)), 1)]
        if corner_gap:
            fy = [v for v in fy if np.abs(v - kd).min() > 0.5 * corner_gap]      # one cell across each ditch
        m = int(round(corner_reach / hc))
        fx = [float(v) for v in xb - hc * np.arange(m, 0, -1)]
    wy, wx = fy, fx
    polygon = ([[0.0, 0.0]] + [[x, 0.0] for x in wx] + mouths + [[SIDE, y] for y in wy] + [[SIDE, SIDE], [xb, SIDE], [0.0, SIDE]]
               + [[0.0, y] for y in rows[::-1]] + [[0.0, yb]])
    outlet = [1 + len(wx), 2 + len(wx)] if wide_corner else [2, 3]   # the boundary segments that hold the mouths of the channels
    tags = {"outlet": outlet, "wall": [i for i in range(len(polygon)) if i not in outlet]}
    row_lines = [[[x, y] for x in np.unique(np.r_[0.0, xb / n * (np.arange(n) + 0.5 * (k % 2)), xb])] for k, y in enumerate(rows)]
    if wide_corner:
        banks = [[[xb, 0.0], [xb, yb]] + [[xb, y] for y in sorted(set(rows.tolist()) | set(fy))] + [[xb, SIDE]],
                 [[0.0, yb]] + [[x, yb] for x in fx] + [[xb, yb], [SIDE, yb]]]
        cut = [[[xb, yb], [SIDE, 0.0]]]                  # the corner square, cut so that each half holds one mouth
    else:
        banks = [[[xb, 0.0], [xb, YS], [xb, yb]] + [[xb, y] for y in rows] + [[xb, SIDE]],      # bank of the east strip
                 [[0.0, yb], [xb, yb], [XE, yb], [SIDE, yb]],                                    # bank of the south strip
                 [[XE, 0.0], [XE, YS], [XE, yb]], [[xb, YS], [XE, YS], [SIDE, YS]]]              # channel banks at the outlet
        cut = []
    breaklines = banks + cut + row_lines
    ground, fine = 0.5 * max(cell, 1.0001 * xb / n) * high, 0.5 * strip * chan        # no less than the cells the row lines make
    sized = [(bank, fine) for bank in banks]
    if ditch_strip:
        ground = 0.5 * cell * high
        sized += [(line, 0.5 * ditch_strip * ditch_chan) for line in row_lines]
    field = anuga.size_field_from_regions(polygon, [], maximum_triangle_area=ground, grade=grade, cellsize=0.5 * min(strip, ditch_strip or strip),
                                          breaklines=sized)
    domain = anuga.create_domain_from_regions(polygon, tags, maximum_triangle_area=ground, breaklines=breaklines, size_field=field)
    ditch = SPACING * np.arange(1, int(SIDE / SPACING))
    on = (np.abs(domain.nodes[:, 1:2] - ditch[None, :]) < 0.5 * WIDTH + 0.1).any(axis=1) & (domain.nodes[:, 0] < XE + 1e-6)
    assert not on.any(), f"{on.sum()} nodes lie on a ditch"
    return domain


def edge_bed_no_channel_cells(f, wall=None):
    """bed (wall=5.0) or Manning n (wall=None) for the subfaces of the edges, with no channel cells: on the south
    and east sides of the square the two outlet edges are open only across the mouth of each channel."""
    def g(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        shut = ((np.abs(y) < 1e-6) & (x < XE)) | ((np.abs(x - SIDE) < 1e-6) & (y > YS))
        return np.where(shut, wall, f(x, y)) if wall is not None else f(x, y)
    return g


def chord(nodes, tri, axis, at):
    """Length and midpoint of each triangle's cut by the line x = at (axis 0) or y = at (axis 1); 0 where it misses."""
    v = nodes[tri]
    a, o = v[:, :, axis], v[:, :, 1 - axis]
    lo, hi = np.full(len(tri), np.inf), np.full(len(tri), -np.inf)
    for i in range(3):
        j = (i + 1) % 3
        d = a[:, j] - a[:, i]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (at - a[:, i]) / d
        hit = (np.abs(d) > 1e-12) & (t >= 0.0) & (t <= 1.0)
        c = np.where(hit, o[:, i] + np.where(hit, t, 0.0) * (o[:, j] - o[:, i]), np.nan)
        lo, hi = np.fmin(lo, c), np.fmax(hi, c)
    ok = hi > lo
    lo, hi = np.where(ok, lo, 0.0), np.where(ok, hi, 0.0)
    return hi - lo, np.where(ok, 0.5 * (hi + lo), np.nan)


def halton(n, base):
    out, f, i = np.zeros(n), 1.0, np.arange(1, n + 1)
    while (i > 0).any():
        f /= base
        out += f * (i % base)
        i //= base
    return out


def cell_samples(nodes, tri, bed, manning, m, over=64):
    """m equal-area bed samples per cell, and Manning n: the cell's bed at m * over well spread points, sorted, and
    averaged in m groups (1/n likewise). A ditch is 3% of a cell, so point samples alone would be too few."""
    u, v = halton(m * over, 2), halton(m * over, 3)
    flip = u + v > 1.0
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    z = np.empty((len(tri), m))
    n = np.empty((len(tri), m))
    for c0 in range(0, len(tri), 2000):
        t = tri[c0:c0 + 2000]
        A, B, C = nodes[t[:, 0]], nodes[t[:, 1]], nodes[t[:, 2]]
        x = A[:, None, 0] + u * (B - A)[:, None, 0] + v * (C - A)[:, None, 0]
        y = A[:, None, 1] + u * (B - A)[:, None, 1] + v * (C - A)[:, None, 1]
        zz, nn = bed(x, y), manning(x, y)
        order = np.argsort(zz, axis=1)
        z[c0:c0 + 2000] = np.take_along_axis(zz, order, 1).reshape(len(t), m, over).mean(axis=2)
        n[c0:c0 + 2000] = 1.0 / (1.0 / np.take_along_axis(nn, order, 1)).reshape(len(t), m, over).mean(axis=2)
    return z, n


def strip_tensor(tables, nodes, tri, cen, bed, manning, nlev=48, floor=1.0e-3, top=0.5, strip=CHANNEL, fall=None):
    """The tensor for strips along x, as the ratio to the cell's conveyance: (xx, xy, yy) = (1, 0, K_T / Kc),
    K_T = mean over y of (k^-2), to the power -1/2: strips in series. Channel cells keep the identity.
    fall (per cell): the slope in y of the cell's plane, taken off the bed as in a planar cell's own table; a third
    of the levels then lie below the highest ground and the rest crowd just above it, where K_T rises from nothing."""
    ncell = len(tri)
    zmax = tables.z[:, -1]
    lev = tables.zmin[:, None] + (zmax - tables.zmin + top)[:, None] * np.linspace(0.0, 1.0, nlev)[None, :] ** 1.0
    if fall is not None:
        low = nlev // 3
        lev = np.concatenate([tables.zmin[:, None] + (zmax - tables.zmin)[:, None] * np.linspace(0.0, 1.0, low, endpoint=False)[None, :],
                              zmax[:, None] + top * np.linspace(0.0, 1.0, nlev - low)[None, :] ** 3], axis=1)
    R = np.zeros((ncell, nlev, 3))
    R[:, :, 0] = 1.0
    R[:, :, 2] = 1.0
    ground = (cen[:, 0] < SIDE - strip) & (cen[:, 1] > strip) & (nodes[tri][:, :, 0].max(axis=1) < XE + 1e-6)
    y0, y1 = nodes[tri][:, :, 1].min(axis=1), nodes[tri][:, :, 1].max(axis=1)
    kc = np.stack([tables.conveyance(np.ascontiguousarray(lev[:, l])) for l in range(nlev)], axis=1)
    s = (np.arange(2000) + 0.5) / 2000
    for c in np.flatnonzero(ground):
        y = y0[c] + s * (y1[c] - y0[c])
        zb, inv = bed(np.full(y.shape, cen[c, 0]), y), 1.0 / manning(np.full(y.shape, cen[c, 0]), y)
        if fall is not None:
            zb = zb - fall[c] * (y - cen[c, 1])
        h = lev[c][:, None] - zb[None, :]
        wet = (h > 0.0).all(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            kt = np.where(wet, np.mean((np.maximum(h, 1e-12) ** (5.0 / 3.0) * inv) ** -2.0, axis=1) ** -0.5, 0.0)
            R[c, :, 2] = np.clip(np.where(kc[c] > 0.0, kt / kc[c], 0.0), floor, 1.0)
    return np.ascontiguousarray(lev), np.ascontiguousarray(R)


def _mc_cap():
    import mixed_cells
    return mixed_cells.EDGE_CAP


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=HERE / "results_ditch")
    ap.add_argument("--name")
    ap.add_argument("--reference", action="store_true", help="resolve the ditches; standard solver")
    ap.add_argument("--flat", action="store_true", help="no ditches; standard solver on cells of --cell")
    ap.add_argument("--cell", type=float, default=50.0, help="coarse cell size (m)")
    ap.add_argument("--jitter", type=float, default=0.3, help="coarse subgrid mesh: move the nodes by this fraction of the spacing")
    ap.add_argument("--ditch-rows", action="store_true", help="coarse subgrid mesh: one ditch along the middle of each row of cells")
    ap.add_argument("--no-channel-cells", action="store_true",
                    help="coarse subgrid mesh: the channels lie inside the cells of the last column and first row, not in cells of their own")
    ap.add_argument("--strip", type=float, default=CHANNEL,
                    help="coarse subgrid mesh: width of the strip of cells that holds each channel (default: the channel's width)")
    ap.add_argument("--size-field", action="store_true", help="strip mesh in rows from anuga.create_domain_from_regions with a size field; "
                    "--chan is then the length of the strip cells; no jitter")
    ap.add_argument("--grade", type=float, default=1.0, help="--size-field: growth of the cells away from the banks of the strip")
    ap.add_argument("--row-south", type=float, help="--size-field: row lines this many metres south of each ditch (default: 10 m)")
    ap.add_argument("--ditch-stop-bank", action="store_true", help="a diagnostic (subgrid runs): the ditches end at the bank line x = SIDE - strip, so the strip cells hold no ditch water; the mouths stay open on the bank edges")
    ap.add_argument("--wide-corner", action="store_true", help="--size-field: no channel-only cells at the outlet corner")
    ap.add_argument("--corner-parts", type=int, default=0, help="--size-field --wide-corner: strip cells 25 m / this long within --corner-reach of the outlet corner")
    ap.add_argument("--corner-reach", type=float, default=200.0)
    ap.add_argument("--corner-gap", type=float, default=0.0, help="--corner-parts: the bank's nodes nearest a ditch lie this far either side of it")
    ap.add_argument("--ditch-strips", type=float, help="--size-field: every ditch in a strip of cells this wide, the ground between in cells of its own")
    ap.add_argument("--ditch-chan", type=float, default=6.25, help="--ditch-strips: length of the cells of a ditch strip")
    ap.add_argument("--mixed", action="store_true", help="--ditch-strips: standard second-order cells on the ground between the strips "
                    "(mixed_cells.py; compute mode legacy)")
    ap.add_argument("--slope-subgrid", action="store_true", help="--mixed: a sloping level in the subgrid cells")
    ap.add_argument("--edge-breaks", action="store_true", help="--planar: the subfaces of an edge are placed where its bed steps (at most --edge-nsub), not at equal lengths")
    ap.add_argument("--split-rule", choices=["fixed", "friction"], default="friction", help="the share across the ditches: the fixed factor, or weighted by the friction slope across (rest by conveyance)")
    ap.add_argument("--split-relax", type=float, default=0.0, help="--split-rule friction: time (s) over which the weight moves")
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
    ap.add_argument("--planar-friction", choices=["coupled", "uncoupled", "paths"], default="paths",
                    help="--planar: the tensor friction as |K^-1 q| K^-1 q; each axis alone; or a sheet and a channel beside it")
    ap.add_argument("--planar", action="store_true", help="--size-field --ditch-rows: the ground cells are planar subgrid cells (mixed_cells.py: "
                    "a reference plane each, tables on the bed less the plane, the whole strip tensor as friction, the southward "
                    "discharge shared evenly along an edge); compute mode legacy")
    ap.add_argument("--mesh-only", action="store_true", help="save the mesh (mesh.npz) and stop")
    ap.add_argument("--tangential-upwind", action="store_true", help="subgrid: the tangential upwind flux, as the standard solver has")
    ap.add_argument("--dx", type=float, default=2.5, help="reference: cell length along the ditches (m)")
    ap.add_argument("--rows", type=int, default=1, help="reference: cells across a ditch")
    ap.add_argument("--chan", type=float, default=2.0, help="longest channel cell (m); the channels are one cell across")
    ap.add_argument("--low-froude", type=int, default=1, help="low Froude flux correction (both solvers; the subgrid runs add tangential upwinding only with --tangential-upwind)")
    ap.add_argument("--no-tangential-upwind", action="store_true", help="standard solver: the plain flux")
    ap.add_argument("--outlet", choices=["setstage", "dirichlet"], default="setstage")
    ap.add_argument("--samples", type=int, default=128, help="subgrid: bed samples per cell")
    ap.add_argument("--edge-nsub", type=int, default=128, help="subgrid: subfaces per edge")
    ap.add_argument("--tensor", action="store_true", help="subgrid: the strip tensor")
    ap.add_argument("--tensor-form", choices=["gradient", "flow", "full", "full_q"], default="gradient")
    ap.add_argument("--tensor-floor", type=float, default=1.0e-3)
    ap.add_argument("--mode", choices=["legacy", "unified"], default="unified")
    ap.add_argument("--rains", type=float, nargs="+", default=list(RAINS), help="mm/h, one after another")
    ap.add_argument("--max-hours", type=float, default=24.0, help="longest time at one rain rate")
    ap.add_argument("--min-hours", type=float, default=1.0)
    ap.add_argument("--yieldstep", type=float, default=300.0)
    ap.add_argument("--tol", type=float, default=0.005, help="steady: outflow within this of the rain for 30 min")
    ap.add_argument("--smoke", type=float, help="stop after this many minutes (a check of the set-up)")
    args = ap.parse_args()
    import mixed_cells as _mc
    _mc.KC_FLOOR = float(args.kc_floor)
    _mc.TILT_OVER, _mc.TILT_STORE = int(args.tilt_over), int(args.tilt_store)
    _mc.EDGE_CAP = int(args.edge_cap)
    _mc.WALL_MIRROR = args.wall_mirror
    _mc.DITCH_SLOPE = args.ditch_slope
    _mc.TILT_SHEET = int(args.tilt_sheet)
    if args.var_tilt is None:
        args.var_tilt = bool(args.planar)          # the default planar cell

    import anuga
    sub = not (args.reference or args.flat)
    bed, manning = make_bed(ditches=not args.flat, stop=SIDE - args.strip if args.ditch_stop_bank else None)
    made = None
    if args.size_field:
        assert sub and (args.ditch_rows or args.ditch_strips) and not args.no_channel_cells and args.strip > CHANNEL, "--size-field: for the strip mesh in rows"
        chan_cells, strip = True, args.strip
        made = region_domain(args.cell, strip, args.chan, args.grade, south=args.row_south, wide_corner=args.wide_corner,
                             ditch_strip=args.ditch_strips, ditch_chan=args.ditch_chan, corner_parts=args.corner_parts, corner_reach=args.corner_reach, corner_gap=args.corner_gap)
        pts, tri, tags = made.nodes, made.triangles, made.boundary
        name = args.name or f"sub{args.cell:g}_rows_strip{strip:g}_sf" + (f"_{args.tensor_form}" if args.tensor else "")
    if args.mixed:
        assert args.size_field and args.ditch_strips and not args.tensor, "--mixed: with --size-field --ditch-strips, no tensor"
        args.mode = "legacy"
    if args.planar:
        assert args.size_field and args.ditch_rows and not args.ditch_strips and not args.tensor and not args.mixed, "--planar: with --size-field --ditch-rows"
        args.mode = "legacy"
    elif args.reference:
        xs, ys = reference_lines(args.dx, args.rows, WIDTH / args.rows, 6.5)
        pts, tri, tags = plane_mesh(xs, ys, args.chan)
        name = args.name or f"ref_dx{args.dx:g}_r{args.rows}"
    else:
        chan_cells = not (args.no_channel_cells and sub)
        strip = args.strip if (sub and chan_cells) else CHANNEL
        xs, ys = coarse_lines(args.cell, args.ditch_rows and sub, chan_cells, strip)
        pts, tri, tags = plane_mesh(xs, ys, args.chan, jitter=args.jitter if sub else 0.0,
                                    yscale=args.cell / SPACING if (args.ditch_rows and sub) else 1.0, channel_cells=chan_cells, strip=strip)
        name = args.name or (f"flat{args.cell:g}" if args.flat else
                             f"sub{args.cell:g}" + ("_rows" if args.ditch_rows else "") + ("" if chan_cells else "_inchan") + (f"_strip{strip:g}" if strip != CHANNEL else "")
                             + (f"_{args.tensor_form}" if args.tensor else "") + ("" if args.jitter else "_aligned"))
    if args.reference:
        chan_cells, strip = True, CHANNEL
    wide = strip != CHANNEL                             # the channels lie in the tables of a strip of wider cells
    xb, yb = SIDE - strip, strip
    outdir = args.out / name
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    domain = made if made is not None else anuga.Domain(pts, tri, boundary=tags)
    domain.set_name(name)
    domain.set_datadir(str(outdir))
    domain.set_store(False)
    domain.set_flow_algorithm("DE0")
    domain.set_compute_mode(args.mode)
    n, area, cen = len(domain), domain.areas, domain.centroid_coordinates
    nodes, tris = domain.nodes, domain.triangles
    if args.mesh_only:
        np.savez(outdir / "mesh.npz", nodes=nodes, tris=tris)
        e = np.stack([np.linalg.norm(nodes[tris[:, (i + 1) % 3]] - nodes[tris[:, (i + 2) % 3]], axis=1) for i in range(3)], axis=1)
        ang = np.degrees(np.arccos(np.clip((e[:, [1, 2, 0]] ** 2 + e[:, [2, 0, 1]] ** 2 - e ** 2) / (2 * e[:, [1, 2, 0]] * e[:, [2, 0, 1]]), -1, 1)))
        print(f"==> {name}: {n:,} triangles, smallest angle {ang.min():.1f} deg, {int((ang.min(axis=1) < 20).sum())} cells under 20 deg; "
              f"area {area.min():.2f} to {area.max():.1f} m2; min radius {domain.radii.min():.3f} m; {outdir / 'mesh.npz'}", flush=True)
        return 0
    print(f"==> {name}: {n:,} triangles, area 5/50/95% {np.percentile(area, [5, 50, 95]).round(2)} m2, "
          f"min radius {domain.radii.min():.3f} m; {sum(v == 'outlet' for v in tags.values())} outlet edges; "
          f"compute mode {args.mode}; {time.time()-t0:.0f}s", flush=True)

    # the gradient of a cell is taken from its neighbours' centroids (with its own, at a wall): they must not be in line
    nb = domain.neighbours
    c3 = np.where((nb >= 0)[:, :, None], cen[np.maximum(nb, 0)], cen[:, None, :])
    twice = np.abs((c3[:, 1, 0] - c3[:, 0, 0]) * (c3[:, 2, 1] - c3[:, 0, 1]) - (c3[:, 2, 0] - c3[:, 0, 0]) * (c3[:, 1, 1] - c3[:, 0, 1]))
    bad = np.flatnonzero((twice < 1e-6 * area) & ((nb >= 0).sum(axis=1) >= 2))
    assert len(bad) == 0, f"{len(bad)} cells whose neighbours' centroids are in line, e.g. at {cen[bad[:5]].round(2).tolist()}"

    stage, elev = domain.quantities["stage"], domain.quantities["elevation"]
    if sub:
        sys.path.insert(0, str(HERE))
        from subgrid_tables import SubgridTables, Subgrid_storage_operator, edge_subface_beds
        domain.set_low_froude(args.low_froude)
        if args.tangential_upwind:
            domain.set_tangential_upwind(True)
        domain.set_betas(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        zsub, nsub = cell_samples(nodes, tris, bed, manning, args.samples)
        tables = SubgridTables(zsub, area, nsub)
        if args.tensor:
            tables.tlev, tables.tR = strip_tensor(tables, nodes, tris, cen, bed, manning, floor=args.tensor_floor, strip=strip)
        # an edge on a channel bank takes the ground side's bed: the bank crest, or the ditch where one meets the
        # channel. Sampled on the bank line itself it reads as channel, and the whole edge opens down to the lowest
        # bed of the ground cell: the cells beside the southern channel then drain their ditch straight into it.
        def ground_side(f):
            def g(x, y):
                x, y = np.asarray(x, float), np.asarray(y, float)
                onx = (np.abs(x - XE) < 1e-6) & (y > YS + 1e-6)
                ony = (np.abs(y - YS) < 1e-6) & (x < XE - 1e-6)
                return f(np.where(onx, XE - 1e-3, x), np.where(ony, YS + 1e-3, y))
            return g
        standard = np.zeros(n, bool)
        if args.mixed:
            # the ground between the ditch strips: planes, as standard cells
            import mixed_cells
            kd = SPACING * np.arange(1, int(SIDE / SPACING))
            standard = (cen[:, 0] < xb) & (cen[:, 1] > yb) & (np.abs(cen[:, 1:2] - kd[None, :]).min(axis=1) > 0.5 * args.ditch_strips)
            assert np.abs(zsub[standard] - SLOPE * cen[standard, 1:2]).max() < 0.5 * SLOPE * SPACING, "a standard cell is not on the plane"
            zsub[standard] = SLOPE * cen[standard, 1:2]
            tables = SubgridTables(zsub, area, nsub)
            ez, ein = mixed_cells.edge_rows(domain, tables, edge_bed_no_channel_cells(bed, 5.0), edge_bed_no_channel_cells(manning),
                                            args.edge_nsub, standard)
            print(f"==> Mixed cells: {int(standard.sum()):,} standard (the ground between the ditch strips), {int((~standard).sum()):,} subgrid", flush=True)
        elif args.planar:
            import mixed_cells
            planar = (cen[:, 0] < xb) & (cen[:, 1] > yb)
            plane_c, plane = mixed_cells.fit_planes(nodes, tris, bed)
            if args.ground_fit:
                # the plane fitted to the ground with what lies over 0.1 m below it left out; the rule (kept >= 0.5 of the samples, slope <= 0.05) is reported, not applied here
                plane_c, plane, kept_g = mixed_cells.fit_planes_ground(nodes, tris, bed)
                rule_g = (kept_g >= 0.5) & (np.hypot(*plane.T) <= 0.05)
                print(f"==> ground fit: by the rule planar {int(rule_g.sum()):,} of {len(rule_g):,} cells; of the run's planar cells {int((rule_g & planar).sum()):,} of {int(planar.sum()):,} (kept at least {kept_g[planar].min():.3f}); of its one-level cells the rule would make planar {int((rule_g & ~planar).sum()):,} of {int((~planar).sum()):,} (not done)", flush=True)
            plane[~planar] = 0.0
            print(f"==> Planar cells: {int(planar.sum()):,} ground cells; planes within {1000*np.abs(plane_c - SLOPE*cen[:, 1])[planar].max():.3f} mm of the "
                  f"ground at the centroid, gradient within {np.abs(plane - [0.0, SLOPE])[planar].max():.1e}", flush=True)
            zp, npl = mixed_cells.planar_samples(nodes, tris, bed, manning, args.samples, plane)
            zsub[planar], nsub[planar] = zp[planar], npl[planar]
            tables = SubgridTables(zsub, area, nsub)
            tables.tlev, tables.tR = strip_tensor(tables, nodes, tris, cen, bed, manning, nlev=64, floor=args.tensor_floor, strip=strip, fall=plane[:, 1])
            if args.edge_breaks:
                ez, ein, ew = mixed_cells.edge_rows_breaks(domain, tables, edge_bed_no_channel_cells(bed, 5.0), edge_bed_no_channel_cells(manning), args.edge_nsub, clamp=~planar)
                print(f"==> Subfaces at the steps of the bed: {(ew > 0).sum(axis=1).mean():.1f} an edge on average, at most {args.edge_nsub}", flush=True)
            else:
                ez, ein = mixed_cells.edge_rows(domain, tables, edge_bed_no_channel_cells(bed, 5.0), edge_bed_no_channel_cells(manning), args.edge_nsub, clamp=~planar)
        elif chan_cells and not wide:
            ez, ein = edge_subface_beds(domain, tables, args.edge_nsub, ground_side(bed), ds=0.1, manning=ground_side(manning))
        else:
            ez, ein = edge_subface_beds(domain, tables, args.edge_nsub, edge_bed_no_channel_cells(bed, 5.0), ds=0.1,
                                        manning=edge_bed_no_channel_cells(manning))
        ezr = np.asarray(ez).reshape(n, 3, -1)
        vx, vy = nodes[tris][:, :, 0], nodes[tris][:, :, 1]
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            south = (np.abs(vy[:, j] - YS) < 1e-6) & (np.abs(vy[:, k] - YS) < 1e-6) & (np.maximum(vx[:, j], vx[:, k]) < XE + 1e-6)
            assert (ezr[south, i].min(axis=1) > 0.0).all(), "a southern bank edge is open below the ground"
        domain.set_quantity("friction", manning(cen[:, 0], cen[:, 1]), location="centroids")
        relief = tables.z[:, -1] - tables.z[:, 0]
        # ditches a cell holds or touches (its three vertices span them); more than one and the cell joins them
        ground = ~((cen[:, 0] > xb) | (cen[:, 1] < yb)) if chan_cells else np.ones(n, bool)
        kd = np.arange(1, int(SIDE / SPACING)) * SPACING
        held = ((kd[None, :] > vy.min(axis=1)[:, None] - 0.5 * WIDTH) & (kd[None, :] < vy.max(axis=1)[:, None] + 0.5 * WIDTH)).sum(axis=1)
        print(f"==> Ground cells holding 0 / 1 / 2 / more ditches: {[int(((held == m) & ground).sum()) for m in (0, 1, 2)] + [int(((held > 2) & ground).sum())]}", flush=True)
        print(f"==> Tables: {args.samples} samples a cell, {args.edge_nsub} subfaces an edge "
              f"({np.median(domain.edgelengths)/args.edge_nsub:.2f} m on the median edge); relief inside a cell 5/50/95% "
              f"{np.percentile(relief, [5, 50, 95]).round(2)} m" + (f"; strip tensor, friction form {args.tensor_form}, floor {args.tensor_floor:g}" if args.tensor else "; no tensor"),
              flush=True)
    else:
        domain.set_low_froude(args.low_froude)
        domain.set_tangential_upwind(not args.no_tangential_upwind)
        domain.set_quantity("elevation", bed(cen[:, 0], cen[:, 1]), location="centroids")
        domain.set_quantity("friction", manning(cen[:, 0], cen[:, 1]), location="centroids")
        domain.set_quantity("stage", np.maximum(elev.centroid_values, OUTLET), location="centroids")
    # the outlet level with the momentum let through: a Dirichlet boundary with no momentum backs the outlet up by 0.1 m
    outlet = anuga.Transmissive_n_momentum_zero_t_momentum_set_stage_boundary(domain, lambda t: OUTLET)
    if args.outlet == "dirichlet":
        outlet = anuga.Dirichlet_boundary([OUTLET, 0.0, 0.0])
    domain.set_boundary({"wall": anuga.Reflective_boundary(domain), "outlet": outlet})

    state = {"rate": args.rains[0] / 3.6e6}
    anuga.Rate_operator(domain, rate=lambda t: state["rate"])
    if sub:
        if args.var_tilt:
            assert args.planar, "--var-tilt: with --planar"
            tables = mixed_cells.tilt_tables(tables, nodes, tris, bed, manning, plane, args.samples, planar=planar)
        op = Subgrid_storage_operator(domain, tables, cap_min_fraction=0.0, cfl=0.5, conveyance_friction=True,
                                      edge_z=ez, cap_exponent=0.0, drain_limiter=True, edge_invn=ein,
                                      tensor=args.tensor, tensor_form=args.tensor_form)
        op.set_initial_level(np.maximum(tables.zmin, OUTLET))
        if args.mixed:
            mix = mixed_cells.Mixed_cells(domain, op, standard, np.tile([0.0, SLOPE], (n, 1)), slope_subgrid=args.slope_subgrid)
        if args.planar:
            mix = mixed_cells.Mixed_cells(domain, op, standard, plane, planar=planar, plane_c=plane_c,
                                          split=np.where(planar[:, None], [-1.0, 1.0], -1.0), tensor_full=True,
                                          widths=ew if args.edge_breaks else None, friction_form=args.planar_friction,
                                          split_rule=args.split_rule, split_relax=args.split_relax, vtilt=args.var_tilt, tilt_ramp=tuple(args.tilt_ramp))

    # discharge down each channel just before the corner: the mean over whole cells of the channel
    w, xm, ym = stage.centroid_values, domain.quantities["xmomentum"].centroid_values, domain.quantities["ymomentum"].centroid_values
    z = elev.centroid_values
    no_chan_cells = sub and args.no_channel_cells
    east = (cen[:, 0] > XE) & (cen[:, 1] > YS) & (cen[:, 1] < YS + 10.0)
    south = (cen[:, 1] < YS) & (cen[:, 0] < XE) & (cen[:, 0] > XE - 10.0)
    ground = (cen[:, 0] < XE) & (cen[:, 1] > YS)
    if wide:
        # a strip of cells wider than the channel: the southern channel's discharge is the x momentum of the strip
        # cells, each over the length of channel it holds, taken 2 to 6 cells before the corner (the cells next to
        # the corner read six times too much: their momentum is not the channel's alone). The eastern channel
        # brings the rest of the outflow.
        cls, cms = chord(nodes, tris, 1, 0.5 * CHANNEL)
        south = (cls > 0.0) & (cen[:, 1] < yb) & (cms < SIDE - 55.0) & (cms > SIDE - 155.0)
        assert cls[south].sum() > 75.0
        ground = (cen[:, 0] < xb) & (cen[:, 1] > yb)
    elif no_chan_cells:
        # no channel cells: the southern channel's discharge is the x momentum of the cells it runs through, each
        # over the length of channel it holds, taken west of the last column (which holds both channels). The
        # eastern channel brings the rest of the outflow.
        clen, cmid = chord(nodes, tris, 1, 0.5 * CHANNEL)
        south = (clen > 0.0) & (cmid > SIDE - 4.0 * args.cell) & (cmid < SIDE - 1.4 * args.cell)
        assert south.any() and clen[south].sum() > args.cell
        ground = np.ones(n, bool)
    else:
        assert east.any() and south.any()
    total = SIDE * SIDE
    qout_now = [0.0]
    # discharge in each channel at fixed sections, the same on every mesh that gives the channels cells or a strip
    # of their own: the momentum along the channel of the cells in a stretch, over the length of channel they hold
    # (a strip triangle with its base on the bank holds a fifth of the channel its neighbour does, so a mean over
    # cells by centroid jumps by 20% with the pattern of triangles). In a strip it includes the flow over the bank.
    # At 7.2 mm/h water leaves and rejoins the channels over their banks, so the split depends on the section.
    bands_e = [(5.0, 25.0), (25.0, 50.0), (50.0, 100.0), (100.0, 200.0), (200.0, 400.0)]            # along y
    bands_s = [(600.0, 800.0), (850.0, 950.0), (950.0, 990.0), (975.0, 990.0)]                       # along x
    sect_e, sect_s, sect_rows = [], [], []
    if chan_cells:
        (le, me), (ls, ms) = chord(nodes, tris, 0, SIDE - 0.5 * CHANNEL), chord(nodes, tris, 1, 0.5 * CHANNEL)
        sect_e = [np.flatnonzero((le > 0.0) & (cen[:, 1] > yb) & (me > a) & (me < b)) for a, b in bands_e]
        sect_s = [np.flatnonzero((ls > 0.0) & (cen[:, 0] < xb) & (ms > a) & (ms < b)) for a, b in bands_s]

    def sections():
        return ([-float((ym[i] * area[i]).sum() / le[i].sum()) for i in sect_e]
                + [float((xm[i] * area[i]).sum() / ls[i].sum()) for i in sect_s])

    def probe():
        if wide:
            qs = float((xm[south] * area[south]).sum() / cls[south].sum())
            return qout_now[0] - qs, qs, float(((w - z) * area).sum())
        if no_chan_cells:
            qs = float((xm[south] * area[south]).sum() / clen[south].sum())
            return qout_now[0] - qs, qs, float(((w - z) * area).sum())
        qe = -float((ym[east] * area[east]).sum() / area[east].sum()) * CHANNEL
        qs = float((xm[south] * area[south]).sum() / area[south].sum()) * CHANNEL
        return qe, qs, float(((w - z) * area).sum())

    if HOOK is not None:
        return HOOK(locals())
    rows, summary = [], []
    k, t_stage, b_prev, t_prev, nsteps, wall0 = 0, 0.0, 0.0, 0.0, 0, time.time()
    final = args.max_hours * 3600.0 * len(args.rains)
    for t in domain.evolve(yieldstep=args.yieldstep, finaltime=final):
        nsteps += domain.number_of_steps
        b = float(domain.get_boundary_flux_integral())
        qout = -(b - b_prev) / (t - t_prev) if t > t_prev else 0.0
        b_prev, t_prev = b, t
        qout_now[0] = qout
        qe, qs, vol = probe()
        rain = state["rate"] * total
        frac = qe / (qe + qs) if qe + qs > 0 else float("nan")
        rows.append([t, args.rains[k], nsteps, vol, rain, qout, qe, qs, frac, time.time() - wall0])
        sect_rows.append([t, args.rains[k], rain, qout] + sections())
        if abs(t / 1800.0 - round(t / 1800.0)) < 1e-9:
            print(f"   {t/3600:6.2f} h  rain {args.rains[k]:g} mm/h  steps {nsteps:9d}  held {vol:9.0f} m3  out/rain {qout/rain:6.3f}  "
                  f"east {qe:6.3f}  south {qs:6.3f} m3/s  east share {100*frac:5.1f}%  wall {time.time()-wall0:6.0f} s"
                  + (f"  alpha: planar cells at 0 / between / 1: {int((tables.alpha[tables.planar] <= 0).sum())} / "
                     f"{int(((tables.alpha > 0) & (tables.alpha < 1) & tables.planar).sum())} / {int((tables.alpha[tables.planar] >= 1).sum())}" if sub and args.var_tilt else ""), flush=True)
        if args.smoke:
            hh = w - z
            sp = np.hypot(xm, ym) / np.maximum(hh, 1e-3)
            i, j = int(np.nanargmax(hh)), int(np.nanargmax(sp))
            print(f"      t {t:6.0f} s  max depth {hh[i]:.3f} at ({cen[i,0]:.1f}, {cen[i,1]:.1f})  max speed {sp[j]:.2f} at ({cen[j,0]:.1f}, {cen[j,1]:.1f}) depth {hh[j]:.4f}"
                  f"  nan cells {int(np.isnan(w).sum())}", flush=True)
            for q in np.flatnonzero(np.isnan(w))[:8]:
                print(f"         nan cell {q} at ({cen[q,0]:.2f}, {cen[q,1]:.2f}) bed {z[q]:.3f} area {area[q]:.3f} nodes {nodes[tris[q]].round(2).tolist()}")
            if t >= args.smoke * 60.0:
                break
        last = [r for r in rows if r[1] == args.rains[k] and r[0] > t_stage][-6:]
        steady = (len(last) == 6 and t - t_stage >= args.min_hours * 3600.0
                  and all(abs(r[5] / r[4] - 1.0) < args.tol for r in last)
                  and np.ptp([r[8] for r in last]) < 0.002)
        if steady or t - t_stage >= args.max_hours * 3600.0 - 1e-6:
            la = np.array(last)
            summary.append(dict(rain_mm_h=args.rains[k], steady=bool(steady), hours=(t - t_stage) / 3600.0,
                                out_over_rain=float((la[:, 5] / la[:, 4]).mean()), east_m3s=float(la[:, 6].mean()),
                                south_m3s=float(la[:, 7].mean()), east_share=float(la[:, 6].mean() / (la[:, 6].mean() + la[:, 7].mean())),
                                held_m3=vol, ground_depth_mm=float(1000 * ((w - z) * area)[ground].sum() / area[ground].sum())))
            if sub and standard.any():
                summary[-1]["standard_depth_mm"] = float(1000 * ((w - z) * area)[standard].sum() / area[standard].sum())
            if sub and args.var_tilt:
                al = tables.alpha[tables.planar]
                summary[-1].update(alpha_planar_cells=int(len(al)), alpha_at_0=int((al <= 0).sum()), alpha_at_1=int((al >= 1).sum()), alpha_mean=float(al.mean()))
                np.save(outdir / f"alpha_{args.rains[k]:g}.npy", tables.alpha.copy())
            s = summary[-1]
            print(f"==> {args.rains[k]:g} mm/h: {'steady' if steady else 'NOT steady'} after {s['hours']:.2f} h; outflow/rain "
                  f"{s['out_over_rain']:.3f}; east share {100*s['east_share']:.1f}%", flush=True)
            np.savez_compressed(outdir / f"state_{args.rains[k]:g}.npz", x=cen[:, 0], y=cen[:, 1], area=area,
                                stage=w.copy(), elevation=z.copy(), xmom=xm.copy(), ymom=ym.copy(),
                                **(dict(inflow=domain._subgrid_slot_flux[:, 0].reshape(n, 3).copy(), neighbours=domain.neighbours.copy(),
                                        nodes=nodes, tris=tris) if getattr(domain, "_subgrid_slot_flux", None) is not None else {}))
            refstate = args.out / "ref" / f"state_{args.rains[k]:g}.npz"
            if sub and refstate.exists() and getattr(domain, "_subgrid_slot_flux", None) is not None and not args.flat:
                sc = ditch_score(outdir / f"state_{args.rains[k]:g}.npz", refstate, outdir / f"alpha_{args.rains[k]:g}.npy" if args.var_tilt else None)
                summary[-1]["ditch_score"] = {g: sc[g] for g in ("free", "backed", "wall")}
                print(f"==> {args.rains[k]:g} mm/h ditch depths: {ditch_score_line(sc)}", flush=True)
            k += 1
            if k == len(args.rains):
                break
            t_stage = t
            state["rate"] = args.rains[k] / 3.6e6
    with open(outdir / "series.csv", "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["t_s", "rain_mm_h", "steps", "held_m3", "rain_m3s", "outflow_m3s", "east_m3s", "south_m3s", "east_share", "wall_s"])
        cw.writerows(rows)
    if chan_cells:
        with open(outdir / "sections.csv", "w", newline="") as f:
            cw = csv.writer(f)
            cw.writerow(["t_s", "rain_mm_h", "rain_m3s", "outflow_m3s"] + [f"east_y{a:g}-{b:g}" for a, b in bands_e]
                        + [f"south_x{a:g}-{b:g}" for a, b in bands_s])
            cw.writerows(sect_rows)
    json.dump(dict(name=name, ncell=int(n), steps=int(nsteps), wall_s=time.time() - wall0, mode=args.mode,
                   args={a: (str(v) if isinstance(v, Path) else v) for a, v in vars(args).items()}, stages=summary),
              open(outdir / "summary.json", "w"), indent=1)
    if sub and _mc_cap():
        g0 = ~((cen[:, 0] > xb) | (cen[:, 1] < yb))
        mix.cap_report({"ground cells holding no ditch": g0 & (held == 0), "ground cells holding a ditch": g0 & (held > 0),
                        "east strip cells with a ditch stub": (cen[:, 0] > xb) & (cen[:, 1] > yb) & (held > 0),
                        "east strip cells without": (cen[:, 0] > xb) & (cen[:, 1] > yb) & (held == 0),
                        "south strip and corner cells": cen[:, 1] < yb})
    print(f"==> Done: {nsteps:,} steps in {time.time()-wall0:,.0f} s; {outdir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
