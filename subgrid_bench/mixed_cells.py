"""Mixed cells (#508, experiment): standard second-order cells and subgrid cells in one mesh.

A subgrid cell has one level, a pool. Down a slope where the ground falls further across a cell than the water is
deep, the pools step down from cell to cell and the mass flux of the central scheme passes water on the step alone
(sheet_slope_split.py). ANUGA's standard cell does not have the step: it takes a depth and a stage to each edge,
and in uniform flow the two sides of an edge then agree.

Here a cell is one or the other:

  standard   a plane. Storage V = A h, the bed at the centroid. Stage and depth go to the edges with a limited
             gradient each, from the neighbours the cell is connected to; the bed at an edge is edge stage minus
             edge depth, as in the standard solver. The discharge is the cell's own (first order).
  subgrid    a table of the bed inside the cell and the true bed along each edge. One level (first order), or with
             slope_subgrid a sloping level: the stage goes to the edges with a limited gradient and the bed stays
             where it is.
  planar     a subgrid cell with a reference plane, the ground the cell's features are cut into (fit_planes).
             Storage and the beds along the edges are the subgrid cell's. Stage, and depth above the plane, go to
             the edges with a limited gradient each, as in a standard cell, and the plane at an edge is edge stage
             minus edge depth; every subface keeps its own bed below or above the plane. A standard cell is the
             planar cell with nothing cut into it. Its tables are for a surface parallel to the plane
             (planar_samples), so a neighbour it is not connected to counts as standing on the plane at this
             cell's depth, and while the water is below the plane (in the ditch alone) the surface is parallel to
             the plane and gravity along it is left out, as for a level pool.

mixed_flux.c computes every edge the same way, subface by subface, so an edge between the two kinds needs no rule
of its own. Compute mode legacy, Euler steps (DE0) only.

    python mixed_cells.py --check        the kernel against the production subgrid kernel, all cells subgrid
"""
import ctypes
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


# Settings of 2026-12-04. KC_FLOOR is a module setting the runners set from --kc-floor; the guard is a diagnostic from the environment, off by default:
# KC_FLOOR f (--kc-floor)  variable-tilt cells: the planar table's conveyance is never less than f times the conveyance of the
#                    cell's own storage samples at the same state (the table has m samples, the storage m * over: with
#                    the water below the table's lowest sample its conveyance was 0 and the conveyance share of the
#                    edge kernel, neff = h^(5/3) / kc, gave subface velocities of 1e3 to 1e6 m/s)
# MIXED_NEFF_GUARD 1 neff no more than the largest Manning n of the cell's samples (kc >= h^(5/3) / n_max for any
#                    consistent table, by Jensen); Mixed_cells.neff_bound counts the wet cells it changed
# TILT_SHEET (--tilt-sheet, 2026-12-04, off by default): a variable-tilt cell "holds a sheet" when its water surface
#   reaches its plane somewhere in the cell, (w - plane_c) > (1 - alpha) x (lowest rise of the plane in the cell).
#   1: a cell that holds no sheet (its water lies in a channel below its plane) takes no one-sided neighbour for
#      alpha (a neighbour with water over the shared edge on one side only); neighbours connected on both sides stay
#   2: such a cell has alpha 0 outright
#   3: as 2, and "holds a sheet" means the water above the plane is more than min_sub deep on average over the cell
#      (a pool in one corner that just reaches the plane there is not a sheet)
TILT_SHEET = 0
ALPHA_CONNECT = int(os.environ.get("MIXED_ALPHA_CONNECT", "0"))   # 2026-12-15: see Mixed_cells.edges_tilt
# TILT_OVER, TILT_STORE (--tilt-over, --tilt-store, 2026-12-05; store 2 the default since 2026-12-06, over 0: the sample count as it was), the
#   storage study. TILT_OVER k: the variable-tilt cell's storage from m * k samples a cell in place of m * 64 (the
#   planar table P, its tensor and the edge rows are not touched). TILT_STORE (Tilt_tables_lean):
#   1: sample arrays for the planar cells only (the others never read theirs), built a block of cells at a time,
#      and no copy of the bed in the surface's frame. The same numbers as store 0, bit for bit.
#   2: as 1, and the unsorted samples are not kept: the cells between alpha 0 and 1 are read from the full-tilt
#      sorted arrays (tilt_invert_s). The same but for the order of the sums (rounding).
TILT_OVER = 0
TILT_STORE = 2          # the default since 2026-12-06 (Stephen, relayed); 0: the tables as they were
SETUP_BLOCK = 2000          # TILT_STORE 1, 2: planar_samples and fit_planes_ground this many cells at a time
SHEET_SLOW = bool(int(os.environ.get("MIXED_SHEET_SLOW", "0")))       # mode 3 by a pass over every sample (the first form, for checks)
# EDGE_CAP (--edge-cap, 2026-12-04, off by default): the discharge a side sends through an edge is at most
#   |q| x area / inradius (mixed_flux.c, mixed_edge_cap). 1: applied; 2: counted only (Mixed_cells.cap_report)
EDGE_CAP = 0
WALL_MIRROR = "normal"   # "normal": the image of a boundary cell is across the wall's line (2026-12-05; the default since then, Stephen; the runners set it from --wall-mirror; "point": through the middle of the edge, as before)
# DITCH_SLOPE (--ditch-slope, 2026-12-05, off by default; an experiment, Stephen): the water of a variable-tilt cell that
#   holds a ditch slopes along the ditch (Mixed_cells.direction) by the share (1 - alpha) of the cell that has one
#   level. "Holds a ditch": a subface of one of its edges lies more than DITCH_DROP below the cell's plane there.
#   The slope is the least-squares slope of the levels of the neighbours the cell is connected to, along the ditch
#   alone (through the cell's own level), limited so that the levels at those edges stay within the neighbours'.
#   It moves the levels at the edges (and along them), and the cell feels gravity along it, g V G; the beds at the
#   edges and the storage stay as they are. Without it each such cell has one level and the flux's
#   level-difference term carries 14 to 35% of a free ditch's discharge across the steps (board item 13).
#   1: every such cell; 2: only while its water is below its plane (no slope in a pond)
#   3, 4 (2026-12-05 evening): as 1, 2 with the ditch's direction from the cell's own bed, not Mixed_cells.direction.
#      The storage samples more than DITCH_DROP below the cell's ground (the median of the bed in the plane's frame)
#      are "the low ground"; its direction is the principal axis of their positions, its elongation the ratio of
#      the two principal spreads. "Holds a ditch": as above (a low subface on an edge) AND the low ground is at
#      most half the cell AND its elongation is at least DITCH_ELONG (a ditch or a channel across the cell; a bank,
#      where one side of the cell is low, is about 1 to 2 and is not marked).
#   5 (2026-12-06): as 4, and only the neighbours along the ditch take part: a neighbour counts when the edge to it
#      has a low subface AND it lies within 45 degrees of the ditch's direction (|along| >= DITCH_ALONG x distance).
#      A cell with no such neighbour is not marked. (Forms 3, 4 on the valley: the 48 cells still marked hold a
#      strip of the river's margin along one edge; the river cell across that edge, 0.2 to 0.6 m higher in level
#      and nearly square to the direction, gave a film cell a large slope.)
DITCH_SLOPE = 0
DITCH_DROP = 0.1
DITCH_ELONG = 3.0
DITCH_ALONG = 0.7


def ditch_axis(x, y, c1):
    """For DITCH_SLOPE 3, 4. x, y, c1 (cells, samples): positions and the bed in the plane's frame. Returns the unit
    direction of the low ground (cells, 2), its elongation and its share of the samples."""
    low = c1 < np.median(c1, axis=1)[:, None] - DITCH_DROP
    cnt = low.sum(axis=1)
    c = np.maximum(cnt, 1)
    dx = np.where(low, x - (x * low).sum(axis=1, keepdims=True) / c[:, None], 0.0)
    dy = np.where(low, y - (y * low).sum(axis=1, keepdims=True) / c[:, None], 0.0)
    cov = np.stack([np.stack([(dx * dx).sum(axis=1), (dx * dy).sum(axis=1)], axis=1), np.stack([(dx * dy).sum(axis=1), (dy * dy).sum(axis=1)], axis=1)], axis=1) / c[:, None, None]
    val, vec = np.linalg.eigh(cov)
    ok = cnt >= 4
    direction = np.where(ok[:, None], vec[:, :, 1], [1.0, 0.0])
    elong = np.where(ok, np.sqrt(np.maximum(val[:, 1], 0.0) / np.maximum(val[:, 0], 1.0e-12)), 0.0)
    return direction, elong, cnt / c1.shape[1]
KC_SLOW = bool(int(os.environ.get("MIXED_KC_SLOW", "0")))   # the floor's pass sample by sample, as before 2026-12-05 (a check on the grouped form)
KC_FLOOR = 1.0            # the default since 2026-12-05 (Stephen; 0.5 from 2026-12-04); the runners set it from --kc-floor (0: off) before the tables are built
NEFF_GUARD = bool(int(os.environ.get("MIXED_NEFF_GUARD", "0")))


def library():
    """mixed_flux.c, built beside it when the source is newer."""
    src, lib = HERE / "mixed_flux.c", HERE / "mixed_flux.so"
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        tmp = lib.with_suffix(f".{os.getpid()}.so")              # then renamed: a run that has the old one loaded keeps it
        subprocess.run(["gcc", "-O3", "-fopenmp", "-foffload=disable", "-shared", "-fPIC", "-I", str(ROOT / "anuga/shallow_water/gpu"),
                        "-I", str(ROOT / "anuga/utilities"), str(src), "-o", str(tmp), "-lm"], check=True)
        os.replace(tmp, lib)
    dll = ctypes.CDLL(str(lib))
    ctypes.c_int64.in_dll(dll, "mixed_debug").value = int(os.environ.get("MIXED_DEBUG", "0"))      # diagnostics only
    ctypes.c_int64.in_dll(dll, "mixed_probe_cell").value = int(os.environ.get("MIXED_PROBE_CELL", "-1"))
    ctypes.c_double.in_dll(dll, "mixed_probe_speed").value = float(os.environ.get("MIXED_PROBE_SPEED", "1e300"))
    ctypes.c_int64.in_dll(dll, "mixed_edge_cap").value = int(EDGE_CAP)
    f = dll.mixed_fluxes
    f.dll = dll
    dbl = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    f.restype = ctypes.c_double
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    f.argtypes = ([ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_int64] + [dbl] * 8 + [i64] * 2
                  + [dbl] * 6 + [u8] + [dbl] * 10 + [dbl, u8, dbl, dbl] + [dbl] * 2 + [dbl] * 6 + [ctypes.POINTER(ctypes.c_double)])
    return f


def blend_library():
    """blend_eta of mixed_flux.c (built by library())."""
    library()
    f = ctypes.CDLL(str(HERE / "mixed_flux.so")).blend_eta
    dbl = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    f.restype = None
    f.argtypes = [ctypes.c_int64, ctypes.c_int64] + [dbl] * 7
    return f


class Blend_tables:
    """The tables of cells that are part level pool and part planar sheet (experiment, option 1 of 2026-12-03).

    theta (n,) in [0, 1]: 0 is the cell with one level, 1 the planar cell. P: the planar tables (planar_samples:
    the bed less the rise of the cell's plane from its centroid; with the tensor tables). L: the level tables of the
    same cells (cell_samples: the bed itself). Both are functions of eta, the level of the water surface at the
    cell's centroid: a level surface in L, a surface parallel to the plane in P. The cell's surface has theta times
    the plane's tilt, and its storage and conveyance are

        V(eta) = (1 - theta) V_L(eta) + theta V_P(eta),      Kc(eta) = (1 - theta) Kc_L(eta) + theta Kc_P(eta)

    (the storage is exact at theta 0 and 1, and for any theta once the cell is wet all over, where both are
    A (eta - mean bed)). The level part conveys the same in every direction, as the cell with one level does, and
    the planar part by P's tensor ratio at eta: K = (1 - theta) Kc_L I + theta Kc_P R_P (Mixed_cells.tensor_friction).
    The conserved quantity is the mean depth h = V / A; eta(h) is its inverse at the theta of the step, so a change
    of theta moves the level and not the volume. Cells where the two tables are the
    same (not planar) are not affected by theta.

    theta is one step behind: Mixed_cells.tensor_friction sets theta_next from the state at the end of a step and
    eta(), the first table call of the next step's update, takes it up, so the storage, the tilt of the levels at
    the edges and the gravity of one step use one theta. Everything not defined here is P's."""

    def __init__(self, P, L):
        assert P.z.shape == L.z.shape and P.sill is None and L.sill is None and P.extra is None
        self.P, self.L = P, L
        n = len(P.area)
        self.theta, self.theta_next = np.zeros(n), np.zeros(n)
        self.fn = blend_library()
        self.arr = [np.ascontiguousarray(a, dtype=float) for a in (L.z, L.S, P.z, P.S)]

    def __getattr__(self, name):
        return getattr(self.__dict__["P"], name)

    @property
    def zmin(self):
        """The level of the empty cell."""
        th = self.theta
        return np.where(th >= 1.0, self.P.zmin, np.where(th <= 0.0, self.L.zmin, np.minimum(self.L.zmin, self.P.zmin)))

    @property
    def z(self):
        """Only the lowest bed, (n, 1): the operator's speed cap takes the deepest depth from it."""
        return self.zmin[:, None]

    def depth(self, eta):
        return (1.0 - self.theta) * self.L.depth(eta) + self.theta * self.P.depth(eta)

    def volume(self, eta):
        return self.depth(eta) * self.area

    def eta(self, h):
        self.theta[:] = self.theta_next
        h = np.ascontiguousarray(np.maximum(np.asarray(h, dtype=float), 0.0))
        out = np.empty(len(h))
        self.fn(len(h), self.P.z.shape[1], *self.arr, self.theta, h, out)
        return out

    def conveyance(self, eta):
        self.parts = (eta, float(np.sum(eta)), self.L.conveyance(eta), self.P.conveyance(eta))   # kept for the friction
        return (1.0 - self.theta) * self.parts[2] + self.theta * self.parts[3]

    def conveyance_parts(self, eta):
        c = getattr(self, "parts", None)
        if c is None or c[0] is not eta or c[1] != float(np.sum(eta)):
            self.conveyance(eta)
        return self.parts[2], self.parts[3]

    def wet_area(self, eta):
        return (1.0 - self.theta) * self.L.wet_area(eta) + self.theta * self.P.wet_area(eta)

    def effective_manning(self, eta, h, n_dry, kc=None):
        kc = self.conveyance(eta) if kc is None else kc
        ok = (kc > 0.0) & (h > 0.0)
        out = np.array(n_dry, dtype=float, copy=True)
        out[ok] = h[ok] ** (5.0 / 3.0) / kc[ok]
        return out


def pool_library():
    """pool_invert and pool_volume of mixed_flux.c (built by library())."""
    library()
    dll = ctypes.CDLL(str(HERE / "mixed_flux.so"))
    dbl = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    f, g = dll.pool_invert, dll.pool_volume
    f.restype = g.restype = None
    f.argtypes = [ctypes.c_int64, ctypes.c_int64] + [dbl] * 11 + [i64, dbl]
    g.argtypes = [ctypes.c_int64, ctypes.c_int64] + [dbl] * 5
    return f, g


class Pool_tables:
    """The tables of pool-and-sheet cells (experiment of 2026-12-03). The water surface in a cell is the higher of
    a level pool at the tailwater T and a sheet parallel to the cell's plane at the level es at the centroid:

        surface(x) = max(T, es + rise(x)),      mean depth = mean over the samples of max(surface - bed, 0).

    Given the mean depth h and T (one step behind: Mixed_cells.compute_fluxes sets T_next, eta() takes it up):
        kind 0   h <= d_level(T): a pool alone at its own level pl <= T; no sheet
        kind 2   pool at T and the sheet that holds the rest
        kind 1   the sheet alone: no tailwater (T_next -1e30), or the pool lies under the sheet everywhere
    The storage is taken from the cell's own samples, m * over points with the bed and the rise of the plane kept
    together, not from the tables (whose groups of samples are sorted differently for the level and planar frames).
    Fully wet it equals both tables. P (planar) and L (level) give the conveyance: Kc = (1 - phi) Kc_L(pl) +
    phi Kc_P(es), phi the share of the volume in the columns whose top is the sheet (the volume gravity acts on
    along the sheet); `theta` is phi, so the friction is the blend's. Cells not in `planar` are pools alone always.
    Everything not defined here is P's."""

    def __init__(self, P, L, nodes, tris, bed, plane, planar, m, over=64):
        from ditch_plane import halton
        self.P, self.L = P, L
        n = len(P.area)
        M = m * over
        u, v = halton(M, 2), halton(M, 3)
        flip = u + v > 1.0
        u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
        A, B, C = (nodes[tris[:, i]] for i in range(3))
        cen = (A + B + C) / 3.0
        x = A[:, None, 0] + u * (B - A)[:, None, 0] + v * (C - A)[:, None, 0]
        y = A[:, None, 1] + u * (B - A)[:, None, 1] + v * (C - A)[:, None, 1]
        b = bed(x, y)
        r = np.where(np.asarray(planar, bool)[:, None], plane[:, None, 0] * (x - cen[:, None, 0]) + plane[:, None, 1] * (y - cen[:, None, 1]), 0.0)
        c = np.ascontiguousarray
        self.pb, self.pr = c(b), c(r)
        self.bS = c(np.sort(b, axis=1)); self.bP = c(np.cumsum(self.bS, axis=1))
        self.zS = c(np.sort(b - r, axis=1)); self.zP = c(np.cumsum(self.zS, axis=1))
        self.M = M
        self.planar = np.asarray(planar, bool).copy()
        self.raw_min = self.bS[:, 0].copy()
        self.T, self.T_next = np.full(n, 1.0e30), np.full(n, 1.0e30)
        self.pl, self.es, self.vs = self.raw_min.copy(), np.full(n, -1.0e30), np.zeros(n)
        self.kind = np.zeros(n, np.int64)
        self.lev = self.raw_min.copy()            # the level of each cell's water as a pool alone
        self.theta = np.zeros(n)                  # phi
        self.start = "level"                      # what depth() means before the first step: "level" or "sheet"
        self.counts = np.zeros(4)                 # steps; cell-steps of kind 0, 1, 2 (wet cells)
        self.flips = 0                            # cell-steps where the kind changed
        self.fn, self.vol = pool_library()

    def __getattr__(self, name):
        return getattr(self.__dict__["P"], name)

    @property
    def zmin(self):
        return self.raw_min if self.start == "level" else self.zS[:, 0]

    @property
    def z(self):
        return self.raw_min[:, None]

    def depth(self, eta):
        """For the initial level only: a pool at eta ("level") or a sheet at eta in the plane's frame ("sheet")."""
        eta = np.ascontiguousarray(eta, dtype=float)
        out = np.empty(len(eta))
        if self.start == "level":
            self.vol(len(eta), self.M, self.pb, self.pr, eta, np.full(len(eta), -1.0e30), out)
            self.kind[:], self.pl[:], self.es[:], self.vs[:], self.theta[:] = 0, eta, -1.0e30, 0.0, 0.0
            self.lev[:] = eta
            self.T_next[:] = 1.0e30
        else:
            self.vol(len(eta), self.M, self.pb, self.pr, np.full(len(eta), -1.0e30), eta, out)
            self.kind[:], self.pl[:], self.es[:], self.vs[:], self.theta[:] = 1, -1.0e30, eta, out, 1.0
            self.fn(len(eta), self.M, self.bS, self.bP, self.zS, self.zP, self.pb, self.pr, np.full(len(eta), 1.0e30), out, np.empty(len(eta)), np.empty(len(eta)), np.empty(len(eta)),
                    np.empty(len(eta), np.int64), self.lev)
            self.T_next[:] = -1.0e30
        self.sheet = self.kind > 0
        return out

    def volume(self, eta):
        return self.depth(eta) * self.area

    def eta(self, h):
        h = np.ascontiguousarray(np.maximum(np.asarray(h, dtype=float), 0.0))
        self.T[:] = np.where(self.planar, self.T_next, 1.0e30)
        old = self.kind.copy()
        self.fn(len(h), self.M, self.bS, self.bP, self.zS, self.zP, self.pb, self.pr, self.T, h, self.pl, self.es, self.vs, self.kind, self.lev)
        wet = h > 1.0e-5
        self.theta[:] = np.where(self.kind == 0, 0.0, np.where(self.kind == 1, 1.0, self.vs / np.maximum(h, 1.0e-300)))
        self.counts += [1.0, (wet & (self.kind == 0)).sum(), (wet & (self.kind == 1)).sum(), (wet & (self.kind == 2)).sum()]
        self.flips += int((wet & (old != self.kind)).sum())
        self.sheet = self.kind > 0
        # the level at the centroid: the stage
        return np.where(self.sheet, np.maximum(self.es, np.where(self.kind == 2, self.pl, -1.0e30)), self.pl)

    def levels(self):
        """(level for the level table, level for the planar table), each kept inside its table."""
        return (np.where(self.kind == 1, self.L.zmin, np.maximum(self.pl, self.L.zmin)),
                np.where(self.kind == 0, self.P.zmin, np.maximum(self.es, self.P.zmin)))

    def conveyance(self, eta):
        a, b = self.levels()
        self.parts = (self.L.conveyance(a), self.P.conveyance(b))
        return (1.0 - self.theta) * self.parts[0] + self.theta * self.parts[1]

    def conveyance_parts(self, eta):
        return self.parts

    def wet_area(self, eta):
        return self.area

    def effective_manning(self, eta, h, n_dry, kc=None):
        kc = self.conveyance(eta) if kc is None else kc
        ok = (kc > 0.0) & (h > 0.0)
        out = np.array(n_dry, dtype=float, copy=True)
        out[ok] = h[ok] ** (5.0 / 3.0) / kc[ok]
        return out


def tilt_library():
    """tilt_invert of mixed_flux.c (built by library())."""
    library()
    dll = ctypes.CDLL(str(HERE / "mixed_flux.so"))
    dbl = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    f = dll.tilt_invert
    f.restype = None
    f.argtypes = [ctypes.c_int64, ctypes.c_int64] + [dbl] * 11
    return f


class Tilt_tables:
    """The tables of variable-tilt cells (experiment of 2026-12-03). The water surface in a cell is a plane through
    the level w at the centroid with the gradient alpha * (gradient of the cell's reference plane), alpha in [0, 1]:

        surface(x) = w + alpha * rise(x),      mean depth = mean over the samples of max(surface - bed, 0).

    alpha 0 is the cell with one level, alpha 1 the planar cell. alpha is one step behind: Mixed_cells.edges sets
    alpha_next from the levels of the cell and its neighbours, eta() takes it up. The storage and the conveyance
    are taken from the cell's own samples (m * over points, bed and rise kept together): in the frame of the tilted
    surface the bed is  bed - alpha * rise.  wl = w + alpha * (mean rise over the wet samples) is the mean level of
    the water where there is water: at a given volume it does not move, to first order, when alpha does, and it is
    the level the gradients are taken from (the level at a dry centroid is an extrapolation that does).
    P (the planar tables) gives the conveyance tensor's shape and everything not defined here. The cells not in
    `planar` keep P's own storage and conveyance (cells with one level, as they were)."""

    def __init__(self, P, nodes, tris, bed, manning, plane, m, over=64, planar=None):
        from ditch_plane import halton
        self.P = P
        n = len(P.area)
        self.planar = np.ones(n, bool) if planar is None else np.asarray(planar, bool).copy()
        M = m * over
        u, v = halton(M, 2), halton(M, 3)
        flip = u + v > 1.0
        u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
        A, B, C = (nodes[tris[:, i]] for i in range(3))
        cen = (A + B + C) / 3.0
        x = A[:, None, 0] + u * (B - A)[:, None, 0] + v * (C - A)[:, None, 0]
        y = A[:, None, 1] + u * (B - A)[:, None, 1] + v * (C - A)[:, None, 1]
        self.pb = np.ascontiguousarray(bed(x, y))
        self.pr = np.ascontiguousarray(np.where(self.planar[:, None], plane[:, None, 0] * (x - cen[:, None, 0]) + plane[:, None, 1] * (y - cen[:, None, 1]), 0.0))
        self.pin = np.ascontiguousarray(1.0 / manning(x, y))
        self.M = M
        self.pr0 = self.pr.mean(axis=1)
        if DITCH_SLOPE >= 3:
            self.ditch_dir, self.ditch_elong, self.ditch_share = ditch_axis(x, y, self.pb - self.pr)
        # alpha 0 and alpha 1: the samples sorted once in each frame (tilt_sorted)
        def running(a):
            return np.ascontiguousarray(np.concatenate([np.zeros((n, 1)), np.cumsum(a, axis=1)], axis=1))
        o = np.argsort(self.pb, axis=1)
        self.s0 = np.ascontiguousarray(np.take_along_axis(self.pb, o, axis=1))
        self.S0, self.in0 = running(self.s0), np.ascontiguousarray(np.take_along_axis(self.pin, o, axis=1))
        c1 = self.pb - self.pr                     # full tilt: the bed in the surface's frame
        o = np.argsort(c1, axis=1)
        self.s1 = np.ascontiguousarray(np.take_along_axis(c1, o, axis=1))
        self.S1, self.R1 = running(self.s1), running(np.take_along_axis(self.pr, o, axis=1))
        self.in1 = np.ascontiguousarray(np.take_along_axis(self.pin, o, axis=1)) if KC_FLOOR > 0.0 else None
        self.ks1 = np.zeros(n)
        self.kb = None
        if KC_FLOOR > 0.0 and not KC_SLOW:
            # the samples of full tilt in groups, for the floor's pass (tilt_kbins): a new group every g samples and
            # wherever the level steps by more than 5 mm (a wall: its two sides must not share a group)
            library()
            g = max(M // 256, 8)
            brk = np.zeros((n, M), bool)
            brk[:, ::g] = True
            brk[:, 1:] |= np.diff(self.s1, axis=1) > 5.0e-3
            nb = brk.sum(axis=1)
            nbmax = int(nb.max())
            bid = np.cumsum(brk, axis=1) - 1 + nbmax * np.arange(n)[:, None]
            bw = np.bincount(bid.ravel(), weights=self.in1.ravel(), minlength=n * nbmax)
            bc = np.bincount(bid.ravel(), weights=(self.in1 * self.s1).ravel(), minlength=n * nbmax) / np.maximum(bw, 1.0e-300)
            bv = np.bincount(bid.ravel(), weights=(self.in1 * (self.s1 - bc[bid]) ** 2).ravel(), minlength=n * nbmax)
            bstart = np.full((n, nbmax + 1), M, np.int64)
            rows, cols = np.nonzero(brk)
            bstart[rows, (np.cumsum(brk, axis=1) - 1)[rows, cols]] = cols
            self.kb = (nbmax, np.ascontiguousarray(bstart), np.ascontiguousarray(bc.reshape(n, nbmax)), np.ascontiguousarray(bw.reshape(n, nbmax)), np.ascontiguousarray(nb.astype(np.int64)), np.ascontiguousarray(bv.reshape(n, nbmax)))
            self.fk = ctypes.CDLL(str(HERE / "mixed_flux.so")).tilt_kbins
            d_, u8_, i8_ = (np.ctypeslib.ndpointer(dtype=t, flags="C_CONTIGUOUS") for t in (np.float64, np.uint8, np.int64))
            self.fk.restype = None
            self.fk.argtypes = [ctypes.c_int64, ctypes.c_int64, d_, d_, ctypes.c_int64, i8_, d_, d_, d_, i8_, u8_, ctypes.c_int64, d_, d_, d_]
            del brk, bid, rows, cols
        self.pinmax = None
        self.kc_tilted = 0                        # wet cell-steps with alpha above 0 (where the floor could act)
        self.kc_floored = 0                       # cell-steps where the floor set the planar table's conveyance
        del c1, o
        self.fs = ctypes.CDLL(str(HERE / "mixed_flux.so")).tilt_sorted
        dbl, u8 = (np.ctypeslib.ndpointer(dtype=t, flags="C_CONTIGUOUS") for t in (np.float64, np.uint8))
        self.fs.restype = None
        self.fs.argtypes = [ctypes.c_int64, ctypes.c_int64] + [dbl] * 4 + [u8, ctypes.c_int64, ctypes.c_int64] + [dbl] * 5
        self.rs = np.zeros(n)
        self.alpha, self.alpha_next = np.zeros(n), np.zeros(n)
        self.fixed = None                         # diagnostics: alpha held at this value (0: level cells, 1: planar)
        self.mwr, self.wl, self.w = np.zeros(n), np.zeros(n), np.zeros(n)
        self.kc, self.frac = np.zeros(n), np.zeros(n)
        self.fn = tilt_library()
        self.other = ~self.planar
        self._frame()
        self.w[:] = self.zmin_now
        self.wl[:] = self.zmin_now
        self.stat = np.zeros(4)                   # steps; sum of the mean alpha, of the mean |change| in wet cells; largest change

    def __getattr__(self, name):
        return getattr(self.__dict__["P"], name)

    def _frame(self):
        self.c = self.pb - self.alpha[:, None] * self.pr          # the bed in the frame of the tilted surface (depth() only)
        self.zmin_now = np.where(self.planar, self.c.min(axis=1), self.P.zmin)

    @property
    def theta(self):
        """For the friction: K = (1 - theta) kraw I + theta kp R (kraw from the samples, kp and R the planar table's). The other cells keep their own tensor."""
        return np.where(self.planar, self.alpha, 1.0)

    @property
    def zmin(self):
        return self.zmin_now

    @property
    def z(self):
        return self.zmin_now[:, None]

    def _wet(self, w):
        d = np.maximum(w[:, None] - self.c, 0.0)
        wet = d > 0.0
        cnt = wet.sum(axis=1)
        # less the mean rise of all the samples (not quite zero: the samples' mean place is not quite the centroid)
        self.mwr[:] = np.where(cnt > 0, (self.pr * wet).sum(axis=1) / np.maximum(cnt, 1) - self.pr0, 0.0)
        self.wl[:] = w + self.alpha * self.mwr
        self.w[:] = w
        self.kc[:] = (d ** (5.0 / 3.0) * self.pin).mean(axis=1)
        self.frac[:] = cnt / self.M
        self.zmin_now[self.other] = self.P.zmin[self.other]
        self._conveyance()
        return d

    def depth(self, eta):
        """For the initial level: the mean depth at the level eta at the centroid, with the alpha set beforehand."""
        self.alpha_next[:] = self.alpha
        self._frame()
        eta = np.asarray(eta, dtype=float)
        return np.where(self.planar, self._wet(eta).mean(axis=1), self.P.depth(eta))

    def volume(self, eta):
        return self.depth(eta) * self.area

    def eta(self, h):
        h = np.maximum(np.asarray(h, dtype=float), 0.0)
        new = self.alpha_next if self.fixed is None else np.full(len(h), float(self.fixed))
        wet = h > 1.0e-5
        if wet.any():
            ch = np.abs(new - self.alpha)[wet]
            self.stat[:3] += [1.0, new[wet].mean(), ch.mean()]
            self.stat[3] = max(self.stat[3], ch.max())
        self.alpha[:] = np.where(self.planar, new, 0.0)
        h = np.ascontiguousarray(h)
        # alpha 0 and alpha 1 from the sorted samples; the kernel that reads every sample for the cells between
        # (it read 1.6 GB a step on the ditch plane: 27 ms a step against 3)
        a0, a1 = self.planar & (self.alpha <= 0.0), self.planar & (self.alpha >= 1.0)
        self.fn(len(h), self.M, self.pb, self.pr, self.pin, self.pr0, self.alpha, np.where(self.planar & ~a0 & ~a1, h, -1.0), self.w, self.mwr, self.kc, self.frac, self.zmin_now)
        self.fs(len(h), self.M, self.s0, self.S0, self.S0, self.in0, np.ascontiguousarray(a0, dtype=np.uint8), 0, 1, h, self.w, self.rs, self.kc, self.frac)
        self.fs(len(h), self.M, self.s1, self.S1, self.R1, self.s1, np.ascontiguousarray(a1, dtype=np.uint8), 1, 0, h, self.w, self.rs, self.kc, self.frac)
        self.mwr[a0], self.zmin_now[a0] = 0.0, self.s0[a0, 0]
        self.mwr[a1], self.zmin_now[a1] = np.where(self.frac[a1] > 0.0, self.rs[a1] - self.pr0[a1], 0.0), self.s1[a1, 0]
        if self.other.any():
            o = self.other
            eo = self.P.eta(h)
            self.w[o], self.zmin_now[o], self.mwr[o], self.frac[o] = eo[o], self.P.zmin[o], 0.0, 0.0
        kp_pre = None
        if KC_FLOOR > 0.0 and a1.any():
            # the samples' conveyance at full tilt too (a second pass: want_r 0, want_k 1), but only where the floor
            # could bind: the samples' conveyance is at most (mean depth) (deepest depth)^(2/3) / (smallest n), and
            # where the planar table's is over KC_FLOOR times that the pass is left out (over every wet sample of
            # every sheet cell it cost 3 ms a step on the ditch plane). "The table is wet throughout" is NOT such a
            # test: a cell on the plain with a corner in the channel has the table wet and a quarter of the
            # samples' conveyance.
            if self.pinmax is None:
                self.pinmax = self.pin.max(axis=1)
            kp_pre = np.where(self.planar, self.P.conveyance(np.maximum(self.w, self.P.zmin)), self.P.conveyance(self.w))
            bound = h * np.cbrt(np.maximum(self.w - self.s1[:, 0], 0.0)) ** 2 * self.pinmax
            need = a1 & (kp_pre < KC_FLOOR * bound)
            self.kc[a1] = 0.0
            if need.any():
                if self.kb is None:
                    self.fs(len(h), self.M, self.s1, self.S1, self.R1, self.in1, np.ascontiguousarray(need, dtype=np.uint8), 0, 1, h, self.w, self.rs, self.ks1, self.frac)
                else:
                    self.fk(len(h), self.M, self.s1, self.in1, self.kb[0], self.kb[1], self.kb[2], self.kb[3], self.kb[5], self.kb[4], np.ascontiguousarray(need, dtype=np.uint8), 8, self.w, self.frac, self.ks1)
                    if os.environ.get("MIXED_KC_CHECK"):          # a diagnostic: the grouped form against the samples one by one
                        ref = np.zeros(len(h))
                        self.fs(len(h), self.M, self.s1, self.S1, self.R1, self.in1, np.ascontiguousarray(need, dtype=np.uint8), 0, 1, h, self.w, self.rs, ref, self.frac)
                        rel = np.abs(self.ks1[need] - ref[need]) / np.maximum(ref[need], 1.0e-300)
                        st = self.__dict__.setdefault("kc_check", [0.0, 0.0, 0])
                        st[0] = max(st[0], float(rel.max())); st[1] += float(rel.sum()); st[2] += int(need.sum())
                        if rel.max() > float(os.environ["MIXED_KC_CHECK"]) and st[0] == float(rel.max()):
                            kk = np.flatnonzero(need)[int(rel.argmax())]
                            print(f"KC_CHECK cell {kk}: grouped {self.ks1[kk]:.6e} samples {ref[kk]:.6e} depth {h[kk]:.3e} frac {self.frac[kk]:.4f}", flush=True)
                self.kc[need] = self.ks1[need]
        self._conveyance(kp_pre)
        self.wl[:] = self.w + self.alpha * self.mwr
        return self.w.copy()

    def _conveyance(self, kp=None):
        """kc: from the samples (kraw) at alpha 0 and P's own at alpha 1, by alpha between. P's table is the samples
        in groups, and its tensor is a ratio to its own conveyance: with the samples' conveyance at alpha 1 the
        conveyance across ditches was 0.5% off the planar cell's (slope with ditches 31.28 against 31.43 mm)."""
        self.kraw = self.kc.copy()
        self.kp = kp if kp is not None else np.where(self.planar, self.P.conveyance(np.maximum(self.w, self.P.zmin)), self.P.conveyance(self.w))
        if KC_FLOOR > 0.0:
            low = self.planar & (self.alpha > 0.0) & (self.kp < KC_FLOOR * self.kraw)
            self.kc_floored += int(low.sum())
            self.kc_tilted += int((self.planar & (self.alpha > 0.0) & ((self.kp > 0.0) | (self.kraw > 0.0))).sum())
            self.kp[low] = KC_FLOOR * self.kraw[low]
        full = self.other | (self.alpha >= 1.0)          # the kernel leaves the samples' conveyance out at full tilt
        self.kraw[full] = self.kp[full]
        self.kc[:] = (1.0 - self.alpha) * self.kraw + self.alpha * self.kp

    def conveyance(self, eta):
        return self.kc.copy()

    def conveyance_parts(self, eta):
        return self.kraw, self.kp

    def wet_area(self, eta):
        return self.area

    def effective_manning(self, eta, h, n_dry, kc=None):
        kc = self.kc if kc is None else kc
        ok = (kc > 0.0) & (h > 0.0)
        out = np.array(n_dry, dtype=float, copy=True)
        out[ok] = h[ok] ** (5.0 / 3.0) / kc[ok]
        return out


class Tilt_tables_lean(Tilt_tables):
    """Tilt_tables with less held (TILT_STORE 1 or 2, see the settings at the top). The arrays with a row a cell
    are as Tilt_tables has them; the arrays with a column a sample have a row for each planar cell only (ix)."""

    def __init__(self, P, nodes, tris, bed, manning, plane, m, over=64, planar=None, store=1, block=1000):
        from ditch_plane import halton
        self.P = P
        self.store = int(store)
        n = len(P.area)
        self.planar = np.ones(n, bool) if planar is None else np.asarray(planar, bool).copy()
        self.ix = ix = np.flatnonzero(self.planar)
        npl = len(ix)
        M = self.M = m * over
        u, v = halton(M, 2), halton(M, 3)
        flip = u + v > 1.0
        u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
        want_k = KC_FLOOR > 0.0
        self.s0, self.in0, self.s1 = (np.empty((npl, M)) for _ in range(3))
        self.S0, self.S1, self.R1 = (np.empty((npl, M + 1)) for _ in range(3))
        self.in1 = np.empty((npl, M)) if want_k else None
        if self.store == 1:
            self.cpb, self.cpr, self.cpin = (np.empty((npl, M)) for _ in range(3))
        self.pr0, self.pinmax, self.s1lo = np.zeros(n), np.zeros(n), np.zeros(n)
        self.ditch_dir, self.ditch_elong, self.ditch_share = np.tile([1.0, 0.0], (n, 1)), np.zeros(n), np.zeros(n)
        groups = want_k and not KC_SLOW
        g = max(M // 256, 8)
        parts = []

        def running(a):
            return np.concatenate([np.zeros((len(a), 1)), np.cumsum(a, axis=1)], axis=1)
        for lo in range(0, npl, block):
            sl = slice(lo, min(lo + block, npl))
            k = ix[sl]
            A, B, C = (nodes[tris[k, i]] for i in range(3))
            cen = (A + B + C) / 3.0
            x = A[:, None, 0] + u * (B - A)[:, None, 0] + v * (C - A)[:, None, 0]
            y = A[:, None, 1] + u * (B - A)[:, None, 1] + v * (C - A)[:, None, 1]
            pb = np.asarray(bed(x, y), dtype=float)
            pr = plane[k][:, None, 0] * (x - cen[:, None, 0]) + plane[k][:, None, 1] * (y - cen[:, None, 1])
            pin = 1.0 / manning(x, y)
            self.pr0[k], self.pinmax[k] = pr.mean(axis=1), pin.max(axis=1)
            if DITCH_SLOPE >= 3:
                self.ditch_dir[k], self.ditch_elong[k], self.ditch_share[k] = ditch_axis(x, y, pb - pr)
            if self.store == 1:
                self.cpb[sl], self.cpr[sl], self.cpin[sl] = pb, pr, pin
            o = np.argsort(pb, axis=1)
            self.s0[sl] = np.take_along_axis(pb, o, axis=1)
            self.S0[sl], self.in0[sl] = running(self.s0[sl]), np.take_along_axis(pin, o, axis=1)
            c1 = pb - pr
            o = np.argsort(c1, axis=1)
            s1 = np.take_along_axis(c1, o, axis=1)
            self.s1[sl], self.S1[sl], self.R1[sl] = s1, running(s1), running(np.take_along_axis(pr, o, axis=1))
            in1 = np.take_along_axis(pin, o, axis=1)
            if want_k:
                self.in1[sl] = in1
            if groups:                    # as Tilt_tables, a block of cells at a time
                nc = len(k)
                brk = np.zeros((nc, M), bool)
                brk[:, ::g] = True
                brk[:, 1:] |= np.diff(s1, axis=1) > 5.0e-3
                nb = brk.sum(axis=1)
                nbm = int(nb.max())
                bid = np.cumsum(brk, axis=1) - 1 + nbm * np.arange(nc)[:, None]
                bw = np.bincount(bid.ravel(), weights=in1.ravel(), minlength=nc * nbm)
                bc = np.bincount(bid.ravel(), weights=(in1 * s1).ravel(), minlength=nc * nbm) / np.maximum(bw, 1.0e-300)
                bv = np.bincount(bid.ravel(), weights=(in1 * (s1 - bc[bid]) ** 2).ravel(), minlength=nc * nbm)
                bstart = np.full((nc, nbm + 1), M, np.int64)
                rows, cols = np.nonzero(brk)
                bstart[rows, (np.cumsum(brk, axis=1) - 1)[rows, cols]] = cols
                parts.append((sl, nbm, bstart, bc.reshape(nc, nbm), bw.reshape(nc, nbm), nb.astype(np.int64), bv.reshape(nc, nbm)))
        self.s1lo[ix] = self.s1[:, 0]
        self.pr0p = np.ascontiguousarray(self.pr0[ix])
        self.ks1 = np.zeros(n)
        self.kb = None
        if groups:
            nbmax = max([p[1] for p in parts], default=1)
            bstart, bc, bw, bv = np.full((npl, nbmax + 1), M, np.int64), np.zeros((npl, nbmax)), np.zeros((npl, nbmax)), np.zeros((npl, nbmax))
            nb = np.zeros(npl, np.int64)
            for sl, nbm, bs_, bc_, bw_, nb_, bv_ in parts:
                bstart[sl, :nbm + 1], bc[sl, :nbm], bw[sl, :nbm], bv[sl, :nbm], nb[sl] = bs_, bc_, bw_, bv_, nb_
            del parts
            self.kb = (nbmax, bstart, bc, bw, nb, bv)
            library()
            self.fk = ctypes.CDLL(str(HERE / "mixed_flux.so")).tilt_kbins
            d_, u8_, i8_ = (np.ctypeslib.ndpointer(dtype=t, flags="C_CONTIGUOUS") for t in (np.float64, np.uint8, np.int64))
            self.fk.restype = None
            self.fk.argtypes = [ctypes.c_int64, ctypes.c_int64, d_, d_, ctypes.c_int64, i8_, d_, d_, d_, i8_, u8_, ctypes.c_int64, d_, d_, d_]
        self.kc_tilted = 0
        self.kc_floored = 0
        self.fn = tilt_library()
        dll = ctypes.CDLL(str(HERE / "mixed_flux.so"))
        dbl, u8 = (np.ctypeslib.ndpointer(dtype=t, flags="C_CONTIGUOUS") for t in (np.float64, np.uint8))
        self.fs = dll.tilt_sorted
        self.fs.restype = None
        self.fs.argtypes = [ctypes.c_int64, ctypes.c_int64] + [dbl] * 4 + [u8, ctypes.c_int64, ctypes.c_int64] + [dbl] * 5
        self.fn2 = dll.tilt_invert_s
        self.fn2.restype = None
        self.fn2.argtypes = [ctypes.c_int64, ctypes.c_int64] + [dbl] * 11
        self.rs = np.zeros(n)
        self.alpha, self.alpha_next = np.zeros(n), np.zeros(n)
        self.fixed = None
        self.mwr, self.wl, self.w = np.zeros(n), np.zeros(n), np.zeros(n)
        self.kc, self.frac = np.zeros(n), np.zeros(n)
        self.other = ~self.planar
        self.zmin_now = np.array(self.P.zmin, dtype=float, copy=True)
        self.zmin_now[ix] = self.s0[:, 0]
        self.w[:] = self.zmin_now
        self.wl[:] = self.zmin_now
        self.stat = np.zeros(4)

    @property
    def pr(self):
        raise NotImplementedError("Tilt_tables_lean keeps no sample arrays a row a cell (--tilt-sheet and the checks that read T.pr need --tilt-store 0)")

    pb = pin = c = pr

    def _samples(self, sl):
        """Bed, rise and 1/n of the samples of the planar cells sl (in the order they are held)."""
        if self.store == 1:
            return self.cpb[sl], self.cpr[sl], self.cpin[sl]
        r = np.diff(self.R1[sl], axis=1)
        return self.s1[sl] + r, r, (self.in1[sl] if self.in1 is not None else self.in0[sl])

    def _frame(self):
        pass

    def depth(self, eta, block=1000):
        """As Tilt_tables.depth, a block of planar cells at a time."""
        self.alpha_next[:] = self.alpha
        eta = np.asarray(eta, dtype=float)
        out = np.array(self.P.depth(eta), dtype=float, copy=True)
        self.mwr[:], self.kc[:], self.frac[:] = 0.0, 0.0, 0.0
        for lo in range(0, len(self.ix), block):
            sl = slice(lo, min(lo + block, len(self.ix)))
            k = self.ix[sl]
            b, r, inn = self._samples(sl)
            c = b - self.alpha[k][:, None] * r
            self.zmin_now[k] = c.min(axis=1)
            d = np.maximum(eta[k][:, None] - c, 0.0)
            wet = d > 0.0
            cnt = wet.sum(axis=1)
            self.mwr[k] = np.where(cnt > 0, (r * wet).sum(axis=1) / np.maximum(cnt, 1) - self.pr0[k], 0.0)
            self.kc[k] = (d ** (5.0 / 3.0) * inn).mean(axis=1)
            self.frac[k] = cnt / self.M
            out[k] = d.mean(axis=1)
        self.wl[:] = eta + self.alpha * self.mwr
        self.w[:] = eta
        self.zmin_now[self.other] = self.P.zmin[self.other]
        self._conveyance()
        return out

    def eta(self, h):
        h = np.maximum(np.asarray(h, dtype=float), 0.0)
        new = self.alpha_next if self.fixed is None else np.full(len(h), float(self.fixed))
        wet = h > 1.0e-5
        if wet.any():
            ch = np.abs(new - self.alpha)[wet]
            self.stat[:3] += [1.0, new[wet].mean(), ch.mean()]
            self.stat[3] = max(self.stat[3], ch.max())
        self.alpha[:] = np.where(self.planar, new, 0.0)
        h = np.ascontiguousarray(h)
        ix, npl, M, c_ = self.ix, len(self.ix), self.M, np.ascontiguousarray
        a0, a1 = self.planar & (self.alpha <= 0.0), self.planar & (self.alpha >= 1.0)
        hp, al, a0p, a1p = c_(h[ix]), c_(self.alpha[ix]), a0[ix], a1[ix]
        wp, mwrp, kcp, fracp, zp, rsp = (c_(a[ix]) for a in (self.w, self.mwr, self.kc, self.frac, self.zmin_now, self.rs))
        hm = np.where(~a0p & ~a1p, hp, -1.0)
        if self.store == 1:
            self.fn(npl, M, self.cpb, self.cpr, self.cpin, self.pr0p, al, hm, wp, mwrp, kcp, fracp, zp)
        else:
            self.fn2(npl, M, self.s1, self.R1, self.in1 if self.in1 is not None else self.in0, self.pr0p, al, hm, wp, mwrp, kcp, fracp, zp)
        self.fs(npl, M, self.s0, self.S0, self.S0, self.in0, c_(a0p, dtype=np.uint8), 0, 1, hp, wp, rsp, kcp, fracp)
        self.fs(npl, M, self.s1, self.S1, self.R1, self.s1, c_(a1p, dtype=np.uint8), 1, 0, hp, wp, rsp, kcp, fracp)
        mwrp[a0p], zp[a0p] = 0.0, self.s0[a0p, 0]
        mwrp[a1p], zp[a1p] = np.where(fracp[a1p] > 0.0, rsp[a1p] - self.pr0p[a1p], 0.0), self.s1[a1p, 0]
        self.w[ix], self.mwr[ix], self.kc[ix], self.frac[ix], self.zmin_now[ix], self.rs[ix] = wp, mwrp, kcp, fracp, zp, rsp
        if self.other.any():
            o = self.other
            eo = self.P.eta(h)
            self.w[o], self.zmin_now[o], self.mwr[o], self.frac[o] = eo[o], self.P.zmin[o], 0.0, 0.0
        kp_pre = None
        if KC_FLOOR > 0.0 and a1.any():
            kp_pre = np.where(self.planar, self.P.conveyance(np.maximum(self.w, self.P.zmin)), self.P.conveyance(self.w))
            bound = h * np.cbrt(np.maximum(self.w - self.s1lo, 0.0)) ** 2 * self.pinmax
            need = a1 & (kp_pre < KC_FLOOR * bound)
            self.kc[a1] = 0.0
            if need.any():
                needp, ks = c_(need[ix], dtype=np.uint8), np.zeros(npl)
                if self.kb is None:
                    self.fs(npl, M, self.s1, self.S1, self.R1, self.in1, needp, 0, 1, hp, wp, rsp, ks, fracp)
                else:
                    self.fk(npl, M, self.s1, self.in1, self.kb[0], self.kb[1], self.kb[2], self.kb[3], self.kb[5], self.kb[4], needp, 8, wp, fracp, ks)
                self.ks1[ix] = ks
                self.kc[need] = self.ks1[need]
        self._conveyance(kp_pre)
        self.wl[:] = self.w + self.alpha * self.mwr
        return self.w.copy()


def table_bytes(T):
    """Bytes held in arrays by variable-tilt tables: (the sample arrays and groups, the rest with P's)."""
    big, rest, seen = 0, 0, set()
    for obj in (T, T.__dict__.get("P")):
        for v in getattr(obj, "__dict__", {}).values():
            for q in (v if isinstance(v, (tuple, list)) else (v,)):
                if isinstance(q, np.ndarray) and id(q) not in seen:
                    seen.add(id(q))
                    if q.ndim == 2 and q.shape[1] > 64 and obj is T:
                        big += q.nbytes
                    else:
                        rest += q.nbytes
    return big, rest


def tilt_tables(P, nodes, tris, bed, manning, plane, m, over=64, planar=None):
    """Tilt_tables, or the lean form by the settings TILT_OVER and TILT_STORE."""
    over = int(TILT_OVER) if TILT_OVER else over
    store = int(TILT_STORE)
    if store and (TILT_SHEET or os.environ.get("MIXED_KC_CHECK")):
        print("==> variable-tilt tables: --tilt-sheet and MIXED_KC_CHECK read the unsorted samples of every cell: store 0 for this run", flush=True)
        store = 0
    if store:
        T = Tilt_tables_lean(P, nodes, tris, bed, manning, plane, m, over=over, planar=planar, store=store)
    else:
        T = Tilt_tables(P, nodes, tris, bed, manning, plane, m, over=over, planar=planar)
    big, rest = table_bytes(T)
    n = len(P.area)
    print(f"==> variable-tilt tables: store {store}, {T.M:,} storage samples a planar cell, {int(T.planar.sum()):,} planar of {n:,} cells; "
          f"sample arrays {big / n:,.0f} bytes a cell ({big / 1e6:,.1f} MB), the rest of the tables {rest / n:,.0f}", flush=True)
    return T


def clamp_rows(z, tables, clamp):
    """Subface beds no lower than the cell's own lowest bed, for the cells of `clamp` (all by default). Not for
    planar cells: their table is the bed less the rise of their plane, so the lowest bed of the table is not a bed
    of the ground, and Mixed_cells does this for them once the rows are in the same frame. (Done here, every
    subface of a bare planar cell below the level of its centroid was raised to it, and a ditch's bed at the edges
    by the fall of the plane from the centroid to the ditch.)"""
    low = np.repeat(tables.zmin, 3)[:, None]
    if clamp is None:
        return np.maximum(z, low)
    return np.where(np.repeat(np.asarray(clamp, bool), 3)[:, None], np.maximum(z, low), z)


def edge_rows(domain, tables, bed, manning, nsub, standard=None, ds=0.1, clamp=None):
    """Subface beds and 1/n of every side of every edge, (3n, nsub) each, in order along the edge (the neighbour's
    row is the same edge the other way). A subgrid cell's row is the true bed, no lower than the cell's own lowest
    bed (clamp: bool per cell, False for planar cells, see clamp_rows); a standard cell's row is its centroid bed."""
    from subgrid_tables import edge_subface_beds
    n = len(tables.area)
    z, inv = edge_subface_beds(domain, tables, nsub, bed, ds=ds, manning=manning, sort=False, zmin=np.full(n, -1.0e9))
    z = clamp_rows(z, tables, clamp)
    if standard is not None:
        z[np.repeat(standard, 3)] = np.repeat(tables.zmin[standard], 3)[:, None]
    return np.ascontiguousarray(z), np.ascontiguousarray(inv)


def edge_rows_breaks(domain, tables, bed, manning, nsub, ds=0.05, clamp=None):
    """edge_rows with the subfaces of each edge placed where its bed steps, not at equal lengths: the bed is sampled
    every ds along the edge and the edge is cut, one cut at a time, where a cut most reduces the squared departure
    of the bed from its mean over each piece, until there are nsub pieces. A ditch crossing an edge is then one
    subface between its walls (to within ds) and its conveyance at the edge is the true one, which equal subfaces
    wider than a fraction of the ditch do not give. Returns beds, 1/n and shares of the edge's length, (3n, nsub)
    each; a level edge has one piece and shares of zero for the rest."""
    nodes, tris = domain.nodes, domain.triangles
    n = len(tris)
    a = nodes[tris[:, [1, 2, 0]]].reshape(-1, 2)          # edge i: vertex i+1 -> i+2
    b = nodes[tris[:, [2, 0, 1]]].reshape(-1, 2)
    L = np.hypot(*(b - a).T)
    nb, ne = domain.neighbours.reshape(-1), domain.neighbour_edges.reshape(-1)
    own = np.repeat(np.arange(n), 3)
    z, inv, w = np.zeros((3 * n, nsub)), np.zeros((3 * n, nsub)), np.zeros((3 * n, nsub))
    for e in range(3 * n):
        if nb[e] >= 0 and nb[e] < own[e]:
            continue                                        # the neighbour's row, the other way
        m = max(int(np.ceil(L[e] / ds)), nsub)
        s = (np.arange(m) + 0.5) / m
        x, y = a[e, 0] + s * (b[e, 0] - a[e, 0]), a[e, 1] + s * (b[e, 1] - a[e, 1])
        zz, ii = bed(x, y), 1.0 / manning(x, y)
        c1, c2 = np.concatenate([[0.0], np.cumsum(zz)]), np.concatenate([[0.0], np.cumsum(ii)])
        cuts = [0, m]

        def best(lo, hi):                                   # the cut of [lo, hi) that most reduces the squared departure
            if hi - lo < 2:
                return 0.0, lo
            t = np.arange(lo + 1, hi)
            gain = (c1[t] - c1[lo]) ** 2 / (t - lo) + (c1[hi] - c1[t]) ** 2 / (hi - t) - (c1[hi] - c1[lo]) ** 2 / (hi - lo)
            j = int(np.argmax(gain))
            return float(gain[j]), int(t[j])
        cand = {(0, m): best(0, m)}
        while len(cuts) - 1 < nsub:
            seg = max(cand, key=lambda q: cand[q][0])
            gain, t = cand.pop(seg)
            if gain <= 1.0e-10 * m:                         # nothing left to resolve (0.01 mm rms)
                break
            cuts.append(t)
            cand[(seg[0], t)], cand[(t, seg[1])] = best(seg[0], t), best(t, seg[1])
        cuts = np.sort(cuts)
        p = len(cuts) - 1
        z[e, :p] = (c1[cuts[1:]] - c1[cuts[:-1]]) / np.diff(cuts)
        inv[e, :p] = (c2[cuts[1:]] - c2[cuts[:-1]]) / np.diff(cuts)
        w[e, :p] = np.diff(cuts) / m
        z[e, p:], inv[e, p:] = z[e, p - 1], inv[e, p - 1]
        if nb[e] >= 0:
            o = 3 * nb[e] + ne[e]
            z[o], inv[o], w[o] = z[e, ::-1], inv[e, ::-1], w[e, ::-1]
    z = clamp_rows(z, tables, clamp)
    return np.ascontiguousarray(z), np.ascontiguousarray(inv), np.ascontiguousarray(w)


def fit_planes(nodes, tris, bed, m=400, iters=30, delta=1.0e-4):
    """The reference plane of each cell: the plane that most of the cell's bed lies on, by a least-absolute-deviation
    fit (iteratively reweighted least squares) to m samples of bed(x, y). A ditch or a bank over a small part of
    the cell does not move it. Returns its level at the centroid (n,) and its gradient (n, 2)."""
    from ditch_plane import halton
    u, v = halton(m, 2), halton(m, 3)
    flip = u + v > 1.0
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    A, B, C = (nodes[tris[:, i]] for i in range(3))
    cen = (A + B + C) / 3.0
    x = A[:, None, 0] + u * (B - A)[:, None, 0] + v * (C - A)[:, None, 0]
    y = A[:, None, 1] + u * (B - A)[:, None, 1] + v * (C - A)[:, None, 1]
    z = bed(x, y)
    X = np.stack([np.ones_like(x), x - cen[:, None, 0], y - cen[:, None, 1]], axis=2)
    wgt = np.ones_like(z)
    for _ in range(iters):
        XtW = X.transpose(0, 2, 1) * wgt[:, None, :]
        coef = np.linalg.solve(XtW @ X, XtW @ z[:, :, None])[:, :, 0]
        wgt = 1.0 / np.maximum(np.abs(z - np.einsum("kmj,kj->km", X, coef)), delta)
    return coef[:, 0].copy(), coef[:, 1:].copy()


def fit_planes_ground(nodes, tris, bed, m=400, drop=0.1, rounds=30, iters=30, delta=1.0e-4):
    """The reference plane of each cell fitted to its ground with any channel left out, from the cell's own samples
    (2026-12-04; nothing is said about where a channel is). Start from fit_planes' plane; leave out the samples more
    than drop (m) below the plane; fit again (least absolute deviation) to the rest; repeat until the set kept does
    not change. A ditch or a river bed below the ground is left out, and the plane settles on the highest sheet of
    ground the cell holds. Returns plane_c (n,), plane (n, 2), kept (n,): the share of the samples kept. A cell that
    is mostly channel keeps little, or settles on a bank: the caller decides from kept and the slope whether the
    cell is planar at all. The storage is not concerned: it counts every sample."""
    if TILT_STORE and len(tris) > SETUP_BLOCK:       # the lean store: a block of cells at a time (each cell is on its own)
        parts = [fit_planes_ground(nodes, tris[i:i + SETUP_BLOCK], bed, m=m, drop=drop, rounds=rounds, iters=iters, delta=delta) for i in range(0, len(tris), SETUP_BLOCK)]
        return tuple(np.concatenate(q) for q in zip(*parts))
    from ditch_plane import halton
    u, v = halton(m, 2), halton(m, 3)
    flip = u + v > 1.0
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    A, B, C = (nodes[tris[:, i]] for i in range(3))
    cen = (A + B + C) / 3.0
    x = A[:, None, 0] + u * (B - A)[:, None, 0] + v * (C - A)[:, None, 0]
    y = A[:, None, 1] + u * (B - A)[:, None, 1] + v * (C - A)[:, None, 1]
    z = bed(x, y)
    X = np.stack([np.ones_like(x), x - cen[:, None, 0], y - cen[:, None, 1]], axis=2)
    pc, pl = fit_planes(nodes, tris, bed, m=m, iters=iters, delta=delta)
    coef = np.concatenate([pc[:, None], pl], axis=1)
    keep = np.ones(z.shape, bool)
    live = np.ones(len(z), bool)                       # cells whose kept set still changes
    for _ in range(rounds):
        res = z - np.einsum("kmj,kj->km", X, coef)
        new = res > -drop
        new[new.sum(axis=1) < 3] = True                # nothing left: keep all (the caller sees the slope)
        live = (new != keep).any(axis=1)
        keep = new
        if not live.any():
            break
        r = np.where(live)[0]
        Xr, zr, kr = X[r], z[r], keep[r].astype(float)
        wgt = kr.copy()
        c = coef[r]
        for _ in range(iters):
            XtW = Xr.transpose(0, 2, 1) * wgt[:, None, :]
            c = np.linalg.solve(XtW @ Xr + 1.0e-12 * np.eye(3), XtW @ zr[:, :, None])[:, :, 0]
            wgt = kr / np.maximum(np.abs(zr - np.einsum("kmj,kj->km", Xr, c)), delta)
        coef[r] = c
    return coef[:, 0].copy(), coef[:, 1:].copy(), keep.mean(axis=1)


def plane_misfit(nodes, tris, bed, plane_c, plane, m=400, off=0.1):
    """The share of each cell's bed that lies more than off (m) from its reference plane (the same m samples as
    fit_planes). A candidate test for 'this cell may be planar' (2026-12-04, a diagnostic: a ditch takes a few
    percent of a cell, a river most of it)."""
    from ditch_plane import halton
    u, v = halton(m, 2), halton(m, 3)
    flip = u + v > 1.0
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    A, B, C = (nodes[tris[:, i]] for i in range(3))
    cen = (A + B + C) / 3.0
    x = A[:, None, 0] + u * (B - A)[:, None, 0] + v * (C - A)[:, None, 0]
    y = A[:, None, 1] + u * (B - A)[:, None, 1] + v * (C - A)[:, None, 1]
    res = bed(x, y) - (plane_c[:, None] + plane[:, 0:1] * (x - cen[:, 0:1]) + plane[:, 1:2] * (y - cen[:, 1:2]))
    return (np.abs(res) > off).mean(axis=1)


def planar_samples(nodes, tris, bed, manning, m, plane, over=64):
    """ditch_plane.cell_samples with each cell's bed carried to the level of its centroid along its plane: the bed
    less the rise of the plane from the centroid. A planar cell's tables (storage, conveyance) are then functions
    of the depth above the plane, for a water surface parallel to it. Fully wet, the storage is the same as for a
    level surface through the centroid's level."""
    if TILT_STORE and len(tris) > SETUP_BLOCK:       # the lean store: a block of cells at a time (each cell is on its own)
        parts = [planar_samples(nodes, tris[i:i + SETUP_BLOCK], bed, manning, m, plane[i:i + SETUP_BLOCK], over=over) for i in range(0, len(tris), SETUP_BLOCK)]
        return tuple(np.concatenate(q) for q in zip(*parts))
    from ditch_plane import halton
    u, v = halton(m * over, 2), halton(m * over, 3)
    flip = u + v > 1.0
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    A, B, C = (nodes[tris[:, i]] for i in range(3))
    cen = (A + B + C) / 3.0
    x = A[:, None, 0] + u * (B - A)[:, None, 0] + v * (C - A)[:, None, 0]
    y = A[:, None, 1] + u * (B - A)[:, None, 1] + v * (C - A)[:, None, 1]
    zz = bed(x, y) - plane[:, None, 0] * (x - cen[:, None, 0]) - plane[:, None, 1] * (y - cen[:, None, 1])
    nn = manning(x, y)
    order = np.argsort(zz, axis=1)
    z = np.take_along_axis(zz, order, 1).reshape(len(tris), m, over).mean(axis=2)
    n = 1.0 / (1.0 / np.take_along_axis(nn, order, 1)).reshape(len(tris), m, over).mean(axis=2)
    return z, n


def limit(dn, dq, beta):
    """ANUGA's limiter: one factor a cell, so that the edge increments dq stay within beta times the range of the
    differences dn to the neighbours."""
    qmax = beta * np.maximum(dn.max(axis=1), 0.0)[:, None]
    qmin = beta * np.minimum(dn.min(axis=1), 0.0)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(dq > qmax, qmax / dq, np.where(dq < qmin, qmin / dq, 1.0))
    return r.min(axis=1)


class Mixed_cells:
    """Switch a domain with a Subgrid_storage_operator (edge flux, conveyance split) to the mixed flux.

    standard: bool per cell. Their tables must be flat (every sample the centroid bed) and their edge rows the
    centroid bed (edge_rows(standard=...)).
    beta: limiter on the gradients of stage and depth in the standard cells.
    plane: (n, 2), the gradient of the bed of each standard cell.
    min_sub: two cells are connected across an edge when each has more than this depth over it. An edge that is
    not connected (a dry cell, a ditch that is not full, a wall) counts as a neighbour with this cell's own stage
    and depth.
    slope_subgrid: the subgrid cells take a sloping level (second order in the stage).
    at: (n, 2), where each cell's level is taken to be for the gradients (default: the centroid). A cell with a
    ditch along it has the ditch's level, on the ditch.
    planar: bool per cell, the subgrid cells with a reference plane; plane holds its gradient and plane_c its
    level at the centroid (fit_planes).
    split: (n, 2), how each cell's discharge along its ditches and across them is shared among the subfaces of its
    edges: negative, by conveyance (the default); 1, every subface carries the cell's discharge per metre (across
    ditches).
    direction: (n, 2), the unit vector along each cell's ditches (default: x).
    split_rule: "fixed", the fixed factor of split as it is. "friction": its weight in the part across the ditches
    is omega = |S_T| / |S_0| cut to [0, 1], and the rest of that part is shared by conveyance; S_T is the friction
    slope that the cell's discharge across its ditches implies (tensor_friction) and S_0 the slope of its plane.
    A sheet crossing a ditch at the plane's slope has omega 1; still water has 0, and omega is second order in
    the discharge. One step behind, like theta. split_relax: time (s) over which omega moves (0: at once).
    dry_uphill_level (experiment): a planar cell's neighbour that it is not connected to and that lies up its plane
    counts as level with the cell, not as standing on the plane (see edges and lake_rest.py).
    blend (experiment): op's tables are Blend_tables. A planar cell is then part level pool (theta 0) and part
    planar sheet (theta 1), theta = (S_f . s) / |S_0| cut to [0, 1]: S_f the friction slope that the cell's discharge
    implies (the inverse of the friction law in tensor_friction), S_0 the slope of its plane and s the unit vector
    down it. Still water and water moving across or up the plane give 0, uniform flow down it 1. Three things take
    theta together: the storage (Blend_tables), the tilt of the surface, theta times the plane's gradient, for the
    levels at the edges, and the gravity along it, g V theta times the plane's gradient. The neighbours' levels play
    no part in the tilt, and the rule for water below the plane (parallel to it, no gravity) is not used: such
    water runs along its ditch and has theta 0. The bed at the edges is the true bed whatever theta.
    blend_tilt: "plane" as above; "neighbours": theta times the planar cell's own tilt and gravity (the limited
    gradient from its neighbours, with its rules for unconnected neighbours and for water below the plane), and
    the bed at the edges the planar cell's by theta and the true bed by the rest. At theta 1 this is the planar
    cell as it was; at theta 0 both are the cell with one level.
    blend_relax: time (s) over which theta moves to its new value (0: at once, the default).
    widths: (3n, nsub), each subface's share of its edge's length (edge_rows_breaks); equal shares by default.
    tensor_full: the whole tensor friction dq/dt = -g h |K^-1 q| K^-1 q, K = Kc R from tables.tlev, tables.tR
    (the device kernel's form `full`, core_subgrid_storage_update). Build the operator without a tensor.
    thin (experiment of 2026-12-03): the thin layer calculation of Stelling (2022, Computers & Fluids 247:105645,
    section 5) on the cells with one level. Storage and level are untouched. At an edge where the lower of the two
    levels is at or below the edge's lowest bed, the higher side's wet section is cut to min(A_H, A_T) (the kernel
    scales its subface depths), A_T = h_T times the edge's length. thin_sill False: h_T = volume / area, as in the
    paper. True (default): h_T = (volume above the lowest bed of that edge) / area, so that water held below the
    edge (a ditch in the cell) is not spread into the film; the same thing on bare ground, where the edge's
    lowest bed is the cell's lowest point. Friction of a cell whose section was cut in the last step: Manning at
    the depth h_T (conveyance h_T^(5/3) / n), which also makes the cut edge carry the cell's own discharge.
    """

    def __init__(self, domain, op, standard, plane, beta=1.0, min_sub=1.0e-4, h_dry=1.0e-5, slope_subgrid=False, at=None,
                 planar=None, plane_c=None, split=None, tensor_full=False, widths=None, friction_form="paths", direction=None, dry_uphill_level=False,
                 blend=False, blend_relax=0.0, blend_tilt="plane", blend_cap=1.0,
                 split_rule="friction", split_relax=0.0, blend_source="momentum", blend_down="weighted", pool=False, vtilt=None, tilt_ramp=(0.1, 0.5),
                 thin=False, thin_sill=True, thin_friction=True):
        d = self.domain = domain
        if vtilt is None:
            vtilt = isinstance(op.tables, Tilt_tables)     # variable tilt wherever its tables were built (the default planar cell)
        # compute mode unified (2026-12-15): variable-tilt planar cells only, on the device (core_planar.c; _gpu_init)
        assert d.multiprocessor_mode == 1 or vtilt, "mixed cells: compute mode legacy (unified: variable-tilt cells only)"
        assert d.timestep_fluxcalls == 1, "mixed cells: Euler steps (DE0)"
        assert all(getattr(d, b) == 0.0 for b in ("beta_w", "beta_w_dry", "beta_uh", "beta_uh_dry", "beta_vh", "beta_vh_dry"))
        assert op.conveyance_split and op.edge_flux
        n = len(d)
        self.n, self.beta, self.min_sub, self.h_dry = n, beta, min_sub, h_dry
        self.standard = np.asarray(standard, bool)
        self.ids = np.flatnonzero(self.standard)
        self.slope_subgrid = slope_subgrid
        Q = d.quantities
        self.stage, self.elev, self.height = Q["stage"], Q["elevation"], Q["height"]
        self.xmom, self.ymom = Q["xmomentum"], Q["ymomentum"]
        self.rz, self.ri, self.neff = d.subgrid_edge_z, d.subgrid_edge_invn, d.subgrid_cell_neff
        self.edge_low = self.rz.reshape(n, 3, -1).min(axis=2).copy()          # the true lowest bed of each edge
        self.planar = np.zeros(n, bool) if planar is None else np.asarray(planar, bool) & ~self.standard
        self.tilt = self.standard | self.planar
        self.plane_c = np.zeros(n) if plane_c is None else np.asarray(plane_c, float)
        self.plane = np.where(self.tilt[:, None], np.asarray(plane, float), 0.0)
        self.tilt_w, self.tilt_z, self.dref = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n)
        self.neff_max, self.neff_bound, self.neff_bound_most = None, 0, 0.0
        self.prmin = None
        self.prmax = None
        self.pr_sorted = self.pr_running = None
        self._tables = op.tables
        if vtilt or NEFF_GUARD:
            print(f"==> conveyance floor of the variable-tilt cells (--kc-floor) {KC_FLOOR:g}" + (f", --tilt-sheet {TILT_SHEET}" if TILT_SHEET else "") + (", MIXED_NEFF_GUARD 1 (diagnostic)" if NEFF_GUARD else ""), flush=True)
        self.nsub = self.rz.shape[1]
        self.rw = np.full(self.rz.shape, 1.0 / self.nsub) if widths is None else np.ascontiguousarray(widths, dtype=float)
        assert self.rw.shape == self.rz.shape and np.allclose(self.rw.sum(axis=1), 1.0)
        rows = self.rz.reshape(n, 3, -1)
        assert np.ptp(rows[self.standard], axis=2).max(initial=0.0) == 0.0, "a standard cell's edge rows are its centroid bed"
        self.flat = np.ascontiguousarray((np.ptp(rows, axis=2) == 0.0) & (np.ptp(self.ri.reshape(n, 3, -1), axis=2) == 0.0), dtype=np.uint8)
        self.zeta_ev = np.zeros((n, 3))
        self.grad = np.zeros((n, 2))
        self.depth = np.zeros(n)
        self.thin = bool(thin)
        self.thin_h, self.thin_out = np.full((n, 3), -1.0), np.tile([1.0, 0.0], (n, 1))
        self.thin_stat = np.zeros(4)              # steps; sum of the cells cut; sum of the cells that changed; largest changed in a step
        if self.thin:
            assert not (pool or vtilt or blend), "thin layer: on the cells with one level"
            self.thin_cells = ~self.standard & ~self.planar
            T = op.tables
            # the mean depth of each cell with its level at the lowest bed of each of its edges (water below the edge)
            self.thin_sill = (np.stack([T.depth(np.maximum(self.edge_low[:, i], T.zmin)) for i in range(3)], axis=1)
                              if thin_sill else np.zeros((n, 3)))
            self.thin_was = np.zeros(n, bool)
            if not tensor_full:
                plain = op._set_friction

                def thin_set_friction(eta, h, kc=None):
                    plain(eta, h, kc)
                    cut = self.thin_cells & (self.thin_out[:, 0] < 1.0) & (h > self.h_dry) & (self.thin_out[:, 1] > 0.0)
                    self.thin_stat[:3] += [1.0, cut.sum(), (cut != self.thin_was).sum()]
                    self.thin_stat[3] = max(self.thin_stat[3], float((cut != self.thin_was).sum()))
                    self.thin_was = cut
                    if not thin_friction:
                        return
                    # Manning at the thin layer depth: n_eff = n (h / h_T)^(5/3), both depths those of the step
                    # just taken (self.depth, as edges() left it). With the depth after the step over the h_T from
                    # before it the ratio ran away at a wetting front (time step 5e-12 s); cut at 1000.
                    ne = op.n_split_dry[cut] * np.minimum((self.depth[cut] / self.thin_out[cut, 1]) ** (5.0 / 3.0), 1.0e3)
                    d.subgrid_cell_neff[cut] = ne
                    op.friction.centroid_values[cut] = ne
                op._set_friction = thin_set_friction
        nb = d.neighbours
        self.interior = nb >= 0
        self.nbi = np.where(self.interior, nb, np.arange(n)[:, None])
        c = d.centroid_coordinates if at is None else np.asarray(at, float)
        self.dxe = d.get_edge_midpoint_coordinates().reshape(n, 3, 2) - c[:, None, :]
        dxn = np.where(self.interior[:, :, None], c[self.nbi] - c[:, None, :], 2.0 * self.dxe)     # a wall mirrors the cell
        if WALL_MIRROR == "normal":
            # ... across the wall's line, not through the middle of the edge: a point mirror puts the image up or
            # down the wall from the cell (8.3 m in a half cell of the slope test) and says the level there is the
            # cell's own, which flattens a surface that falls along the wall
            nrm = d.normals.reshape(n, 3, 2)
            dxn = np.where(self.interior[:, :, None], dxn, 2.0 * np.einsum("kej,kej->ke", self.dxe, nrm)[:, :, None] * nrm)
        self.M = np.linalg.solve(np.einsum("kij,kil->kjl", dxn, dxn), dxn.transpose(0, 2, 1))       # least squares through the cell's own value
        self.dxn = dxn
        self.ditch_cell = None
        self.rise = np.einsum("kij,kj->ki", dxn, np.where(self.tilt[:, None], plane, 0.0))         # of the cell's own plane, to each neighbour
        self.ne = np.where(self.interior, d.neighbour_edges, 0)
        self.row_min = rows.min(axis=2)                            # the lowest bed of each side of each edge
        if self.planar.any():
            # a planar cell's rows: each subface's bed less the rise of the plane from the centroid to it, so that
            # the kernel's shift (edge stage - zeta) puts the subface at (edge stage - edge depth) + its own offset
            cen, nodes, tris = d.centroid_coordinates, d.nodes, d.triangles
            a, b = nodes[tris[:, [1, 2, 0]]], nodes[tris[:, [2, 0, 1]]]                             # edge i: vertex i+1 -> i+2
            self.evec = b - a
            sj = (np.cumsum(self.rw, axis=1) - 0.5 * self.rw).reshape(n, 3, -1)                    # each subface's middle
            # a level side is one subface, the whole edge, and the kernel reads it from slot 0 on its own side and
            # from the last slot on the other: every slot holds the bed at the edge's midpoint. (With the unused
            # slots at an end of the edge the two sides took beds 5e-7 m apart and their fluxes did not cancel.)
            sj = np.where(self.flat.astype(bool)[:, :, None], 0.5, sj)
            xj = a[:, :, None, :] + sj[:, :, :, None] * (b - a)[:, :, None, :] - cen[:, None, None, :]
            up = np.einsum("kijc,kc->kij", xj, np.asarray(plane, float))
            # ... and no lower than the lowest bed of the cell's table, which is in that frame (clamp_rows)
            low = np.repeat(getattr(op.tables, "P", op.tables).zmin, 3)[:, None]
            self.rz_true, self.up = self.rz.copy(), up.reshape(3 * n, -1)      # variable tilt: the rows are made every step
            if DITCH_SLOPE:
                below = np.where(self.rw.reshape(n, 3, -1) > 0.0, self.rz_true.reshape(n, 3, -1) - self.plane_c[:, None, None] - up, 0.0)
                self.ditch_cell = self.planar & (below.min(axis=(1, 2)) < -DITCH_DROP)
                self.ditch_low_edge = below.min(axis=2) < -DITCH_DROP
                if DITCH_SLOPE >= 3:
                    Tt = op.tables
                    self.ditch_edge = self.ditch_cell.copy()
                    self.ditch_cell &= (Tt.ditch_share <= 0.5) & (Tt.ditch_elong >= DITCH_ELONG)
            if pool:
                # a pool alone cannot stand below the lowest of the cell's samples: the edge beds are no lower
                self.lift = np.where(np.repeat(self.planar, 3)[:, None], np.maximum(np.repeat(op.tables.raw_min, 3)[:, None] - self.rz, 0.0), 0.0)
            if blend:
                # the level part of a blended cell cannot stand below the lowest bed of its level table, which is
                # the mean of the lowest group of samples and lies above the lowest point of its edges. As for a
                # cell with one level (clamp_rows) the edge beds are no lower than that, by the level share:
                # (1 - theta) times this lift is added to the rows every step. (Without it an empty cell's level
                # stands above its lowest edge and presses on the cell below: a still pond below it starts to move.)
                self.lift = np.where(np.repeat(self.planar, 3)[:, None], np.maximum(np.repeat(op.tables.L.zmin, 3)[:, None] - self.rz, 0.0), 0.0)
            self.rz = np.ascontiguousarray(np.where(np.repeat(self.planar, 3)[:, None], np.maximum(self.rz - up.reshape(3 * n, -1), low), self.rz))
        self.op, self.tfull = op, None
        self.friction_form = friction_form
        self.dry_uphill_level = dry_uphill_level
        assert split_rule in ("fixed", "friction") and blend_source in ("momentum", "throughflow", "tailwater")
        # "tailwater" (2026-12-03): no discharge at all. theta = drop / fall cut to [0, 1] over the edges on the
        # downhill side of the cell (outward normal n with n . s > 0, s the way down the cell's plane):
        #   drop = eta of the cell - eta of the neighbour (levels at the centroids, as the blended storage has them),
        #   fall = |S_0| (x_neighbour - x_cell) . s, the fall of the cell's own plane between the two centroids.
        # An edge the cell's water does not reach (eta not above the edge's lowest true bed): 0, the terrain holds
        # it. A neighbour that is dry or whose level is not above that bed: 1, the edge is free. A wall: 0; any
        # other boundary: 1. blend_down "weighted": the mean over those edges with weights (n . s) length;
        # "single": the edge with the largest n . s alone.
        assert blend_down in ("weighted", "single")
        self.blend_down = blend_down
        # blend_source: the discharge whose friction slope sets theta. "momentum": the cell's own. "throughflow":
        # q = (1 / A) sum over the edges of (mass flux out) (edge midpoint - centroid), from the mass fluxes of the
        # step just taken, after the drain limiter. For a uniform discharge q the sum is A q exactly.
        self.blend_source = blend_source
        self.through = np.zeros((n, 2))
        mid = domain.edge_coordinates.reshape(n, 3, 2) - domain.centroid_coordinates[:, None, :]
        self._arm = mid / domain.areas[:, None, None]
        self.split_rule, self.split_relax = split_rule, split_relax
        self.omega = np.ones(n) if split_rule == "fixed" else np.zeros(n)
        self.omega_stat = np.zeros(3)             # steps, sum of the mean |change| a step in wet planar cells, largest
        s0 = np.hypot(*self.plane.T)
        self.s0 = np.where(self.planar & (s0 > 1.0e-9), s0, 0.0)             # no plane to speak of: theta, omega 0
        self.blend = op.tables if blend else None
        self.pool = op.tables if pool else None
        assert not (pool and blend)
        self.vt = op.tables if vtilt else None
        if vtilt:
            assert isinstance(op.tables, Tilt_tables) and tensor_full and not self.standard.any() and not pool and not blend
            assert (op.tables.planar == self.planar).all()
            self.shat = np.where((self.s0 > 0.0)[:, None], self.plane / np.maximum(s0, 1.0e-300)[:, None], 0.0)
            # the gradient that sets alpha: least squares through the cell's own level over its interior edges alone.
            # A boundary edge gives no level (a wall's mirror image is level with the cell whatever the water does)
            self.Ma = np.linalg.pinv(np.where(self.interior[:, :, None], dxn, 0.0))
            self.omega_eff = np.zeros(n)
            self.rows_now = self.rz_true.copy()
        if pool:
            assert isinstance(op.tables, Pool_tables) and tensor_full and self.planar.any()
            wall = np.zeros((n, 3), np.uint8)
            for (k, e), tag in d.boundary.items():
                wall[k, e] = type(d.boundary_map[tag]).__name__ == "Reflective_boundary"
            self.edge_wall = np.ascontiguousarray(wall)
            self.gdepth = np.zeros(n)
        self.cell_pool = np.full(n, -1.0e30)
        self.tail = np.full(n, 1.0e30)
        self.cell_lev = op.tables.lev if pool else np.full(n, -1.0e30)
        if not pool:
            self.edge_wall = np.zeros((n, 3), np.uint8)
        self.blend_relax = blend_relax
        self.level_at = "wet"                   # variable tilt (diagnostics): "centroid", gradients from the levels at the centroids
        self.tilt_lo, self.tilt_hi = tilt_ramp    # variable tilt: the ramp from no tilt to all of it, as shares of the plane's slope
        assert 0.0 <= self.tilt_lo < self.tilt_hi
        # variable tilt, diagnostics (the linearisation of 2026-12-03 was done with each of these the other way):
        self.limit_alpha = False                  # True: the gradient that sets alpha goes through the limiter (the pools of a staircase then keep alpha 0)
        self.edge_above_plane = None             # ALPHA_CONNECT: the edge's lowest bed above the cell's own plane at the edge midpoint
        self.one_sided = True                     # False: for alpha, two cells are neighbours only with water over the edge on both sides (likewise)
        self.unconnected = 0.0                    # 1: for alpha, a neighbour not connected stands on the plane (a still pond is then not a fixed point)
        self.blend_cap = blend_cap                # diagnostics: theta no larger than this (0: the cells stay level cells)
        assert blend_tilt in ("plane", "neighbours")
        self.blend_tilt = blend_tilt
        if blend:
            assert isinstance(op.tables, Blend_tables) and tensor_full and self.planar.any()
            self.down = np.where((self.s0 > 0.0)[:, None], -self.plane / np.maximum(s0, 1.0e-300)[:, None], 0.0)
            nrm = d.normals.reshape(n, 3, 2)
            ns = np.einsum("kij,kj->ki", nrm, self.down)
            wgt = np.maximum(ns, 0.0) * d.edgelengths.reshape(n, 3)
            if blend_down == "single":
                wgt = np.where(ns >= ns.max(axis=1)[:, None], wgt, 0.0)
            self.tw_w = wgt / np.maximum(wgt.sum(axis=1), 1.0e-300)[:, None]
            cc = d.centroid_coordinates
            self.tw_fall = self.s0[:, None] * np.einsum("kij,kj->ki", cc[self.nbi] - cc[:, None, :], self.down)
            wall = np.zeros((n, 3), bool)
            for (k, e), tag in d.boundary.items():
                wall[k, e] = type(d.boundary_map[tag]).__name__ == "Reflective_boundary"
            self.tw_wall = wall
            self.theta_raw = np.zeros(n)
            self.dtheta = np.zeros(3)             # steps, sum over steps of the mean |change| of theta in wet planar cells, largest
            self.probe, self.probe_hist = None, []
            self.theta_seen = 0.0                 # the largest theta any wet planar cell has had
        if tensor_full:
            assert not op.tensor and not op.directional and op.tables.extra is None and op.conveyance_friction
            op._set_friction = self.tensor_friction
        self.split = np.ascontiguousarray(np.full((n, 2), -1.0) if split is None else split, dtype=float)
        self.direction = np.ascontiguousarray(np.tile([1.0, 0.0], (n, 1)) if direction is None else direction, dtype=float)
        assert self.direction.shape == (n, 2) and np.allclose(np.hypot(*self.direction.T), 1.0)
        if DITCH_SLOPE:
            assert vtilt and self.ditch_cell is not None, "--ditch-slope: variable-tilt cells"
            self.ditch_dir = np.ascontiguousarray(op.tables.ditch_dir) if DITCH_SLOPE >= 3 else self.direction
            self.ds_n = np.where(self.interior, np.einsum("kij,kj->ki", self.dxn, self.ditch_dir), 0.0)    # to each neighbour, along the ditch
            self.ds_e = np.einsum("kij,kj->ki", self.dxe, self.ditch_dir)                                   # to each edge's midpoint
            self.ditch_nb = np.ones((n, 3), bool)
            if DITCH_SLOPE >= 5:
                self.ditch_nb = self.interior & self.ditch_low_edge & (np.abs(self.ds_n) >= DITCH_ALONG * np.hypot(self.dxn[:, :, 0], self.dxn[:, :, 1]))
                before = int(self.ditch_cell.sum())
                self.ditch_cell &= self.ditch_nb.any(axis=1)
                print(f"==> ditch slope 5: {before - int(self.ditch_cell.sum())} cells have no neighbour along their ditch and are not marked; neighbours along the ditch a marked cell: "
                      f"{np.bincount(self.ditch_nb[self.ditch_cell].sum(axis=1), minlength=4).tolist()} cells with 0 / 1 / 2 / 3", flush=True)
            self.ditch_stat = np.zeros(3)             # calls, cell-calls with a slope, cell-calls where the limiter cut it
            print(f"==> ditch slope (--ditch-slope) {DITCH_SLOPE}: {int(self.ditch_cell.sum())} of {int(self.planar.sum())} planar cells hold a ditch", flush=True)
            if DITCH_SLOPE >= 3:
                Tt, e = op.tables, self.ditch_edge
                print(f"    direction from the bed: {int(e.sum())} cells have a low subface on an edge; of them {int((e & (Tt.ditch_share > 0.5)).sum())} have more than half low, "
                      f"{int((e & (Tt.ditch_share <= 0.5) & (Tt.ditch_elong < DITCH_ELONG)).sum())} have low ground with elongation under {DITCH_ELONG:g}; elongation of the marked cells 5/50/95% "
                      f"{np.percentile(Tt.ditch_elong[self.ditch_cell], [5, 50, 95]).round(1) if self.ditch_cell.any() else '-'}; |x part| of their direction 5/50/95% "
                      f"{np.percentile(np.abs(self.ditch_dir[self.ditch_cell, 0]), [5, 50, 95]).round(3) if self.ditch_cell.any() else '-'}", flush=True)
        self.fn = library()
        self.cap_out = np.ones(3 * n)                 # the edge cap's factor of each cell's side at each edge, last call
        ctypes.c_void_p.in_dll(self.fn.dll, "mixed_cap_out").value = self.cap_out.ctypes.data if EDGE_CAP else None
        self.cap_cells, self.cap_min, self.cap_calls, self.cap_wet = np.zeros(n, np.int64), np.ones(n), 0, np.zeros(n, np.int64)
        if EDGE_CAP:
            print(f"==> edge cap (--edge-cap) {EDGE_CAP}: " + ("applied" if EDGE_CAP == 1 else ("counted only, not applied" if EDGE_CAP == 2 else "counted only, the momentum form (u_n^2 h against |q| area / inradius x speed)")), flush=True)
        if getattr(d, "_subgrid_slot_flux", None) is None:
            d._subgrid_slot_flux, d._subgrid_cell_pres = np.zeros((3 * n, 3)), np.zeros((n, 2))
            d._subgrid_phi, d.subgrid_limited_cell_steps = np.ones(n), 0
        if d.max_speed is None:
            d.max_speed = np.zeros(n)
        self.limited = np.zeros(2)                # cell-steps with the stage, the depth gradient cut back
        # the volume that has crossed the boundary, with the draining limiter's scaling of each step (the domain's
        # boundary flux integral is taken before the limiter and overstates the outflow of a limited boundary cell)
        self.bedges = np.flatnonzero(d.neighbours.reshape(-1) < 0)
        self.boundary_volume = 0.0
        self.calls = 0
        orig = d.distribute_to_vertices_and_edges

        def distribute(*args, **kwargs):
            orig(*args, **kwargs)
            if d.multiprocessor_mode != 2:          # unified: the device does it (core_planar_edges)
                self.edges()
        d.distribute_to_vertices_and_edges = distribute
        d.compute_fluxes = self.compute_fluxes
        self._gpu_dom = None
        if d.multiprocessor_mode == 2:
            self._gpu_check()
            d.subgrid_gpu_init = self._gpu_init

    def _gpu_check(self):
        """Compute mode unified runs only the configuration of core_planar.c: say what else is set."""
        T, op = self.vt, self.op
        bad = [name for name, on in (
            ("standard cells", self.standard.any()), ("thin layer", self.thin), ("pools", self.pool is not None),
            ("blend", self.blend is not None), ("--ditch-slope", bool(DITCH_SLOPE)), ("--tilt-sheet", bool(TILT_SHEET)),
            ("--edge-cap", bool(EDGE_CAP)), ("MIXED_NEFF_GUARD", bool(NEFF_GUARD)), ("MIXED_KC_SLOW", bool(KC_SLOW)),
            ("fixed shares (split)", bool((self.split >= 0.0).any())), ("tables other than Tilt_tables_lean store 2",
             not (isinstance(T, Tilt_tables_lean) and T.store == 2)),
            ("no conveyance floor groups", KC_FLOOR > 0.0 and T.kb is None), ("friction form " + self.friction_form, self.friction_form != "paths"),
            ("no whole tensor friction (tensor_full)", op._set_friction != self.tensor_friction),
            ("a tensor other than the identity", not (np.all(T.tR[:, :, 0] == 1.0) and np.all(T.tR[:, :, 1] == 0.0) and np.all(T.tR[:, :, 2] == 1.0))),
            ("limit_alpha / unconnected / level_at / fixed (diagnostics)", self.limit_alpha or self.unconnected != 0.0 or self.level_at != "wet" or T.fixed is not None),
            ("no draining limiter", not getattr(self.domain, "subgrid_drain_limiter", False)), ("no conveyance split", not op.conveyance_split),
            ("--kc-floor 0", not KC_FLOOR > 0.0),
            ("more than one MPI rank (alpha has no halo exchange)", getattr(self.domain, "numproc", 1) > 1),
        ) if on]
        if bad:
            raise NotImplementedError("planar cells in compute mode unified do not support: " + ", ".join(bad))

    def _gpu_init(self, gpu_dom):
        """Compute mode unified, on the first step: the subgrid's own mapping with the planar table P (the cells
        with one level take their level and conveyance from it), then the planar cells' arrays (core_planar.h)."""
        from anuga.shallow_water.sw_domain_gpu_ext import subgrid_set_planar_gpu
        d, op, T = self.domain, self.op, self.vt
        op.tables = T.P
        try:
            op._init_gpu(gpu_dom)
        finally:
            op.tables = T
        n, c = self.n, (lambda a, t=np.float64: np.ascontiguousarray(a, dtype=t))
        ipl = np.full(n, -1, np.int64)
        ipl[T.ix] = np.arange(len(T.ix))
        plane = np.where(self.tilt[:, None], self.plane, 0.0)
        if self.edge_above_plane is None:
            self.edge_above_plane = self.edge_low - (self.plane_c[:, None] + np.einsum("kej,kj->ke", self.dxe, self.plane))
        if self.tfull is None:
            self._tfull_dev = np.zeros((n, 5))
        else:
            self._tfull_dev = c(np.stack(self.tfull, axis=1))
        one = lambda a, t=np.float64: c(a, t) if np.size(a) else np.zeros(1, t)
        nbmax, bstart, bc, bw, nb, bv = T.kb if T.kb is not None else (1, np.zeros((1, 2), np.int64), np.zeros((1, 1)), np.zeros((1, 1)), np.zeros(1, np.int64), np.zeros((1, 1)))
        arr = dict(planar=c(T.planar, np.uint8), ipl=ipl, plane=c(plane), plane_c=c(self.plane_c), shat=c(self.shat), s0=c(self.s0),
                   Mls=c(self.M), Ma=c(self.Ma), dxe=c(self.dxe), evec=c(self.evec), rise=c(self.rise), edge_low=c(self.edge_low),
                   edge_ap=c(self.edge_above_plane), rz_true=c(self.rz_true), up=c(self.up), row_w=c(self.rw), flat=c(self.flat, np.uint8),
                   s0s=one(T.s0), S0=one(T.S0), in0=one(T.in0), s1=one(T.s1), S1=one(T.S1), R1=one(T.R1),
                   in1=one(T.in1 if T.in1 is not None else T.in0), pr0p=one(T.pr0p), pinmax=one(T.pinmax[T.ix]), s1lo=one(T.s1lo[T.ix]),
                   bstart=one(bstart, np.int64), nbin=one(nb, np.int64), bc=one(bc), bw=one(bw), bv=one(bv),
                   alpha=T.alpha, alpha_next=T.alpha_next, mwr=T.mwr, zmin_now=T.zmin_now, kc=T.kc, frac=T.frac, w=T.w, tfull=self._tfull_dev)
        for k in ("alpha", "alpha_next", "mwr", "zmin_now", "kc", "frac", "w"):
            assert arr[k].flags.c_contiguous and arr[k].dtype == np.float64
        self._gpu_arrays = arr                       # the device maps these addresses: keep them alive
        subgrid_set_planar_gpu(gpu_dom, arr, int(self.nsub), int(T.M), int(len(T.ix)), int(nbmax),
                               float(self.tilt_lo), float(self.tilt_hi), float(self.min_sub), float(self.h_dry), float(self.beta),
                               float(KC_FLOOR), float(getattr(T, "tfloor", 1.0e-3)), int(ALPHA_CONNECT))
        self._gpu_dom = gpu_dom
        print(f"==> planar cells on the device (compute mode unified): {len(T.ix):,} variable-tilt of {n:,} cells, {T.M:,} samples a cell", flush=True)

    def gpu_sync(self):
        """Unified: the device's alpha, levels and conveyance back into the tables' arrays (for diagnostics)."""
        if self._gpu_dom is not None:
            from anuga.shallow_water.sw_domain_gpu_ext import subgrid_sync_planar_gpu
            subgrid_sync_planar_gpu(self._gpu_dom)

    def edges_tilt(self):
        """Variable-tilt cells (Tilt_tables). With a the cell's alpha (the storage's, one step behind) and an the
        new one from the levels now:
          levels      wl, the mean level of each cell's water where it is wet
          connected   as edges(), with the depth over an edge  a (depth above the plane) + (1 - a) (level - lowest bed)
          an          from the least-squares gradient of wl over the interior edges (a boundary edge is left out), not
                      limited: for this, two wet cells are neighbours when either has water over the edge between
                      them, and any other neighbour (dry, or the edge dry on both sides) has the cell's own level.
                      Its part along the plane's gradient as a share s of the plane's slope, through a ramp:
                      an = (s - tilt_lo) / (tilt_hi - tilt_lo) cut to [0, 1]. A pond (s under tilt_lo) is a cell with
                      one level whatever its small motions, a sheet (s over tilt_hi) the planar cell: both ends lie
                      inside a flat part of the ramp, so neither state sits on a kink.
          edges       Gw = an GwP + (1 - an) an S0, GwP the planar cell's limited gradient (unconnected neighbours on
                      the plane); water below the plane at the centroid: a S0 (the storage's surface) and no gravity
          beds        the rows in the frame of the storage's surface, true bed - a rise, carried back by
                      a (GwP - GdP), GdP the planar cell's limited gradient of the depth above the plane
        a = an = 1 is the planar cell term for term, a = an = 0 the cell with one level."""
        T = self.vt
        a = T.alpha
        w, h = self.stage.centroid_values, self.depth
        h[:] = np.maximum(w - self.elev.centroid_values, 0.0)
        se, ze = self.stage.edge_values, self.zeta_ev
        self.height.edge_values[:] = h[:, None]
        self.xmom.edge_values[:] = self.xmom.centroid_values[:, None]
        self.ymom.edge_values[:] = self.ymom.centroid_values[:, None]
        self.calls += 1
        nb = self.nbi
        wet = h > self.h_dry
        wl = w + a * T.mwr if self.level_at == "wet" else w.copy()
        over = a[:, None] * (w - self.plane_c)[:, None] + (1.0 - a)[:, None] * (w[:, None] - np.maximum(self.edge_low, T.zmin_now[:, None]))
        conn = self.interior & wet[:, None] & wet[nb] & (over > self.min_sub) & (over[nb, self.ne] > self.min_sub)
        dwc = wl[nb] - wl[:, None]
        dw = np.where(conn, dwc, np.where(self.interior, self.rise, 0.0))
        gw = np.einsum("kij,kj->ki", self.M, dw)
        pw = limit(dw, np.einsum("kej,kj->ke", self.dxe, gw), self.beta)
        GwP = pw[:, None] * gw
        conna = conn
        if ALPHA_CONNECT:
            # 2026-12-15 (MIXED_ALPHA_CONNECT=1): for alpha, two wet cells are neighbours when BOTH would have water over the
            # shared edge with their surfaces at full tilt: depth above the own plane at the centroid more than the edge's lowest
            # bed stands above the own plane at the edge. A sheet's staircase stays connected (the planar surface lies over the
            # ground at the edge); water falling over a crest does not (the lower cell's full-tilt surface is far below the
            # crest), so the drop over a weir no longer sets the pool cell beside it to full tilt.
            if self.edge_above_plane is None:
                self.edge_above_plane = self.edge_low - (self.plane_c[:, None] + np.einsum("kej,kj->ke", self.dxe, self.plane))
            ft = np.where(self.tilt[:, None], (w - self.plane_c)[:, None] - self.edge_above_plane, w[:, None] - self.edge_low) > self.min_sub
            conna = self.interior & wet[:, None] & wet[nb] & ft & ft[nb, self.ne]
        elif self.one_sided:
            # for alpha, two wet cells are neighbours when either has water over the edge between them: the pools
            # of a staircase (each cell's water at its downhill side, the edge dry on the lower cell's side) are
            conna = self.interior & wet[:, None] & wet[nb] & ((over > self.min_sub) | (over[nb, self.ne] > self.min_sub))
        sheet = None
        if TILT_SHEET:
            if self.prmin is None:
                self.prmin = T.pr.min(axis=1)
            sheet = (w - self.plane_c) > (1.0 - a) * self.prmin + self.min_sub
            if TILT_SHEET >= 3:
                # ... and holds it over the cell, not at one corner: the mean depth of the water above the plane
                # is more than min_sub. Computed only where the plane is partly covered.
                if self.prmax is None:
                    self.prmax = T.pr.max(axis=1)
                full = (w - self.plane_c) > (1.0 - a) * self.prmax + self.min_sub
                part = np.flatnonzero(sheet & ~full & wet)          # a dry cell's alpha is 0 whatever the test says
                if len(part) and SHEET_SLOW:
                    cover = np.maximum((w - self.plane_c)[part, None] - (1.0 - a)[part, None] * T.pr[part], 0.0).mean(axis=1)
                    sheet[part] = cover > self.min_sub
                elif len(part):
                    # mean of max(D - (1 - a) r, 0) over the samples: with the rises sorted and their running sums,
                    # (count D - (1 - a) sum) / M over the samples with r < D / (1 - a); a < 1 here (full is false)
                    if self.pr_sorted is None:
                        self.pr_sorted = np.sort(T.pr, axis=1)
                        self.pr_running = np.cumsum(self.pr_sorted, axis=1)
                    D, om = (w - self.plane_c)[part], (1.0 - a)[part]
                    M = self.pr_sorted.shape[1]
                    lo, hi = np.zeros(len(part), np.int64), np.full(len(part), M, np.int64)
                    for _ in range(int(np.ceil(np.log2(M))) + 1):       # count of samples with (1 - a) r < D, by bisection
                        mid = (lo + hi) >> 1
                        below = (lo < hi) & (om * self.pr_sorted[part, np.minimum(mid, M - 1)] < D)
                        lo, hi = np.where(below, mid + 1, lo), np.where(below | (lo >= hi), hi, mid)
                    cnt = lo
                    ssum = np.where(cnt > 0, self.pr_running[part, np.maximum(cnt - 1, 0)], 0.0)
                    sheet[part] = (cnt * D - om * ssum) / M > self.min_sub
            conna = conn | (conna & sheet[:, None])
        dwa = np.where(conna, dwc, self.unconnected * self.rise)
        ga = np.einsum("kij,kj->ki", self.Ma, dwa)
        qa = np.einsum("kej,kj->ke", self.dxe, ga)
        pa = limit(np.where(self.interior, dwa, qa), qa, self.beta) if self.limit_alpha else 1.0     # a boundary edge does not limit
        along = pa * np.einsum("kj,kj->k", ga, self.shat) / np.maximum(self.s0, 1.0e-300)
        # a ramp: no tilt while the surface falls by less than tilt_lo of the plane's slope (a pond, and a still
        # pond is then a cell with one level whatever its small motions), all of it from tilt_hi on (a sheet)
        an = np.where(wet & (self.s0 > 0.0), np.clip((np.nan_to_num(along) - self.tilt_lo) / (self.tilt_hi - self.tilt_lo), 0.0, 1.0), 0.0)
        if TILT_SHEET >= 2:
            an = np.where(sheet, an, 0.0)
        if T.fixed is not None:
            an = np.full(self.n, float(T.fixed))
        T.alpha_next[:] = an
        self.along_raw = along
        Gw = an[:, None] * GwP + ((1.0 - an) * an * self.s0)[:, None] * self.shat
        low = self.planar & (w - self.plane_c <= self.min_sub)
        Gw[low] = a[low, None] * self.plane[low]
        self.grad[:] = Gw
        self.grad[low] = 0.0
        if DITCH_SLOPE:
            # the one-level share of a cell that holds a ditch: a slope along the ditch from the connected neighbours
            cd = conn & self.ditch_nb
            sn = np.where(cd, self.ds_n, 0.0)
            dws = np.where(cd, dwc, 0.0)
            den = (sn * sn).sum(axis=1)
            use = self.ditch_cell & wet & (den > 0.0)
            if DITCH_SLOPE in (2, 4, 5):
                use &= low
            gd = np.where(use, (sn * dws).sum(axis=1) / np.maximum(den, 1.0e-300), 0.0)
            pd = limit(dws, np.where(cd, self.ds_e * gd[:, None], 0.0), self.beta)
            Gs = ((1.0 - an) * pd * gd)[:, None] * self.ditch_dir
            Gw = Gw + Gs
            self.grad += Gs
            self.ditch_stat += [1.0, float((gd != 0.0).sum()), float(((gd != 0.0) & (pd < 0.999)).sum())]
        dh = np.where(conn, dwc - self.rise, 0.0)
        gh = np.einsum("kij,kj->ki", self.M, dh)
        ph = limit(dh, np.einsum("kej,kj->ke", self.dxe, gh), self.beta)
        Bv = a[:, None] * np.where(low[:, None], self.plane, GwP - ph[:, None] * gh)
        se[:] = w[:, None] + np.einsum("kej,kj->ke", self.dxe, Gw)
        ze[:] = se - np.einsum("kej,kj->ke", self.dxe, Bv)
        self.dref[:] = a * np.maximum(w - self.plane_c, 0.0)
        self.tilt_w[:] = np.einsum("kej,kj->ke", self.evec, Gw)
        self.tilt_z[:] = np.einsum("kej,kj->ke", self.evec, Bv)
        self.rows_now = np.ascontiguousarray(np.maximum(self.rz_true - np.repeat(a, 3)[:, None] * self.up, np.repeat(T.zmin_now, 3)[:, None]))
        self.omega_eff[:] = a * self.omega
        self.limited += [(pw < 0.999).sum(), (ph < 0.999).sum()]

    def edges(self):
        if self.vt is not None:
            return self.edges_tilt()
        w, h = self.stage.centroid_values, self.depth
        h[:] = np.maximum(w - self.elev.centroid_values, 0.0)
        se, ze = self.stage.edge_values, self.zeta_ev
        se[:] = w[:, None]
        ze[:] = w[:, None]
        self.height.edge_values[:] = h[:, None]
        self.xmom.edge_values[:] = self.xmom.centroid_values[:, None]
        self.ymom.edge_values[:] = self.ymom.centroid_values[:, None]
        self.grad[:] = 0.0
        self.calls += 1
        std, nb = self.standard, self.nbi
        wet = h > self.h_dry
        tilt, pl = self.tilt, self.planar
        lev = None
        if self.pool is not None:
            # pool-and-sheet cells: those with a sheet are planar cells at the sheet's level; the pools alone are
            # cells with one level (no tilt, no gravity, the true beds at the edges)
            B = self.pool
            lev = pl & (B.kind == 0)
            pl = pl & ~lev
            w = np.where(self.planar, np.where(lev, B.pl, B.es), w)
            se[:] = w[:, None]
            ze[:] = w[:, None]
        over = np.where(std[:, None], h[:, None], w[:, None] - self.row_min)        # each cell's depth over each of its edges
        if pl.any() or lev is not None:
            over = np.where(pl[:, None], (w - self.plane_c)[:, None], over)         # a planar cell: its depth above its plane
        if lev is not None:
            over = np.where(lev[:, None], -1.0e30, over)
        conn = self.interior & wet[:, None] & wet[nb] & (over > self.min_sub) & (over[nb, self.ne] > self.min_sub)
        # a planar cell's neighbour that it is not connected to stands on the cell's plane at the cell's own depth
        ext = np.where(pl[:, None] & self.interior, self.rise, 0.0)
        if self.dry_uphill_level:
            ext = np.minimum(ext, 0.0)
        dw = np.where(conn, w[nb] - w[:, None], ext)
        gw = np.einsum("kij,kj->ki", self.M, dw)
        qw = np.einsum("kej,kj->ke", self.dxe, gw)
        pw = limit(dw, qw, self.beta)
        if not self.slope_subgrid:
            pw = np.where(tilt, pw, 0.0)
        Gw = pw[:, None] * gw
        low = pl & (w - self.plane_c <= self.min_sub)                # water below the plane: parallel to it
        Gw[low] = self.plane[low]
        if lev is not None:
            Gw[lev] = 0.0
        gravity = None
        if self.blend is not None and self.blend_tilt == "plane":
            Gw = np.where(pl[:, None], self.blend.theta[:, None] * self.plane, Gw)
            low = np.zeros(self.n, bool)
        elif self.blend is not None:
            # theta times the planar cell's own tilt (from its neighbours, limited; the plane's where the water is
            # below the plane) and theta times its gravity (none where the water is below the plane)
            gravity = np.where(pl[:, None], self.blend.theta[:, None] * np.where(low[:, None], 0.0, Gw), Gw)
            Gwp, Gw = Gw, np.where(pl[:, None], self.blend.theta[:, None] * Gw, Gw)
        se += np.einsum("kej,kj->ke", self.dxe, Gw)
        self.grad[:] = Gw
        self.grad[low] = 0.0
        if gravity is not None:
            self.grad[:] = gravity
        # the standard cells' depth: what the neighbour's stage stands above this cell's own plane, carried to it
        dh = np.where(conn, dw - self.rise, 0.0)
        gh = np.einsum("kij,kj->ki", self.M, dh)
        qh = np.einsum("kej,kj->ke", self.dxe, gh)
        ph = limit(dh, qh, self.beta)
        Gd = ph[:, None] * gh
        Gd[low] = 0.0
        if lev is not None:
            Gd[lev] = -self.plane[lev]                                   # stage less the rise of the plane: the true bed
        if self.blend is not None and self.blend_tilt == "plane":
            Gd = np.where(pl[:, None], Gw - self.plane, Gd)              # stage less depth above the plane is the plane: the true bed
        elif self.blend is not None:
            # the bed at the edges: the planar cell's (stage less depth above the plane) by theta, the true bed by the rest
            t1 = self.blend.theta[:, None]
            Gd = np.where(pl[:, None], Gw - (t1 * (Gwp - Gd) + (1.0 - t1) * self.plane), Gd)
        ze[:] = np.where(tilt[:, None], w[:, None] + np.einsum("kej,kj->ke", self.dxe, Gd), se)     # centroid stage + (edge depth - centroid depth)
        if pl.any() or lev is not None:
            pz = self.planar
            self.dref[:] = np.where(pl, np.maximum(w - self.plane_c, 0.0), 0.0)
            self.tilt_w[:] = np.where(pl[:, None], np.einsum("kej,kj->ke", self.evec, Gw), 0.0)
            self.tilt_z[:] = np.where(pz[:, None], np.einsum("kej,kj->ke", self.evec, Gw - Gd), 0.0)
        if lev is not None:
            # the pool beside a sheet, where it shows above the sheet; gravity along the sheet on the sheet's columns
            self.cell_pool[:] = np.where(self.planar & (B.kind == 2), B.pl, -1.0e30)
            self.gdepth[:] = np.where(self.planar, np.where(B.kind == 2, B.vs, np.where(lev, 0.0, h)), h)
            self.lev = lev
        self.limited += [(pw[tilt] < 0.999).sum(), (ph[tilt] < 0.999).sum()]
        if self.thin:
            self.thin_h[:] = np.where(self.thin_cells[:, None], np.maximum(h[:, None] - self.thin_sill, 0.0), -1.0)

    def tensor_friction(self, eta, h, kc=None):
        """The whole tensor friction, in place of the operator's _set_friction (called after every step). In the
        principal axes of K = Kc R the rates are cL <= cT. The Manning coefficient is set so that the step's own
        semi-implicit term has the rate cL on both components; the transverse one is taken the rest of the way to
        cT here, after the step, with the rates that step used."""
        d, T = self.domain, self.op.tables
        X, Y = self.xmom.centroid_values, self.ymom.centroid_values
        f0 = d._subgrid_slot_flux[self.bedges, 0]                    # of the step just taken (zero before the first)
        self.boundary_volume += (d.timestep or 0.0) * float((np.where(f0 < 0.0, d._subgrid_phi[self.bedges // 3], 1.0) * f0).sum())
        if self.tfull is not None:
            tx, ty, c0, cl, ct = self.tfull
            dt = d.timestep
            drop = np.where(ct > c0, 1.0 - (1.0 + dt * c0) / (1.0 + dt * ct), 0.0)
            dropl = np.where(cl > c0, 1.0 - (1.0 + dt * c0) / (1.0 + dt * cl), 0.0)
            qT, qL = tx * X + ty * Y, ty * X - tx * Y
            X -= drop * qT * tx + dropl * qL * ty
            Y -= drop * qT * ty - dropl * qL * tx
        kc = T.conveyance(eta) if kc is None else kc
        L = T.tlev.shape[1]
        j = np.clip((T.tlev <= eta[:, None]).sum(axis=1) - 1, 0, L - 2)
        r = np.arange(len(eta))
        l0, l1 = T.tlev[r, j], T.tlev[r, j + 1]
        f = np.clip((eta - l0) / np.maximum(l1 - l0, 1e-12), 0.0, 1.0)[:, None]
        R = (1 - f) * T.tR[r, j] + f * T.tR[r, j + 1]
        a, b, dd = R[:, 0], R[:, 1], R[:, 2]
        if self.pool is not None:
            # the tensor at the sheet's level
            el, ep = self.pool.levels()
            j = np.clip((T.tlev <= ep[:, None]).sum(axis=1) - 1, 0, L - 2)
            l0, l1 = T.tlev[r, j], T.tlev[r, j + 1]
            f = np.clip((ep - l0) / np.maximum(l1 - l0, 1e-12), 0.0, 1.0)[:, None]
            R = (1 - f) * T.tR[r, j] + f * T.tR[r, j + 1]
            a, b, dd = R[:, 0], R[:, 1], R[:, 2]
            plain_shut = np.minimum(a, dd) <= getattr(T, "tfloor", 1.0e-3) * (1.0 + 1.0e-9)
        BK = self.blend if self.blend is not None else (self.pool if self.pool is not None else self.vt)
        if BK is not None:
            # K = (1 - theta) Kc_L I + theta Kc_P R_P, whole; kc is then 1 below
            kl, kp = BK.conveyance_parts(eta)
            t1 = BK.theta
            # the planar table's own tensor, for the friction slope of the through-flow
            pm, ph_ = 0.5 * (a + dd), 0.5 * (a - dd)
            prad, pth = np.hypot(ph_, b), 0.5 * np.arctan2(2.0 * b, a - dd)
            self._planarK = (kp * (pm + prad), kp * np.maximum(pm - prad, 1.0e-6 * pm), np.cos(pth), np.sin(pth),
                             np.minimum(a, dd) <= getattr(T, "tfloor", 1.0e-3) * (1.0 + 1.0e-9))
            a, b, dd = (1.0 - t1) * kl + t1 * kp * a, t1 * kp * b, (1.0 - t1) * kl + t1 * kp * dd
            kc = np.ones_like(a)
        mean, half = 0.5 * (a + dd), 0.5 * (a - dd)
        rad = np.hypot(half, b)
        th = 0.5 * np.arctan2(2.0 * b, a - dd)                       # the axis of the larger conveyance
        cx, sx = np.cos(th), np.sin(th)
        KL, KT = kc * (mean + rad), kc * np.maximum(mean - rad, 1.0e-6 * (mean if BK is not None else 1.0))
        qL, qT = cx * X + sx * Y, -sx * X + cx * Y
        qn = np.hypot(qL, qT)
        ok = (KT > 0.0) & (h > 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            # no conveyance across (the ratio is at its floor: the ground between the ditches is dry): a constraint,
            # not a resistance. The flow along is resisted as if alone and what there is across is removed; left
            # in, a discharge across of a thousandth of the one along doubles the friction along.
            shut = np.minimum(a, dd) <= getattr(T, "tfloor", 1.0e-3) * (1.0 + 1.0e-9)
            if BK is not None:
                shut = KT <= getattr(T, "tfloor", 1.0e-3) * (1.0 + 1.0e-9) * KL
            if self.pool is not None:
                shut = np.where(t1 >= 1.0, plain_shut, shut)
            aL, aT = np.abs(qL), np.abs(qT)
            if self.friction_form == "uncoupled":
                # each axis resisted by its own discharge alone
                cl, ct = d.g * h * aL / KL ** 2, d.g * h * aT / KT ** 2
            elif self.friction_form == "paths":
                # two paths: a sheet of conveyance KT both ways, resisted by the whole slope, and beside it a
                # channel of conveyance Kd = KL - KT along, resisted by the slope along only:
                #   qT = KT ST / sqrt|S|,  qL = KT SL / sqrt|S| + Kd SL / sqrt|SL|.
                # With |S| = m^2 and SL = m^2 c: aT = KT m sqrt(1 - c^2), aL = m (KT c + Kd sqrt(c)); c by bisection.
                Kd = np.maximum(KL - KT, 0.0)
                lo, hi = np.zeros_like(aL), np.ones_like(aL)
                for _ in range(40):
                    c = 0.5 * (lo + hi)
                    up = aT * (KT * c + Kd * np.sqrt(c)) - aL * KT * np.sqrt(1.0 - c * c) > 0.0
                    hi, lo = np.where(up, c, hi), np.where(up, lo, c)
                c = 0.5 * (lo + hi)
                m = np.where(c > 0.5, aL / (KT * c + Kd * np.sqrt(c)), aT / (KT * np.sqrt(1.0 - c * c)))
                m = np.where(qn > 0.0, m, 0.0)
                ct = d.g * h * m / KT
                cl = d.g * h * m * np.sqrt(c) / (KT * np.sqrt(c) + Kd)
            else:
                vn = np.hypot(qL / KL, qT / KT)
                cl = d.g * h * vn / KL
                ct = cl * KL / KT
            if self.blend is not None or self.split_rule == "friction":
                # the friction slope the discharge implies, in the axes of K
                if self.friction_form == "paths":
                    SL, ST = m * m * c, m * m * np.sqrt(1.0 - c * c)
                elif self.friction_form == "uncoupled":
                    SL, ST = (aL / KL) ** 2, (aT / KT) ** 2
                else:
                    SL, ST = vn * aL / KL, vn * aT / KT
                SL, ST = np.where(shut, (aL / KL) ** 2, SL) * np.sign(qL), np.where(shut, 0.0, ST) * np.sign(qT)
            if self.split_rule == "friction":
                dt = d.timestep if d.timestep else 0.0
                # across the ditches: the direction given, not K's axis (the two agree where K is not isotropic)
                Sx, Sy = cx * SL - sx * ST, sx * SL + cx * ST
                Sacross = np.abs(Sy * self.direction[:, 0] - Sx * self.direction[:, 1])
                raw = np.where(ok & (self.s0 > 0.0), Sacross / np.maximum(self.s0, 1.0e-300), 0.0)
                raw = np.clip(np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
                new = raw if self.split_relax <= 0.0 else self.omega + (raw - self.omega) * dt / (self.split_relax + dt)
                wetp = self.planar & (h > self.h_dry)
                if wetp.any():
                    ch = np.abs(new - self.omega)[wetp]
                    self.omega_stat[:2] += [1.0, ch.mean()]
                    self.omega_stat[2] = max(self.omega_stat[2], ch.max())
                self.omega[:] = new
            if self.blend is not None:
                # ... then along the way down the plane
                Sx, Sy = cx * SL - sx * ST, sx * SL + cx * ST
                if self.blend_source == "tailwater":
                    nbk = self.nbi
                    reach = eta[:, None] > self.edge_low + self.h_dry
                    free = (h[nbk] <= self.h_dry) | (eta[nbk] <= self.edge_low + self.h_dry)
                    te = np.clip((eta[:, None] - eta[nbk]) / np.maximum(self.tw_fall, 1.0e-12), 0.0, 1.0)
                    te = np.where(self.tw_fall > 1.0e-12, te, 0.0)
                    te = np.where(self.interior, np.where(free, 1.0, te), np.where(self.tw_wall, 0.0, 1.0))
                    te = np.where(reach, te, 0.0)
                    tw = (self.tw_w * te).sum(axis=1)
                if self.blend_source == "throughflow":
                    # the discharge through the cell from its edge mass fluxes, through the planar table's own tensor
                    n3 = len(h)
                    f = d._subgrid_slot_flux[:, 0].reshape(n3, 3)                 # into the cell, before the limiter
                    phi = d._subgrid_phi
                    nb = d.neighbours.reshape(n3, 3)
                    f = np.where(f < 0.0, phi[:, None] * f, np.where(nb >= 0, phi[np.maximum(nb, 0)], 1.0) * f)
                    self.through[:] = -(f[:, :, None] * self._arm).sum(axis=1)
                    pKL, pKT, pcx, psx, pshut = self._planarK
                    pKd = np.maximum(pKL - pKT, 0.0)
                    gL, gT = pcx * self.through[:, 0] + psx * self.through[:, 1], -psx * self.through[:, 0] + pcx * self.through[:, 1]
                    bL, bT = np.abs(gL), np.abs(gT)
                    assert self.friction_form == "paths"
                    lo, hi = np.zeros_like(bL), np.ones_like(bL)
                    for _ in range(40):
                        c2 = 0.5 * (lo + hi)
                        up = bT * (pKT * c2 + pKd * np.sqrt(c2)) - bL * pKT * np.sqrt(1.0 - c2 * c2) > 0.0
                        hi, lo = np.where(up, c2, hi), np.where(up, lo, c2)
                    c2 = 0.5 * (lo + hi)
                    m2 = np.where(c2 > 0.5, bL / (pKT * c2 + pKd * np.sqrt(c2)), bT / (pKT * np.sqrt(1.0 - c2 * c2)))
                    m2 = np.where(bL + bT > 0.0, m2, 0.0)
                    pSL, pST = m2 * m2 * c2, m2 * m2 * np.sqrt(1.0 - c2 * c2)
                    pSL, pST = np.where(pshut, (bL / pKL) ** 2, pSL) * np.sign(gL), np.where(pshut, 0.0, pST) * np.sign(gT)
                    Sx, Sy = pcx * pSL - psx * pST, psx * pSL + pcx * pST
                raw = np.where(ok & (self.s0 > 0.0), (Sx * self.down[:, 0] + Sy * self.down[:, 1]) / np.maximum(self.s0, 1.0e-300), 0.0)
                if self.blend_source == "tailwater":
                    raw = np.where((self.s0 > 0.0) & (h > self.h_dry), tw, 0.0)
                raw = np.clip(np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=0.0), 0.0, self.blend_cap)
                B = self.blend
                self.theta_raw[:] = raw
                dt = d.timestep if d.timestep else 0.0
                new = raw if self.blend_relax <= 0.0 else B.theta + (raw - B.theta) * dt / (self.blend_relax + dt)
                wetp = self.planar & (h > self.h_dry)
                if wetp.any():
                    ch = np.abs(new - B.theta)[wetp]
                    self.dtheta += [1.0, ch.mean(), 0.0]
                    self.dtheta[2] = max(self.dtheta[2], ch.max())
                    self.theta_seen = max(self.theta_seen, float(new[wetp].max()))
                B.theta_next[:] = new
                if self.probe is not None:
                    i = self.probe
                    self.probe_hist.append((d.get_time(), dt, B.theta[i], raw[i], h[i], eta[i], X[i], Y[i], self.through[i, 0], self.through[i, 1]))
            cl = np.where(ok, np.where(shut, d.g * h * aL / KL ** 2, cl), 0.0)
            ct = np.where(ok, np.where(shut, 1.0e30, ct), 0.0)
            c0 = np.minimum(cl, ct)
            ne = np.where(ok, np.where(qn > 0.0, np.sqrt(c0 * h ** (7.0 / 3.0) / (d.g * qn)), h ** (5.0 / 3.0) / KL), self.op.n_base)
        self.op.friction.centroid_values[:] = np.nan_to_num(ne, nan=0.0, posinf=1.0e6)
        self.tfull = (-sx, cx, np.nan_to_num(c0), np.nan_to_num(cl), np.nan_to_num(ct))

    def cap_report(self, classes):
        """The edge cap by class of cell (name -> mask): in the last flux call (a steady state, if the run ended in
        one) and over the run. A cell is bound when the factor of any of its three edges is under 1."""
        if not EDGE_CAP:
            return
        c3 = self.cap_out.reshape(self.n, 3).min(axis=1)
        q = np.hypot(self.xmom.centroid_values, self.ymom.centroid_values)
        for name, m in classes.items():
            m = np.asarray(m, bool)
            if not m.any():
                continue
            b = m & (c3 < 1.0 - 1.0e-9)
            ever = m & (self.cap_cells > 0)
            line = (f"==> edge cap, {name} ({int(m.sum())} cells): bound in the last call {int(b.sum())}"
                    + (f" (factor smallest {c3[b].min():.3g}, median {np.median(c3[b]):.3g}; depth of those mm 5/50/95% {np.percentile(1e3 * self.depth[b], [5, 50, 95]).round(3).tolist()}, "
                       f"|q| 50% {np.median(q[b]):.3g} m2/s; cells {np.flatnonzero(b)[:6].tolist()})" if b.any() else "")
                    + f"; over the run {int(ever.sum())} cells ever bound, {int(self.cap_cells[m].sum())} of {int(self.cap_wet[m].sum())} wet cell-steps"
                    + (f", smallest factor {self.cap_min[ever].min():.3g}" if ever.any() else ""))
            print(line, flush=True)

    def compute_fluxes(self):
        d = self.domain
        out = ctypes.c_double(0.0)
        S, X, Y = self.stage, self.xmom, self.ymom
        rz = self.rz
        if self.blend is not None:
            rz = np.ascontiguousarray(self.rz + np.repeat(1.0 - self.blend.theta, 3)[:, None] * self.lift)
        gdepth = self.depth
        omega = self.omega
        if self.vt is not None:
            rz, omega = self.rows_now, self.omega_eff
        if self.pool is not None:
            rz = np.ascontiguousarray(self.rz + np.repeat(self.lev, 3)[:, None] * self.lift)
            gdepth = self.gdepth
        neff = self.neff
        if NEFF_GUARD:
            if self.neff_max is None:
                T = self._tables
                inv = getattr(T, "pin", None)
                self.neff_max = 1.0 / (inv.min(axis=1) if inv is not None else np.asarray(T.inv_n).min(axis=1))
            over = (neff > self.neff_max * (1.0 + 1.0e-9)) & (self.depth > 1.0e-6)
            self.neff_bound += int(over.sum())
            self.neff_bound_most = max(self.neff_bound_most, float((neff[over] / self.neff_max[over]).max()) if over.any() else 0.0)
            neff = np.ascontiguousarray(np.minimum(neff, self.neff_max))
        d.flux_timestep = self.fn(self.n, self.nsub, d.g, d.epsilon, d.low_froude,
                                  S.edge_values, self.zeta_ev, self.height.edge_values, X.edge_values, Y.edge_values,
                                  S.boundary_values, X.boundary_values, Y.boundary_values, d.neighbours, d.neighbour_edges,
                                  d.normals, d.edgelengths, d.radii, d.areas, rz, self.ri, self.flat, neff, self.grad, gdepth, self.split, self.direction, omega, self.tilt_w, self.tilt_z, self.dref, self.rw,
                                  self.cell_pool, self.edge_wall, self.cell_lev, self.tail, self.thin_h, self.thin_out,
                                  S.explicit_update, X.explicit_update, Y.explicit_update, d.max_speed,
                                  d._subgrid_slot_flux, d._subgrid_cell_pres, ctypes.byref(out))
        d.boundary_flux_sum[0] = out.value
        if EDGE_CAP:
            c3 = self.cap_out.reshape(self.n, 3).min(axis=1)
            self.cap_cells += c3 < 1.0 - 1.0e-9
            np.minimum(self.cap_min, c3, out=self.cap_min)
            self.cap_wet += self.depth > 1.0e-6
            self.cap_calls += 1
        if self.pool is not None:
            self.pool.T_next[:] = self.tail


def pool_check(seed=1):
    """The pool-and-sheet storage alone: V -> (pool, sheet) -> V, continuity across the kinds, monotone."""
    from subgrid_tables import SubgridTables
    from ditch_plane import cell_samples
    rng = np.random.default_rng(seed)
    nodes = np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 25.0], [0.0, 25.0]])
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    S = 0.001
    bed = lambda x, y: S * np.asarray(y, float) - 0.5 * (np.abs(np.asarray(y, float) - 12.5) < 0.4) + 0.0 * np.asarray(x, float)
    man = lambda x, y: 0.03 + 0.0 * np.asarray(x, float)
    area = np.array([625.0, 625.0])
    plane = np.tile([0.0, S], (2, 1))
    zp, npl = planar_samples(nodes, tris, bed, man, 32, plane)
    zl, nl = cell_samples(nodes, tris, bed, man, 32)
    B = Pool_tables(SubgridTables(zp, area, npl), SubgridTables(zl, area, nl), nodes, tris, bed, plane, np.ones(2, bool), 32)
    worst, mono, cont, jump = 0.0, 0.0, 0.0, 0.0
    cen = nodes[tris].mean(axis=1)
    for T in (-1.0e30, -0.3, 0.004, 0.0101, 0.0125, 0.02, 0.03, 1.0e30):
        hs = np.sort(np.r_[np.linspace(0.0, 0.08, 4001), rng.uniform(0.0, 0.08, 400)])
        prev = None
        for h in hs:
            B.T_next[:] = T
            hh = np.full(2, h)
            st = B.eta(hh)
            back = np.empty(2)
            B.vol(2, B.M, B.pb, B.pr, np.where(B.kind != 1, B.pl, -1.0e30), np.where(B.kind == 0, -1.0e30, B.es), back)
            worst = max(worst, float(np.abs(back - hh).max()))
            cur = (B.kind.copy(), B.pl.copy(), B.es.copy(), h)
            if prev is not None:
                for c in range(2):
                    if prev[0][c] == 0 and cur[0][c] == 0:
                        mono = min(mono, cur[1][c] - prev[1][c])            # the pool alone rises with the volume
                    elif prev[0][c] > 0 and cur[0][c] > 0:
                        mono = min(mono, cur[2][c] - prev[2][c])            # the sheet rises with the volume
                    elif prev[0][c] == 0 and cur[0][c] > 0:
                        cont = max(cont, T - prev[1][c])                    # the pool alone ends at T ...
                        # ... and the first sheet shows above T by no more than the step in volume allows
                        top = float((cur[2][c] + B.pr[c]).max()) - (T if cur[0][c] == 2 else -1.0e30)
                        jump = max(jump, top if cur[0][c] == 2 else 0.0)
                    else:
                        mono = min(mono, -1.0)                              # back to a pool alone as the volume rises
            prev = cur
    print(f"pool-and-sheet storage: round trip within {worst:.1e} m; pool level and sheet level never fall as the volume rises "
          f"(largest fall {-mono:.1e} m); at the change from a pool alone the pool is within {1000 * cont:.3f} mm of the tailwater "
          f"(volume steps of 0.02 mm)")
    assert worst < 1.0e-12 and mono > -1.0e-12, "pool-and-sheet storage"


def tilt_check(seed=2):
    """The variable-tilt storage alone: h -> level -> h for any alpha; alpha 1 is the planar table and alpha 0 the
    level table (tables at the samples' own resolution); the level rises with h; fully wet, alpha does not matter."""
    from subgrid_tables import SubgridTables
    from ditch_plane import cell_samples
    rng = np.random.default_rng(seed)
    nodes = np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 25.0], [0.0, 25.0]])
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    S = 0.001
    bed = lambda x, y: S * np.asarray(y, float) - 0.5 * (np.abs(np.asarray(y, float) - 12.5) < 0.4) + 0.0 * np.asarray(x, float)
    man = lambda x, y: 0.03 + 0.0 * np.asarray(x, float)
    area = np.array([625.0, 625.0])
    plane = np.tile([0.0, S], (2, 1))
    zp, npl = planar_samples(nodes, tris, bed, man, 2048, plane, over=1)
    zl, nl = cell_samples(nodes, tris, bed, man, 2048, over=1)
    P, L = SubgridTables(zp, area, npl), SubgridTables(zl, area, nl)
    T = Tilt_tables(P, nodes, tris, bed, man, plane, 2048, over=1)
    trip, ends, mono, full = 0.0, 0.0, 0.0, 0.0
    for a in (0.0, 1.0, 0.3, 0.77):
        prev = None
        for h in np.r_[0.0, 10.0 ** rng.uniform(-7, -0.5, 40)].tolist() + [0.02, 0.05]:
            hh = np.full(2, h)
            T.alpha_next[:] = a
            w = T.eta(hh)
            back = T.depth(w)
            trip = max(trip, float(np.abs(back - hh).max()))
            if a in (0.0, 1.0) and h > 0.0:
                ref = (P if a == 1.0 else L)
                ends = max(ends, float(np.abs(w - ref.eta(hh)).max()), float(np.abs(T.conveyance(w) - ref.conveyance(ref.eta(hh))).max()))
            if (T.frac >= 1.0).all():
                full = max(full, float(np.abs(w - (hh + T.pb.mean(axis=1) - a * T.pr0)).max()), float(np.abs(T.mwr).max()))
        hs = np.sort(10.0 ** rng.uniform(-7, -0.5, 60))
        ws = []
        for h in hs:
            T.alpha_next[:] = a
            ws.append(T.eta(np.full(2, h)))
        mono = max(mono, float(-np.diff(np.array(ws), axis=0).min()))
    ok = trip < 1e-13 and ends < 1e-12 and mono <= 1e-15 and full < 1e-13
    print(f"variable-tilt storage: h -> level -> h within {trip:.1e} m; alpha 1 against the planar table and alpha 0 against the level table "
          f"(level, conveyance) within {ends:.1e}; level falling as h rises by at most {max(mono, 0.0):.1e}; fully wet, level and wet-mean rise "
          f"independent of alpha within {full:.1e}: {'OK' if ok else 'FAILED'}")
    return ok


def check():
    """All cells subgrid and first order: the mixed kernel against the production kernel on the same state."""
    import anuga
    from anuga.shallow_water.sw_domain_openmp_ext import compute_fluxes_ext_subgrid
    from ditch_plane import cell_samples
    from sheet_slope import LY, MANNING, TOP, W, row_domain
    from subgrid_tables import SubgridTables, Subgrid_storage_operator, edge_subface_beds
    bed = lambda x, y: 0.001 * np.asarray(y, float) - 0.3 * (np.abs(np.asarray(x, float) - 90.0) < 3.0) + 0.02 * np.sin(np.asarray(x, float) / 7.0)
    manning = lambda x, y: MANNING + 0.0 * np.asarray(x, float)
    domain = row_domain(12.5)
    domain.set_store(False)
    domain.set_flow_algorithm("DE0")
    domain.set_compute_mode("legacy")
    domain.set_low_froude(1)
    domain.set_tangential_upwind(True)
    domain.set_betas(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    n, area, cen = len(domain), domain.areas, domain.centroid_coordinates
    zsub, nman = cell_samples(domain.nodes, domain.triangles, bed, manning, 32)
    tables = SubgridTables(zsub, area, nman)
    ez, ein = edge_subface_beds(domain, tables, 16, bed, ds=0.1, manning=manning, sort=False)
    domain.set_quantity("friction", MANNING, location="centroids")
    outlet = anuga.Transmissive_n_momentum_zero_t_momentum_set_stage_boundary(domain, lambda t: -0.5)
    domain.set_boundary({"wall": anuga.Reflective_boundary(domain), "outlet": outlet})
    top = np.flatnonzero(cen[:, 1] > LY - TOP)
    anuga.Rate_operator(domain, rate=5.0e-3 * W / area[top].sum(), indices=top)
    op = Subgrid_storage_operator(domain, tables, cap_min_fraction=0.0, cfl=0.5, conveyance_friction=True, edge_z=ez,
                                  cap_exponent=0.0, drain_limiter=True, edge_invn=ein)
    op.set_initial_level(np.maximum(tables.zmin, bed(cen[:, 0], cen[:, 1]) + 0.01))
    for t in domain.evolve(yieldstep=300.0, finaltime=1800.0):
        pass
    domain.distribute_to_vertices_and_edges(distribute_to_vertices=False)
    domain.update_boundary()
    Q = domain.quantities
    names = ("stage", "xmomentum", "ymomentum")
    sf, cp = np.zeros((3 * n, 3)), np.zeros((n, 2))
    dt0 = compute_fluxes_ext_subgrid(domain, 1.0e9, ez, sf, cp, ein, domain.subgrid_cell_neff)
    ref = [Q[q].explicit_update.copy() for q in names] + [sf.copy(), cp.copy(), domain.max_speed.copy()]
    b0 = float(domain.boundary_flux_sum[0])
    mix = Mixed_cells(domain, op, np.zeros(n, bool), np.zeros((n, 2)))
    mix.edges()
    mix.compute_fluxes()
    new = [Q[q].explicit_update for q in names] + [domain._subgrid_slot_flux, domain._subgrid_cell_pres, domain.max_speed]
    wet = int((Q["stage"].centroid_values - Q["elevation"].centroid_values > 1e-4).sum())
    print(f"{n} cells, {wet} wet; time step {dt0:.6f} s (production) {domain.flux_timestep:.6f} s (mixed kernel); "
          f"boundary flux {b0:.6e} {domain.boundary_flux_sum[0]:.6e}")
    worst = 0.0
    for name, a, b in zip(names + ("slot flux", "cell pressure", "max speed"), ref, new):
        err = float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-300))
        worst = max(worst, err)
        print(f"   {name:14s} largest {np.abs(a).max():.3e}   difference / largest {err:.1e}")
    assert worst < 1e-10 and abs(dt0 - domain.flux_timestep) < 1e-12 * dt0
    print("passed")


if __name__ == "__main__" and "--check" in sys.argv:
    pool_check()
    tilt_check()

if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    if "--check" in sys.argv:
        check()
