"""1-D scoping prototype: an implicit local solve of the linearised shallow water equations inside each coarse cell.

Standalone (numpy and scipy only, no ANUGA build). Coarse cells of H = 25 m each hold NSUB = 32 fine cells. The bed
is a plane falling in +x at SLOPE, with an optional ditch (one fine cell wide, 0.5 m deep) in the middle of every
coarse cell. Unknowns are kept on the fine cells: depth h in each fine cell, discharge q on each fine face.

Equations on a fine face (linearised shallow water: no advection, Manning friction linearised by Newton about a
reference discharge q0, which is the previous discharge or, where that is smaller, Manning's discharge for the
previous surface slope; face depth hf frozen at the previous state):

    q' = c - b (eta'_right - eta'_left),   c = (q + B|q0| q0) / (1 + 2 B|q0|),   b = g hf dt / dx / (1 + 2 B|q0|),
    B = dt g n^2 / hf^(7/3),               hf = max(eta_l, eta_r) - max(z_l, z_r)  (zero if negative)

and in a fine cell, with Casulli's (2009) wet/dry nonlinearity, max(0, eta' - z) + dt/dx (q'_right - q'_left) = h.
As dt grows this tends to the zero-inertia (diffusive wave) equation with Newton-linearised Manning.

Schemes (SCHEME):
  global   one implicit solve over the whole fine grid each step (the alternative reading; Casulli at the fine scale)
  local    coarse-edge discharges explicit from the previous levels either side (--stencil m fine cells each side;
           m = 1 is the naive first formulation), then an implicit solve in each coarse cell with those edge
           discharges as boundary data. The cell's volume changes by exactly dt * (edge discharges).
  patch    coarse-edge discharges from an implicit solve on the patch between the two cell centres either side of
           the edge (discharge at the patch ends lagged), then the same cell solves
  level    coarse one-level cells: one flat level a cell from the fine bed's storage curve, explicit edges
  fine     plain fine-grid explicit finite volume run: HLL, Chen & Noelle (2017) hydrostatic reconstruction,
           minmod slopes and Heun, implicit Manning friction (the reference); fine1 is its first-order form

--newton-h: the face depth is linearised too, about the previous level of the higher cell (d q'/d hf = 5/3 q/hf for
a steady sheet). This is the kinematic-wave part, treated implicitly and upwind; the matrix stays an M-matrix but is
no longer symmetric.
--outer K: up to K passes of the implicit solve a step with the face depths refreshed, stopping when the set of wet
faces stops changing (the wet front can advance one fine cell a pass). K = 1 is the linearisation about the previous
state alone.

    python local_implicit_1d.py lake  SCHEME [--slope 0.001] [--ditch] [--shore 187.5] [--hours 24] [--perturb]
    python local_implicit_1d.py sheet SCHEME [--q 0.6] [--start-depth MM] ...
    python local_implicit_1d.py pond  SCHEME [--q 3.4] ...
    python local_implicit_1d.py suite            # everything reported, into results_local_implicit/
    python local_implicit_1d.py solver [--slope] # iteration counts and rate of change of the cell matrices
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_local_implicit"
G = 9.8
H_COARSE, NSUB, NCOARSE = 25.0, 32, 16
DITCH_DEPTH, DITCH_MANNING = 0.5, 0.033
HDRY = 1.0e-9          # a face shallower than this carries nothing


def make_bed(slope, ditch, manning, nc=NCOARSE, nsub=NSUB, H=H_COARSE):
    N, dx = nc * nsub, H / nsub
    x = (np.arange(N) + 0.5) * dx
    z = slope * (nc * H - x)
    man = np.full(N, manning)
    if ditch:
        k = np.arange(nc) * nsub + nsub // 2
        z[k] = slope * (nc * H - x[k]) - DITCH_DEPTH
        man[k] = DITCH_MANNING
    return x, z, man, dx


def normal_depth(q, n, slope):
    return (q * n / np.sqrt(slope)) ** 0.6


# ------------------------------------------------------------------------------------------------ implicit core
class Implicit:
    """The fine grid, and an implicit step on any set of blocks of it cut at faces with a given discharge."""

    def __init__(self, z, man, dx, slope, nsub=NSUB, tail_depth=None, outer=1, theta_h=0.5, floor=True, newton_h=False):
        self.newton_h = newton_h
        self.z, self.dx, self.slope, self.nsub = z, dx, slope, nsub
        self.N = len(z)
        self.nc = self.N // nsub
        mf = np.empty(self.N + 1)
        mf[1:-1], mf[0], mf[-1] = 0.5 * (man[:-1] + man[1:]), man[0], man[-1]
        self.manf = mf
        self.tail = tail_depth                      # depth of the tailwater in a ghost cell below the last (None: wall)
        self.zg = z[-1] - slope * dx
        self.outer, self.theta_h, self.floor = outer, theta_h, floor
        self.zmax = np.maximum(z[:-1], z[1:])
        self.nsolve = 0                             # tridiagonal solves over the whole grid
        self.unconverged = 0                        # wet/dry iterations that hit the cap
        self.passes = []                            # per call of solve: (wet/dry Newton passes, outer passes)
        self.capture = None                         # called with (ab, rhs, eta, tb) of the last solve of a call
        self.clipped = 0.0

    def face_state(self, h):
        """Face depth and level difference (right minus left) on all N+1 faces; the end faces are zero unless the
        last has a tailwater."""
        eta = self.z + h
        hf, de = np.zeros(self.N + 1), np.zeros(self.N + 1)
        hf[1:-1] = np.maximum(np.maximum(eta[:-1], eta[1:]) - self.zmax, 0.0)
        de[1:-1] = eta[1:] - eta[:-1]
        if self.tail is not None:
            eg = self.zg + self.tail
            hf[-1] = max(max(eta[-1], eg) - max(self.z[-1], self.zg), 0.0)
            de[-1] = eg - eta[-1]
        return hf, de

    def coefficients(self, hf, de, q, qref, dt):
        """c and b of q' = c - b (eta'_r - eta'_l). Friction linearised about qref with Manning's floor."""
        wet = hf > HDRY
        hs = np.where(wet, hf, 1.0)
        q0 = qref
        if self.floor:
            qm = hs ** (5.0 / 3.0) * np.sqrt(np.abs(de) / self.dx) / self.manf
            q0 = np.where(np.abs(qref) >= qm, qref, -np.sign(de) * qm)
        B = dt * G * self.manf ** 2 / hs ** (7.0 / 3.0)
        den = 1.0 + 2.0 * B * np.abs(q0)
        num = q + B * np.abs(q0) * q0 - G * hs * dt * de / self.dx
        c = np.where(wet, (q + B * np.abs(q0) * q0) / den, 0.0)
        b = np.where(wet, G * hs * dt / self.dx / den, 0.0)
        # d q' / d hf at the reference state (5/3 q / hf for a steady sheet): the kinematic part, used by newton_h
        d = np.where(wet, ((-7.0 / 3.0 * B / hs) * np.abs(q0) * q0 - G * dt * de / self.dx) / den
                     + num * (14.0 / 3.0) * (B / hs) * np.abs(q0) / den ** 2, 0.0)
        return c, b, d

    def solve(self, h, q, dt, cut, qcut):
        """One implicit step from (h, q) on the blocks between the faces `cut`, which carry `qcut`."""
        N, z, r = self.N, self.z, dt / self.dx
        hf0, de0 = self.face_state(h)
        hf, de, qref, eref = hf0, de0, q, z + h
        hn = qn = None
        npass = 0
        for k in range(self.outer):
            c, b, d = self.coefficients(hf, de, q, qref, dt)
            c = np.where(cut, qcut, c)
            b = np.where(cut, 0.0, b)
            bl, bu = b, b                                       # q' = c - bu eta'_right + bl eta'_left
            if self.newton_h:
                # the face depth follows the level of the higher cell: q' gains d (eta'_up - eta_up), kept only
                # where it makes the discharge out of that cell grow with its level (an upwind, M-matrix term)
                e = np.concatenate([[eref[0]], eref, [eref[-1]]])        # e[j] left of face j, e[j+1] right of it
                left_up = e[:-1] >= e[1:]
                dl = np.where(~cut & left_up, np.maximum(d, 0.0), 0.0)
                dr = np.where(~cut & ~left_up, np.maximum(-d, 0.0), 0.0)
                dr[-1] = 0.0
                dl[0] = 0.0
                c = c - dl * e[:-1] + dr * e[1:]
                bl, bu = b + dl, b + dr
            tl, tu = r * bl, r * bu
            tb = tl
            T = tl[1:] + tu[:-1]
            rhs0 = h - r * (c[1:] - c[:-1])
            if self.tail is not None and not cut[-1]:
                rhs0 = rhs0.copy()
                rhs0[-1] += tu[-1] * (self.zg + self.tail)
            P = np.ones(N)
            ab = np.zeros((3, N))
            ab[0, 1:] = -tu[1:-1]
            ab[2, :-1] = -tl[1:-1]
            for it in range(30):
                lone = (P == 0.0) & (T == 0.0)
                eps = np.where(P == 0.0, 1.0e-13, 0.0)
                ab[1] = np.where(lone, 1.0, P + T + eps)
                rhs = np.where(lone, z, rhs0 + (P + eps) * z)
                eta = solve_banded((1, 1), ab, rhs)
                self.nsolve += 1
                npass += 1
                Pn = (eta > z).astype(float)
                if np.array_equal(Pn, P):
                    break
                P = Pn
            else:
                self.unconverged += 1
            qn = c.copy()
            qn[1:-1] += bl[1:-1] * eta[:-1] - bu[1:-1] * eta[1:]
            if self.tail is not None and not cut[-1]:
                qn[-1] += bl[-1] * eta[-1] - bu[-1] * (self.zg + self.tail)
            hn = h - r * (qn[1:] - qn[:-1])
            neg = hn < 0.0
            lost = -hn[neg].sum() * self.dx if neg.any() else 0.0
            hn[neg] = 0.0
            if k + 1 == self.outer:
                break
            hf1, de1 = self.face_state(hn)
            hfk = (1.0 - self.theta_h) * hf0 + self.theta_h * hf1
            if np.array_equal(hfk > HDRY, hf > HDRY) and k > 0:          # the wet front has stopped moving
                break
            hf, de, qref = hfk, de1, qn
            eref = (1.0 - self.theta_h) * (z + h) + self.theta_h * (z + hn)
        self.clipped += lost                        # water made by raising negative depths to zero (last pass)
        self.passes.append((npass, k + 1))
        if self.capture is not None:
            self.capture(ab.copy(), rhs.copy(), eta.copy(), tb.copy())
        return hn, qn

    # --- the schemes -----------------------------------------------------------------------------------------
    def ends(self, q_in):
        cut, qcut = np.zeros(self.N + 1, bool), np.zeros(self.N + 1)
        cut[0], qcut[0] = True, q_in
        if self.tail is None:
            cut[-1] = True
        return cut, qcut

    def step_global(self, h, q, dt, q_in):
        cut, qcut = self.ends(q_in)
        return self.solve(h, q, dt, cut, qcut)

    def limit(self, h, qe, dt):
        """Scale the coarse-edge discharges so no coarse cell gives more than it holds, and no edge takes more
        than the water joined to it by wet faces inside the giving cell."""
        V = h.reshape(self.nc, self.nsub).sum(axis=1) * self.dx
        out = dt * (np.maximum(qe[1:], 0.0) + np.maximum(-qe[:-1], 0.0))       # qe: nc+1 values, ends zero
        f = np.where(out > V, 0.999 * V / np.maximum(out, 1.0e-300), 1.0)
        qe = qe.copy()
        qe[1:-1] = np.where(qe[1:-1] > 0.0, qe[1:-1] * f[:-1], qe[1:-1] * f[1:])
        hf, _ = self.face_state(h)
        ns = self.nsub
        for k in range(1, self.nc):
            if qe[k] == 0.0:
                continue
            j = k * ns
            if qe[k] > 0.0:                      # from the cell on the left: fine cells j-1 down to j-ns
                i = j - 1
                while i > j - ns and hf[i] > HDRY:
                    i -= 1
                v = h[i:j].sum() * self.dx
            else:
                i = j
                while i < j + ns - 1 and hf[i + 1] > HDRY:
                    i += 1
                v = h[j:i + 1].sum() * self.dx
            if abs(qe[k]) * dt > v:
                qe[k] = np.sign(qe[k]) * 0.999 * v / dt
        return qe

    def cell_solves(self, h, q, dt, q_in, qe):
        e = np.arange(1, self.nc) * self.nsub
        cut, qcut = self.ends(q_in)
        full = np.zeros(self.nc + 1)
        full[1:-1] = qe
        full = self.limit(h, full, dt)
        cut[e], qcut[e] = True, full[1:-1]
        return self.solve(h, q, dt, cut, qcut)

    def step_local(self, h, q, dt, q_in, m=1):
        """Explicit coarse edges from the previous levels m fine cells either side (over cells joined by water)."""
        e = np.arange(1, self.nc) * self.nsub
        hf, de = self.face_state(h)
        if m > 1:
            eta, wetc = self.z + h, h > 1.0e-6
            for j in e:
                l, rr = j - 1, j
                if wetc[l] and wetc[rr]:
                    while j - 1 - l < m - 1 and wetc[l - 1] and hf[l] > HDRY:
                        l -= 1
                    while rr - j < m - 1 and wetc[rr + 1] and hf[rr + 1] > HDRY:
                        rr += 1
                    de[j] = (eta[rr] - eta[l]) / (rr - l)
        c, b, _ = self.coefficients(hf, de, q, q, dt)
        return self.cell_solves(h, q, dt, q_in, (c - b * de)[e])

    def step_patch(self, h, q, dt, q_in):
        """Coarse edges from implicit solves on the patches between cell centres, then the cell solves."""
        cut, qcut = self.ends(q_in)
        mid = np.arange(self.nc) * self.nsub + self.nsub // 2
        cut[mid], qcut[mid] = True, q[mid]
        keep = self.clipped                         # the predictor's depths are thrown away, with its clipping
        _, qp = self.solve(h, q, dt, cut, qcut)
        self.clipped = keep
        e = np.arange(1, self.nc) * self.nsub
        return self.cell_solves(h, q, dt, q_in, qp[e])


# ------------------------------------------------------------------------------------------------ runs
class Record:
    def __init__(self, x, dx, times=(), every=600.0, probe_x=300.0, window=(100.0, 300.0)):
        self.x, self.dx = x, dx
        self.win = (x > window[0]) & (x < window[1])
        self.probe = int(np.argmin(np.abs(x - probe_x)))
        self.every, self.next = every, 0.0
        self.t, self.mean, self.umax_hist = [], [], []
        self.arrival = None
        self.snaps, self.snap_times = {}, sorted(times)

    def __call__(self, t, h, umax):
        if self.arrival is None and h[self.probe] > 1.0e-3:
            self.arrival = t
        if t >= self.next - 1.0e-9:
            self.t.append(t)
            self.mean.append(float(h[self.win].mean()))
            self.umax_hist.append(float(umax))
            self.next += self.every
        while self.snap_times and t >= self.snap_times[0] - 1.0e-9:
            self.snaps[self.snap_times.pop(0)] = h.copy()


def run_implicit(scheme, z, man, dx, slope, h0, T, q_in=0.0, tail_depth=None, dt_max=60.0, cfl=0.7, outer=1,
                 stencil=1, theta_h=0.5, floor=True, rec=None, q0=None, newton_h=False, hook=None):
    """global / local / patch. dt = cfl * H / sqrt(g * deepest water), no larger than dt_max."""
    S = Implicit(z, man, dx, slope, tail_depth=tail_depth, outer=outer, theta_h=theta_h, floor=floor, newton_h=newton_h)
    if hook is not None:
        hook(S)
    h = h0.copy()
    q = np.zeros(S.N + 1) if q0 is None else q0.copy()
    V0, t, nstep, vin, vout, umax_tail, bad = h.sum() * dx, 0.0, 0, 0.0, 0.0, 0.0, False
    w0 = time.perf_counter()
    while t < T - 1.0e-9:
        hmax = h.max()
        dt = min(dt_max, cfl * H_COARSE / np.sqrt(G * hmax) if hmax > 0 else dt_max, T - t)
        try:
            if scheme == "global":
                h, q = S.step_global(h, q, dt, q_in)
            elif scheme == "local":
                h, q = S.step_local(h, q, dt, q_in, m=stencil)
            elif scheme == "patch":
                h, q = S.step_patch(h, q, dt, q_in)
            else:
                raise ValueError(scheme)
        except np.linalg.LinAlgError:
            bad = True
            break
        t += dt
        nstep += 1
        vin += dt * q[0]
        vout += dt * q[-1]
        hf, _ = S.face_state(h)
        ok = hf > 1.0e-4
        umax = np.abs(q[ok] / hf[ok]).max() if ok.any() else 0.0
        if T - t < 600.0:
            umax_tail = max(umax_tail, umax)
        if rec is not None:
            rec(t, h, umax)
        if not np.isfinite(h).all() or h.max() > 100.0:
            bad = True
            break
    wall = time.perf_counter() - w0
    V = h.sum() * dx
    ps = np.array(S.passes if S.passes else [(0, 0)], float)
    return dict(h=h, q=q, steps=nstep, solves=S.nsolve, wall=wall, t=t, blew_up=bad, speed_last10min=umax_tail,
                wetdry_passes_mean=ps[:, 0].mean() / max(ps[:, 1].mean(), 1.0), outer_mean=ps[:, 1].mean(), outer_max=ps[:, 1].max(),
                budget=V - V0 - vin + vout, clipped=S.clipped, unconverged=S.unconverged, dt_mean=t / max(nstep, 1), volume=V, q_out=q[-1], through=vin)


def run_level(z, man, dx, slope, h0, T, q_in=0.0, outlet=False, cfl=0.5, dt_max=60.0, rec=None, nsub=NSUB):
    """Coarse one-level cells: one flat level a cell from the storage curve of its fine bed; explicit edges with
    the same linearised momentum equation over the distance H between cells."""
    N, nc, Hc = len(z), len(z) // nsub, nsub * dx
    zc = np.sort(z.reshape(nc, nsub), axis=1)
    Vk = dx * (np.arange(nsub)[None, :] * zc - np.concatenate([np.zeros((nc, 1)), np.cumsum(zc, axis=1)[:, :-1]], axis=1))

    def level(V):
        eta = np.empty(nc)
        for c in range(nc):
            k = min(max(np.searchsorted(Vk[c], V[c], side="right"), 1), nsub)
            eta[c] = zc[c, k - 1] + (V[c] - Vk[c, k - 1]) / (k * dx)
        return eta

    e = np.arange(1, nc) * nsub
    ze = np.maximum(z[e - 1], z[e])
    me = 0.5 * (man[e - 1] + man[e])
    V = h0.reshape(nc, nsub).sum(axis=1) * dx
    Q = np.zeros(nc + 1)
    V0, t, nstep, vin, vout, umax_tail = V.sum(), 0.0, 0, 0.0, 0.0, 0.0
    w0 = time.perf_counter()
    while t < T - 1.0e-9:
        eta = level(V)
        hf = np.maximum(np.maximum(eta[:-1], eta[1:]) - ze, 0.0)
        hmax = max(hf.max(), (eta - zc[:, 0]).max(), 1.0e-12)
        dt = min(dt_max, cfl * Hc / np.sqrt(G * hmax), T - t)
        de = eta[1:] - eta[:-1]
        wet = hf > HDRY
        hs = np.where(wet, hf, 1.0)
        qm = hs ** (5.0 / 3.0) * np.sqrt(np.abs(de) / Hc) / me
        q0 = np.where(np.abs(Q[1:-1]) >= qm, Q[1:-1], -np.sign(de) * qm)
        B = dt * G * me ** 2 / hs ** (7.0 / 3.0)
        den = 1.0 + 2.0 * B * np.abs(q0)
        Qn = np.zeros(nc + 1)
        Qn[1:-1] = np.where(wet, (Q[1:-1] + B * np.abs(q0) * q0 - G * hs * dt * de / Hc) / den, 0.0)
        Qn[0] = q_in
        if outlet:
            Qn[-1] = max(eta[-1] - z[-1], 0.0) ** (5.0 / 3.0) * np.sqrt(slope) / man[-1]
        out = dt * (np.maximum(Qn[1:], 0.0) + np.maximum(-Qn[:-1], 0.0))
        f = np.where(out > V, 0.999 * V / np.maximum(out, 1.0e-300), 1.0)
        Qn[1:-1] = np.where(Qn[1:-1] > 0.0, Qn[1:-1] * f[:-1], Qn[1:-1] * f[1:])
        Qn[-1] *= f[-1]
        V = V - dt * (Qn[1:] - Qn[:-1])
        Q = Qn
        t += dt
        nstep += 1
        vin += dt * Q[0]
        vout += dt * Q[-1]
        ok = hf > 1.0e-4
        umax = np.abs(Q[1:-1][ok] / hf[ok]).max() if ok.any() else 0.0
        if T - t < 600.0:
            umax_tail = max(umax_tail, umax)
        if rec is not None:
            rec(t, np.maximum(np.repeat(level(V), nsub) - z, 0.0), umax)
    wall = time.perf_counter() - w0
    h = np.maximum(np.repeat(level(V), nsub) - z, 0.0)
    return dict(h=h, q=Q, steps=nstep, solves=0, wall=wall, t=t, blew_up=False, speed_last10min=umax_tail,
                budget=V.sum() - V0 - vin + vout, clipped=0.0, volume=V.sum(), q_out=Q[-1], through=vin)


def minmod(a, b):
    return np.where(a * b > 0.0, np.where(np.abs(a) < np.abs(b), a, b), 0.0)


def run_fine(z, man, dx, slope, h0, T, q_in=0.0, tail_depth=None, cfl=0.45, rec=None, u0=None, order=2):
    """Fine-grid explicit reference: HLL with the Chen & Noelle (2017) hydrostatic reconstruction, implicit
    Manning. order 2 (default): minmod slopes of stage, depth and speed (so the bed at a face is continuous on a
    plane), Heun in time; order 1: piecewise constant, Euler. Wall at the top (the inflow is a source in the first
    cell); below, a wall or a ghost cell at the tailwater depth moving at Manning's rate."""
    N = len(z)
    h = h0.copy()
    hu = np.zeros(N) if u0 is None else h * u0
    zE = np.concatenate([[z[0]], z, [z[-1] if tail_depth is None else z[-1] - slope * dx]])
    ut = 0.0 if tail_depth is None else tail_depth ** (2.0 / 3.0) * np.sqrt(slope) / man[-1]
    hE, uE = np.empty(N + 2), np.empty(N + 2)

    def rate(h, hu):
        wetc = h > 1.0e-6
        u = np.where(wetc, hu / np.where(wetc, h, 1.0), 0.0)
        hE[1:-1], uE[1:-1] = h, u
        hE[0], uE[0] = h[0], -u[0]
        if tail_depth is None:
            hE[-1], uE[-1] = h[-1], -u[-1]
        else:
            hE[-1], uE[-1] = tail_depth, ut
        wE = zE + hE
        dw, dh, du = np.zeros(N + 2), np.zeros(N + 2), np.zeros(N + 2)
        if order == 2:
            ok = (hE[:-2] > 1.0e-6) & (hE[1:-1] > 1.0e-6) & (hE[2:] > 1.0e-6)
            dw[1:-1] = np.where(ok, minmod(wE[1:-1] - wE[:-2], wE[2:] - wE[1:-1]), 0.0)
            dh[1:-1] = np.where(ok, minmod(hE[1:-1] - hE[:-2], hE[2:] - hE[1:-1]), 0.0)
            du[1:-1] = np.where(ok, minmod(uE[1:-1] - uE[:-2], uE[2:] - uE[1:-1]), 0.0)
            dw[1] = dh[1] = du[1] = 0.0                     # first order beside a wall: nothing crosses it
            if tail_depth is None:
                dw[-2] = dh[-2] = du[-2] = 0.0
            else:                                           # the ghost below carries the uniform sheet's slopes
                dw[-1] = -slope * dx
        hm, hp = hE - 0.5 * dh, hE + 0.5 * dh               # at a cell's left and right faces
        zm, zp = wE - 0.5 * dw - hm, wE + 0.5 * dw - hp
        um, up = uE - 0.5 * du, uE + 0.5 * du
        zL, zR, hL, hR, uL, uR = zp[:-1], zm[1:], hp[:-1], hm[1:], up[:-1], um[1:]
        zs = np.minimum(np.maximum(zL, zR), np.minimum(zL + hL, zR + hR))
        hLs = np.maximum(np.minimum(zL + hL - zs, hL), 0.0)
        hRs = np.maximum(np.minimum(zR + hR - zs, hR), 0.0)
        cL, cR = np.sqrt(G * hLs), np.sqrt(G * hRs)
        sL = np.where(hLs > 0, np.minimum(uL - cL, uR - cR), uR - 2.0 * cR)
        sR = np.where(hRs > 0, np.maximum(uL + cL, uR + cR), uL + 2.0 * cL)
        sL = np.where(hRs > 0, sL, np.minimum(sL, uL - cL))
        sR = np.where(hLs > 0, sR, np.maximum(sR, uR + cR))
        f1L, f1R = hLs * uL, hRs * uR
        f2L, f2R = f1L * uL + 0.5 * G * hLs ** 2, f1R * uR + 0.5 * G * hRs ** 2
        a, bb = np.minimum(sL, 0.0), np.maximum(sR, 0.0)
        live = bb - a > 1.0e-14
        d = np.where(live, bb - a, 1.0)
        F1 = np.where(live, (bb * f1L - a * f1R + a * bb * (hRs - hLs)) / d, 0.0)
        F2 = np.where(live, (bb * f2L - a * f2R + a * bb * (f1R - f1L)) / d, 0.0)
        srcL = 0.5 * G * (hLs + hL) * (zL - zs)          # on the cell left of the face
        srcR = 0.5 * G * (hR + hRs) * (zs - zR)          # on the cell right of the face
        inner = 0.5 * G * (hm + hp) * (zm - zp)          # the bed's fall inside the cell
        dhdt = -(F1[1:] - F1[:-1]) / dx
        dhdt[0] += q_in / dx
        dhudt = (-(F2[1:] - F2[:-1]) + srcL[1:] + srcR[:-1] + inner[1:-1]) / dx
        return dhdt, dhudt, F1[0], F1[-1], max(np.abs(sL).max(), np.abs(sR).max())

    def friction(h, hu, dt):
        wetc = h > 1.0e-6
        hs = np.where(wetc, h, 1.0)
        k = dt * G * man ** 2 / hs ** (7.0 / 3.0)            # hu' = hu - k |hu'| hu', solved exactly
        return np.where(wetc, np.sign(hu) * 2.0 * np.abs(hu) / (1.0 + np.sqrt(1.0 + 4.0 * k * np.abs(hu))), 0.0)

    V0, t, nstep, vin, vout, umax_tail, clipped = h.sum() * dx, 0.0, 0, 0.0, 0.0, 0.0, 0.0
    w0 = time.perf_counter()
    while t < T - 1.0e-9:
        dh1, dq1, fa, fb, lam = rate(h, hu)
        dt = min(cfl * dx / max(lam, 1.0e-9), T - t, 5.0)
        h1 = h + dt * dh1
        if order == 2:
            neg = h1 < 0.0
            h1[neg] = 0.0
            hu1 = friction(h1, hu + dt * dq1, dt)
            dh2, dq2, fa2, fb2, _ = rate(h1, hu1)
            hn = h + 0.5 * dt * (dh1 + dh2)
            hu = friction(hn, hu + 0.5 * dt * (dq1 + dq2), dt)
            fa, fb = 0.5 * (fa + fa2), 0.5 * (fb + fb2)
        else:
            hn = h1
            hu = friction(hn, hu + dt * dq1, dt)
        neg = hn < 0.0
        if neg.any():
            clipped += -hn[neg].sum() * dx
            hn[neg] = 0.0
        h = hn
        t += dt
        nstep += 1
        vin += dt * (q_in + fa)
        vout += dt * fb
        if rec is not None or T - t < 600.0:
            ok = h > 1.0e-4
            umax = np.abs(hu[ok] / h[ok]).max() if ok.any() else 0.0
            if T - t < 600.0:
                umax_tail = max(umax_tail, umax)
            if rec is not None:
                rec(t, h, umax)
    wall = time.perf_counter() - w0
    V = h.sum() * dx
    return dict(h=h, q=hu, steps=nstep, solves=0, wall=wall, t=t, blew_up=not np.isfinite(h).all(),
                speed_last10min=umax_tail, budget=V - V0 - vin + vout, clipped=clipped, volume=V,
                q_out=fb, through=vin)


def run(scheme, z, man, dx, slope, h0, T, q_in=0.0, tail_depth=None, rec=None, **kw):
    if scheme in ("fine", "fine1"):
        return run_fine(z, man, dx, slope, h0, T, q_in, tail_depth, rec=rec, u0=kw.get("u0"), order=1 if scheme == "fine1" else 2)
    if scheme == "level":
        return run_level(z, man, dx, slope, h0, T, q_in, outlet=tail_depth is not None, rec=rec,
                         dt_max=kw.get("dt_max", 60.0))
    q0 = None
    if kw.get("u0") is not None:
        q0 = np.zeros(len(z) + 1)
        q0[1:-1] = 0.5 * (h0[:-1] + h0[1:]) * kw["u0"]
        q0[0], q0[-1] = q_in, h0[-1] * kw["u0"]
    return run_implicit(scheme, z, man, dx, slope, h0, T, q_in, tail_depth, rec=rec, q0=q0,
                        **{k: v for k, v in kw.items() if k in ("dt_max", "cfl", "outer", "stencil", "theta_h", "floor", "newton_h", "hook")})


# ------------------------------------------------------------------------------------------------ tests
def test_lake(scheme, slope=0.001, ditch=False, shore=187.5, hours=24.0, perturb=False, manning=0.03, **kw):
    x, z, man, dx = make_bed(slope, ditch, manning)
    L = NCOARSE * H_COARSE
    lev = slope * (L - shore)
    h0 = np.where(x > shore, np.maximum(lev - z, 0.0), 0.0)        # ditches above the shoreline start dry
    if perturb:                                                     # the same volume, heaped at the wall
        bump = np.where(h0 > 0, 0.02 * np.exp(-((x - L) / 40.0) ** 2), 0.0)
        h0 = np.maximum(h0 + bump - bump.sum() / max((h0 > 0).sum(), 1) * (h0 > 0), 0.0)
    rec = Record(x, dx)
    r = run(scheme, z, man, dx, slope, h0, hours * 3600.0, rec=rec, **kw)
    h = r["h"]
    wet = h > 1.0e-6
    eta = (z + h)[wet]
    return dict(test="lake", scheme=scheme, slope=slope, ditch=ditch, shore=shore, hours=hours, perturb=perturb,
                speed_last10min=r["speed_last10min"], level_spread=float(eta.max() - eta.min()) if wet.any() else 0.0,
                level_change=float(np.median(eta) - lev), water_above_shore=float(h[x < shore - dx].sum() * dx),
                budget=r["budget"], clipped=r["clipped"], volume=r["volume"], steps=r["steps"], solves=r["solves"],
                wall=r["wall"], blew_up=r["blew_up"], **{k: v for k, v in kw.items() if k not in ("u0", "hook")})


def test_sheet(scheme, slope=0.001, ditch=False, q=0.6, start_depth=0.0, hours=12.0, manning=0.03, **kw):
    """Steady inflow q (L/s per m) at the top; tailwater at Manning's depth below. start_depth in mm, moving at
    Manning's rate for that depth (the ditches start full to the ground when the start is wet)."""
    x, z, man, dx = make_bed(slope, ditch, manning)
    qin = q * 1.0e-3
    hn = normal_depth(qin, manning, slope)
    h0 = np.zeros(len(x))
    u0 = None
    if start_depth > 0:
        d = start_depth * 1.0e-3
        h0 = d + (slope * (NCOARSE * H_COARSE - x) - z)
        u0 = d ** (2.0 / 3.0) * np.sqrt(slope) / manning
    rec = Record(x, dx)
    r = run(scheme, z, man, dx, slope, h0, hours * 3600.0, q_in=qin, tail_depth=hn, rec=rec, u0=u0, **kw)
    m = np.array(rec.mean if rec.mean else [np.nan])
    return dict(test="sheet", scheme=scheme, slope=slope, ditch=ditch, q=q, manning=manning, start_depth=start_depth,
                hours=hours, normal_mm=hn * 1e3, mean_mm=m[-1] * 1e3, mean_mm_1h_before=m[-7] * 1e3 if len(m) > 7 else None,
                q_out_over_q_in=r["q_out"] / qin, arrival_300m_s=rec.arrival, budget=r["budget"], clipped=r["clipped"],
                through=r["through"], steps=r["steps"], solves=r["solves"], wall=r["wall"], blew_up=r["blew_up"], dt_mean=r.get("dt_mean", r["t"] / max(r["steps"], 1)), outer_mean=r.get("outer_mean"), outer_max=r.get("outer_max"), unconverged=r.get("unconverged"),
                **{k: v for k, v in kw.items() if k not in ("u0", "hook")}), r


def test_pond(scheme, slope=0.001, ditch=False, q=3.4, shore=187.5, hours=6.0, manning=0.03, **kw):
    """A sheet from the dry top of the plane runs into a pond standing against a wall at the bottom."""
    x, z, man, dx = make_bed(slope, ditch, manning)
    L = NCOARSE * H_COARSE
    lev = slope * (L - shore)
    h0 = np.where(x > shore, np.maximum(lev - z, 0.0), 0.0)
    times = [3600.0 * k for k in range(1, int(hours) + 1)]
    rec = Record(x, dx, times=times, probe_x=150.0)
    r = run(scheme, z, man, dx, slope, h0, hours * 3600.0, q_in=q * 1.0e-3, rec=rec, **kw)
    return dict(test="pond", scheme=scheme, slope=slope, ditch=ditch, q=q, shore=shore, hours=hours,
                arrival_150m_s=rec.arrival, budget=r["budget"], clipped=r["clipped"], through=r["through"],
                steps=r["steps"], solves=r["solves"], wall=r["wall"], blew_up=r["blew_up"], dt_mean=r.get("dt_mean", r["t"] / max(r["steps"], 1)), outer_mean=r.get("outer_mean"), outer_max=r.get("outer_max"), unconverged=r.get("unconverged"),
                **{k: v for k, v in kw.items() if k not in ("u0", "hook")}), rec.snaps, (x, z)


def pond_compare(snaps, ref, x, z, dx):
    """Against the fine explicit run at each hour: pond level (level at the wall), largest and r.m.s. difference of
    depth, and the difference in the volume held above x = 150 m (the sheet)."""
    rows = []
    for t in sorted(ref):
        if t not in snaps:                       # the run stopped before this hour
            continue
        a, b = snaps[t], ref[t]
        up = x < 150.0
        rows.append(dict(hour=t / 3600.0, pond_level_mm=float((a[-1] - b[-1]) * 1e3), max_mm=float(np.abs(a - b).max() * 1e3),
                         rms_mm=float(np.sqrt(((a - b) ** 2).mean()) * 1e3),
                         sheet_volume_ratio=float(a[up].sum() / max(b[up].sum(), 1e-30))))
    return rows


def save(rows, name):
    OUT.mkdir(exist_ok=True)
    with open(OUT / name, "a") as f:
        for r in rows if isinstance(rows, list) else [rows]:
            f.write(json.dumps(r, default=float) + "\n")


KIN = dict(newton_h=True, outer=16, dt_max=30.0, cfl=0.7)
VARIANTS = {                                    # name: (scheme, keywords)
    "patch_kin": ("patch", KIN),                                    # the candidate
    "global_kin": ("global", KIN),                                  # the alternative reading
    "patch_sym": ("patch", dict(outer=1, dt_max=30.0, cfl=0.7)),    # face depth frozen, one pass: symmetric matrix
    "patch_sym5": ("patch", dict(outer=1, dt_max=5.0, cfl=0.7)),
    "local_m1": ("local", dict(stencil=1, outer=1, dt_max=30.0, cfl=0.7)),      # first formulation, coarse step
    "local_m1_fine": ("local", dict(stencil=1, outer=1, dt_max=2.0, cfl=0.02)),  # the same at a fine-grid step
    "level": ("level", {}),
    "fine": ("fine", {}),
    "fine1": ("fine1", {}),
}
LAKE = ("patch_kin", "global_kin", "patch_sym", "local_m1", "local_m1_fine", "level", "fine")
FLOW = ("fine", "fine1", "patch_kin", "global_kin", "patch_sym", "patch_sym5", "local_m1", "local_m1_fine", "level")


def suite(which):
    OUT.mkdir(exist_ok=True)
    if "lake" in which:
        for slope in (0.001, 0.01):
            for ditch in (False, True):
                for shore in (180.0, 187.5, 195.0):
                    for name in LAKE:
                        if name in ("fine", "local_m1_fine") and shore != 187.5:
                            continue
                        sch, kw = VARIANTS[name]
                        r = test_lake(sch, slope, ditch, shore, 24.0, **kw)
                        r["variant"] = name
                        save(r, "lake.jsonl")
                        print(f"lake S={slope} ditch={int(ditch)} shore={shore} {name:9s} speed {r['speed_last10min']:.1e} "
                              f"spread {r['level_spread']:.1e} budget {r['budget']:.1e} steps {r['steps']} wall {r['wall']:.1f}", flush=True)
        for slope in (0.001, 0.01):
            for ditch in (False, True):
                for name in LAKE:
                    sch, kw = VARIANTS[name]
                    r = test_lake(sch, slope, ditch, 187.5, 24.0, perturb=True, **kw)
                    r["variant"] = name
                    save(r, "lake_perturbed.jsonl")
                    print(f"lake* S={slope} ditch={int(ditch)} {name:9s} speed {r['speed_last10min']:.1e} "
                          f"spread {r['level_spread']:.1e} above {r['water_above_shore']:.2e} budget {r['budget']:.1e} blew {r['blew_up']}", flush=True)
    if "sheet" in which:
        for manning, slope in ((0.03, 0.001), (0.03, 0.01), (0.067, 0.001)):
            for ditch in (False, True):
                for q in (0.6, 3.4):
                    hn = normal_depth(q * 1e-3, manning, slope) * 1e3
                    for start in (0.0, round(3.0 * hn, 1)):
                        for name in FLOW:
                            sch, kw = VARIANTS[name]
                            r, _ = test_sheet(sch, slope, ditch, q, start, 12.0, manning, **kw)
                            r["variant"] = name
                            save(r, "sheet.jsonl")
                            print(f"sheet n={manning} S={slope} ditch={int(ditch)} q={q} start={start:5.1f} {name:9s} mean {r['mean_mm']:.2f} "
                                  f"(normal {hn:.2f}) out/in {r['q_out_over_q_in']:.4f} arr {r['arrival_300m_s']} budget {r['budget']:.1e} "
                                  f"steps {r['steps']} solves {r['solves']} wall {r['wall']:.1f} blew {r['blew_up']}", flush=True)
    if "pond" in which:
        for slope in (0.001, 0.01):
            for ditch in (False, True):
                ref = None
                for name in FLOW:
                    sch, kw = VARIANTS[name]
                    r, snaps, (x, z) = test_pond(sch, slope, ditch, **kw)
                    r["variant"] = name
                    if name == "fine":
                        ref = snaps
                    r["against_fine"] = pond_compare(snaps, ref, x, z, x[1] - x[0])
                    save(r, "pond.jsonl")
                    np.savez(OUT / f"pond_S{slope}_d{int(ditch)}_{name}.npz", x=x, z=z, **{f"h{int(t)}": v for t, v in snaps.items()})
                    c = r["against_fine"][-1] if r["against_fine"] and r["against_fine"][-1]["hour"] == 6.0 else dict(
                        pond_level_mm=np.nan, max_mm=np.nan, rms_mm=np.nan, sheet_volume_ratio=np.nan)
                    print(f"pond S={slope} ditch={int(ditch)} {name:9s} 6h: pond {c['pond_level_mm']:+.2f} mm max {c['max_mm']:.2f} rms {c['rms_mm']:.3f} "
                          f"sheet vol ratio {c['sheet_volume_ratio']:.3f} arr150 {r['arrival_150m_s']} budget {r['budget']:.1e} "
                          f"steps {r['steps']} solves {r['solves']} wall {r['wall']:.1f} blew {r['blew_up']}", flush=True)


def solver_study(slope=0.001, ditch=False, newton_h=True, hours=4.0, q=3.4, every=4, dt_max=30.0):
    """How hard are the cell systems, and how fast do they change? Runs the pond test with the patch scheme, keeps
    the matrix of every `every`-th step's cell solves (16 blocks of 32), and for each wet block counts the
    iterations of GMRES (which is CG's count for the symmetric form) to a relative residual of 1e-8 with
      jac     the diagonal as preconditioner, start from zero
      warm    the diagonal, start from the previous step's levels
      lu1/lu10/lu50   the exact factors of the same block 1, 10 and 50 kept steps earlier as preconditioner
    Blocks are sorted into: sheet (all wet, deepest under 0.1 m), pond (all wet, deeper), part (partly wet).
    Also the condition number and the relative change of the block from one step to the next."""
    from scipy.linalg import lu_factor, lu_solve
    from scipy.sparse.linalg import gmres, LinearOperator
    x, z, man, dx = make_bed(slope, ditch, 0.03)
    L_ = NCOARSE * H_COARSE
    lev = slope * (L_ - 187.5)
    h0 = np.where(x > 187.5, np.maximum(lev - z, 0.0), 0.0)
    store, count = [], [0]

    def hook(S):
        def cap(ab, rhs, eta, tb):
            count[0] += 1
            if count[0] % 2 == 0 and (count[0] // 2) % every == 0:      # the cell solves are every second call
                store.append((ab, rhs, eta))
        S.capture = cap

    r = run_implicit("patch", z, man, dx, slope, h0, hours * 3600.0, q_in=q * 1e-3, outer=16 if newton_h else 1,
                     newton_h=newton_h, dt_max=dt_max, cfl=0.7, hook=hook)
    ns, nc = NSUB, NCOARSE

    def block(ab, c):
        i = slice(c * ns, (c + 1) * ns)
        A = np.diag(ab[1, i]) + np.diag(ab[0, i][1:], 1) + np.diag(ab[2, i][:-1], -1)
        return A

    def its(A, b, M=None, x0=None):
        n = [0]

        def cb(_):
            n[0] += 1
        Mop = None if M is None else LinearOperator(A.shape, matvec=M)
        xs, info = gmres(A, b, x0=x0, M=Mop, rtol=1.0e-8, atol=0.0, restart=ns, maxiter=4, callback=cb, callback_type="pr_norm")
        return n[0]

    kinds = ("sheet", "pond", "part")
    acc = {k: {m: [] for m in ("jac", "warm", "lu1", "lu10", "lu50", "cond", "change", "sym")} for k in kinds}
    for n, (ab, rhs, eta) in enumerate(store):
        for c in range(nc):
            i = slice(c * ns, (c + 1) * ns)
            wet = eta[i] > z[i]
            if not wet.any():
                continue
            depth = (eta[i] - z[i])[wet]
            ground = np.ones(ns, bool)
            if ditch:
                ground[ns // 2] = False
            dmax = (eta[i] - z[i])[ground].max()
            kind = "part" if not wet.all() else ("sheet" if dmax < 0.1 else "pond")
            A, b = block(ab, c), rhs[i]
            if not np.isfinite(A).all() or np.abs(b).max() == 0.0:
                continue
            a = acc[kind]
            d = np.diag(A)
            a["jac"].append(its(A, b, M=lambda v: v / d))
            a["sym"].append(np.abs(A - A.T).max() / np.abs(A).max())
            a["cond"].append(np.linalg.cond(A))
            if n >= 1:
                a["warm"].append(its(A, b, M=lambda v: v / d, x0=store[n - 1][2][i]))
                Ap = block(store[n - 1][0], c)
                a["change"].append(np.abs(A - Ap).sum() / np.abs(A).sum())
            for lag, name in ((1, "lu1"), (10, "lu10"), (50, "lu50")):
                if n >= lag:
                    try:
                        f = lu_factor(block(store[n - lag][0], c))
                        a[name].append(its(A, b, M=lambda v: lu_solve(f, v)))
                    except Exception:
                        pass
    ps = np.array(r.get("passes", [(0, 0)]), float)
    out = dict(test="solver", slope=slope, ditch=ditch, newton_h=newton_h, hours=hours, steps=r["steps"], dt_mean=r["dt_mean"],
               kept_step_gap_s=every * r["dt_mean"], solves_per_step=r["solves"] / r["steps"], outer_mean=r["outer_mean"],
               outer_max=r["outer_max"], wetdry_passes_per_outer=r["wetdry_passes_mean"], budget=r["budget"])
    for k in kinds:
        for m, v in acc[k].items():
            if v:
                v = np.array(v, float)
                out[f"{k}_{m}"] = dict(n=len(v), mean=float(v.mean()), median=float(np.median(v)), max=float(v.max()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test", choices=["lake", "sheet", "pond", "suite", "solver"])
    ap.add_argument("scheme", nargs="?", default="patch", choices=["global", "local", "patch", "level", "fine", "fine1"])
    ap.add_argument("--slope", type=float, default=0.001)
    ap.add_argument("--ditch", action="store_true")
    ap.add_argument("--manning", type=float, default=0.03)
    ap.add_argument("--q", type=float, default=None, help="L/s per m width")
    ap.add_argument("--shore", type=float, default=187.5)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--perturb", action="store_true")
    ap.add_argument("--start-depth", type=float, default=0.0, help="sheet: starting depth in mm (default dry)")
    ap.add_argument("--dt-max", type=float, default=60.0)
    ap.add_argument("--cfl", type=float, default=0.7, help="implicit schemes: dt = cfl * H / sqrt(g * deepest water)")
    ap.add_argument("--outer", type=int, default=1)
    ap.add_argument("--stencil", type=int, default=1)
    ap.add_argument("--theta-h", type=float, default=0.5)
    ap.add_argument("--no-floor", action="store_true", help="linearise friction about the previous discharge alone")
    ap.add_argument("--newton-h", action="store_true", help="linearise the face depth too (the kinematic term; the matrix is then not symmetric)")
    ap.add_argument("--only", nargs="+", default=["lake", "sheet", "pond"], help="suite: which tests")
    a = ap.parse_args()
    if a.test == "suite":
        suite(a.only)
        return
    if a.test == "solver":
        for ditch in (False, True):
            for nh in (True, False):
                o = solver_study(a.slope, ditch, newton_h=nh, dt_max=a.dt_max if nh else 5.0, every=4 if nh else 20)
                save(o, "solver.jsonl")
                print(f"slope {a.slope} ditch {int(ditch)} newton_h {int(nh)}: dt {o['dt_mean']:.1f} s, solves/step {o['solves_per_step']:.1f}, "
                      f"outer passes mean {o['outer_mean']:.2f} max {o['outer_max']:.0f}, wet/dry passes per outer {o['wetdry_passes_per_outer']:.2f}")
                for k in ("sheet", "pond", "part"):
                    row = [f"{m} {o[f'{k}_{m}']['mean']:.3g}/{o[f'{k}_{m}']['max']:.3g}" for m in ("jac", "warm", "lu1", "lu10", "lu50", "cond", "change", "sym") if f"{k}_{m}" in o]
                    print(f"   {k:5s} (mean/max) " + "  ".join(row) + (f"  n={o[f'{k}_jac']['n']}" if f"{k}_jac" in o else ""))
        return
    kw = dict(dt_max=a.dt_max, cfl=a.cfl, outer=a.outer, stencil=a.stencil, theta_h=a.theta_h, floor=not a.no_floor, newton_h=a.newton_h)
    if a.scheme in ("level", "fine", "fine1"):
        kw = dict(dt_max=a.dt_max) if a.scheme == "level" else {}
    if a.test == "lake":
        r = test_lake(a.scheme, a.slope, a.ditch, a.shore, a.hours or 24.0, a.perturb, a.manning, **kw)
    elif a.test == "sheet":
        r, _ = test_sheet(a.scheme, a.slope, a.ditch, a.q or 0.6, a.start_depth, a.hours or 12.0, a.manning, **kw)
    else:
        r, snaps, (x, z) = test_pond(a.scheme, a.slope, a.ditch, a.q or 3.4, a.shore, a.hours or 6.0, a.manning, **kw)
    print(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    main()
