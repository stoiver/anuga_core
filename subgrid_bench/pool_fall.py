"""Pool rule for stream-fall cells (#508 phase 2; a bench prototype, off by default, compute mode legacy only; 2026-12-09).

A stream-fall cell (stream_fall.py, and the all-floor rule of steep_valley.py --fall-floor) stores its water as a level
pool over beds with the stream's fall inside the cell taken out, so its level is the stream's level at the cell's exit.
That is right where the stream flows at its own slope. Where the water stands in a pool the real surface is level, the
beds should be the real ones, and a reading that adds the fall back is too high by the fall.

Here every fall cell c has alpha_c between 0 (pool: real beds) and 1 (stream: the fall taken out), and its storage table
is the level pool over  z - alpha_c d  (z the real bed, d the fall taken out at each sample). The cell's water volume
is kept when alpha changes; its level follows from the new table. A reading is  level + alpha_c x (fall at the point).

alpha from the neighbours: with E the level of a cell's exit (the lowest bed of its lowered stream), fall cells along a
stream at its own slope have  eta_j - eta_c = E_j - E_c ; in a pool the levels are equal. Over the wet fall neighbours
with D = E_j - E_c,  r = sum D (eta_j - eta_c) / sum D^2  is 1 in the stream and 0 in the pool, and
alpha = clip((r - lo) / (hi - lo), 0, 1), moved towards over `relax` seconds and applied in steps of `step`.
"""
import numpy as np


class Pool_fall:
    def __init__(self, domain, op, tables, zraw, zlow, m, over, ramp=(0.1, 0.5), relax=30.0, step=0.05, min_fall=0.01, h_dry=1.0e-3):
        self.domain, self.op, self.tables = domain, op, tables
        n = len(domain)
        self.zraw, self.d, self.m, self.over = zraw, zraw - zlow, m, over
        self.fallc = self.d.max(axis=1) > min_fall
        big = np.where(self.d > 0.0, zlow, np.inf)
        self.E = np.where(self.fallc, big.min(axis=1), 0.0)
        nb = np.asarray(domain.neighbours)
        cells = np.arange(n)
        inner = nb >= 0
        self.nb = np.where(inner, nb, cells[:, None])
        self.D = np.where(inner, self.E[self.nb] - self.E[:, None], 0.0)
        self.use = inner & self.fallc[:, None] & self.fallc[self.nb] & (np.abs(self.D) > min_fall)
        self.ramp, self.relax, self.step, self.h_dry = ramp, relax, step, h_dry
        self.alpha = np.where(self.fallc, 1.0, 0.0)
        self.applied = self.alpha.copy()
        self.changes, self.calls, self.alpha_sum = 0, 0, np.zeros(n)
        Q = domain.quantities
        self.stage, self.elev = Q["stage"], Q["elevation"]
        orig = domain.distribute_to_vertices_and_edges

        def distribute(*args, **kwargs):
            self.update()
            orig(*args, **kwargs)
        domain.distribute_to_vertices_and_edges = distribute
        print(f"==> pool rule: {int(self.fallc.sum())} fall cells, {int(self.use.any(axis=1).sum())} with a fall neighbour to judge by; ramp {ramp}, relax {relax:g} s", flush=True)

    def target(self, w, h):
        wet = h > self.h_dry
        conn = self.use & wet[:, None] & wet[self.nb]
        den = (self.D ** 2 * conn).sum(axis=1)
        num = (self.D * (w[self.nb] - w[:, None]) * conn).sum(axis=1)
        r = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 1.0)
        lo, hi = self.ramp
        return np.where(self.fallc, np.where(wet, np.clip((r - lo) / (hi - lo), 0.0, 1.0), 1.0), 0.0)

    def set_rows(self, rows, a):
        T = self.tables
        z = np.sort(self.zraw[rows] - a[:, None] * self.d[rows], axis=1).reshape(len(rows), self.m, self.over).mean(axis=2)
        T.z[rows] = z
        T.S[rows] = np.cumsum(z, axis=1)
        T.Vb[rows] = np.arange(1, self.m + 1)[None, :] * z - T.S[rows]
        T.zmean[rows] = T.S[rows, -1] / self.m
        if T.zmin.base is not T.z:
            T.zmin[rows] = z[:, 0]

    def initialise(self, level):
        """alpha for a given field of levels (the start), tables to match. The caller then sets the initial level again."""
        h = self.tables.depth(np.maximum(level, self.tables.zmin))
        self.alpha = self.target(np.maximum(level, self.tables.zmin), h)
        q = np.round(self.alpha / self.step) * self.step
        rows = np.flatnonzero(q != self.applied)
        if len(rows):
            self.set_rows(rows, q[rows])
            self.applied[rows] = q[rows]

    def update(self):
        w, d = self.stage.centroid_values, self.elev.centroid_values
        h = np.maximum(w - d, 0.0)
        a = self.target(w, h)
        if self.relax > 0.0:
            dt = float(self.domain.timestep or 0.0)
            a = self.alpha + (a - self.alpha) * min(dt / self.relax, 1.0)
        self.alpha = a
        q = np.round(a / self.step) * self.step
        rows = np.flatnonzero(q != self.applied)
        if len(rows):
            self.set_rows(rows, q[rows])
            self.applied[rows] = q[rows]
            eta = self.tables.eta(h)
            w[rows] = eta[rows]
            d[rows] = eta[rows] - h[rows]
            self.op._update(w, h)
            self.changes += len(rows)
        self.calls += 1
        self.alpha_sum += self.applied
