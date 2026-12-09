"""Stream-frame cells (#508 phase 2, candidate A; a bench prototype, off by default, compute mode legacy only).

With the stream fall (stream_fall.py) a cell's storage is a level pool over beds that have the stream's fall inside
the cell taken out, so the cell's level is the stream's level at its exit and the pool has the stream's depth along
the whole stream. The edges keep their real beds and are offered that one level, so at the edge where the stream
enters, the cell shows a depth that is short by the fall inside the cell, the two sides' levels differ by that
fall, and the flux's level-difference term carries discharge the cell's momentum does not (11% at 3 m3/s on the
steep valley's 10 m rows: steep_handcheck.py).

Here each stream cell's surface is parallel to its thalweg: at edge e the cell offers the level

    eta_c + alpha_c F_ce,      F_ce = the fall taken out of the bed where the edge is lowest

so the stream has its own depth at the edge it enters by as well as at its exit. The kernel
(core_compute_fluxes_subgrid) takes the edge levels from stage.edge_values and the bed source from the level at
the centroid, so the difference, g x (flow area at the edge) x alpha F_ce along the edge's normal, summed over the
edges, is the weight of the water along the thalweg: gravity at the stream's slope, with no other term.

alpha_c, between 0 and 1, takes the cell back to a level pool where water ponds. In a stream at its own slope the
neighbours' levels satisfy eta_j + F_je = eta_c + F_ce; in a pond they are equal. So with D_e = F_ce - F_je over
the connected neighbours, r = sum D_e (eta_j - eta_c) / sum D_e^2 is 1 in the stream and 0 in the pond, and
alpha = clip((r - lo) / (hi - lo), 0, 1). alpha 0 is the stream-fall cell as it is today.
"""
import numpy as np


class Stream_frame:
    def __init__(self, domain, op, point_fall, bed, ramp=(0.1, 0.5), min_fall=0.01, h_dry=1.0e-3, npts=65, fixed_alpha=None, relax=0.0, inset=0.5):
        self.domain, self.op = domain, op
        n = len(domain)
        nodes, tris = domain.nodes, domain.triangles
        s = np.linspace(0.0, 1.0, npts)
        F = np.zeros((n, 3))
        zlow = np.zeros((n, 3))
        cells = np.arange(n)
        for i in range(3):                                           # edge i lies opposite vertex i
            a, b = nodes[tris[:, (i + 1) % 3]], nodes[tris[:, (i + 2) % 3]]
            x = a[:, None, 0] + s * (b - a)[:, None, 0]
            y = a[:, None, 1] + s * (b - a)[:, None, 1]
            z = bed(x, y)
            # the fall is read `inset` inside the cell: on the edge itself a raster pixel may be the neighbour's
            nrm = -np.asarray(domain.normals).reshape(n, 3, 2)[:, i, :]
            f = np.stack([point_fall(x[:, j] + inset * nrm[:, 0], y[:, j] + inset * nrm[:, 1], cells) for j in range(npts)], axis=1)
            low = z <= z.min(axis=1, keepdims=True) + 0.01
            F[:, i] = (f * low).sum(axis=1) / low.sum(axis=1)
            zlow[:, i] = z.min(axis=1)
        self.F = np.where(F > min_fall, F, 0.0)
        nb = domain.neighbours
        self.interior = nb >= 0
        self.nb = np.where(self.interior, nb, cells[:, None])
        ne = np.where(self.interior, domain.neighbour_edges, 0)
        self.Fn = np.where(self.interior, self.F[self.nb, ne], 0.0)   # the neighbour's own offset at the shared edge
        self.D = self.F - self.Fn
        self.use = self.interior & (np.abs(self.D) > min_fall)
        self.stream = (self.F > 0.0).any(axis=1)
        self.zlow, self.ramp, self.h_dry, self.fixed, self.relax = zlow, ramp, h_dry, fixed_alpha, relax
        self.alpha = np.zeros(n)
        self.calls, self.alpha_sum = 0, np.zeros(n)
        Q = domain.quantities
        self.stage, self.elev, self.height, self.xmom, self.ymom = (Q[k] for k in ("stage", "elevation", "height", "xmomentum", "ymomentum"))
        orig = domain.distribute_to_vertices_and_edges

        def distribute(*args, **kwargs):
            orig(*args, **kwargs)
            self.edges()
        domain.distribute_to_vertices_and_edges = distribute
        print(f"==> stream frame: {int(self.stream.sum())} of {n} cells hold a stream that falls; offset at an edge, over the nonzero ones 5/50/95% "
              f"{np.percentile(self.F[self.F > 0], [5, 50, 95]).round(3) if self.stream.any() else '-'} m; ramp {ramp}"
              + (f"; alpha fixed at {fixed_alpha:g}" if fixed_alpha is not None else ""), flush=True)

    def edges(self):
        w = self.stage.centroid_values
        h = np.maximum(w - self.elev.centroid_values, 0.0)
        wet = h > self.h_dry
        if self.fixed is not None:
            alpha = np.where(self.stream & wet, self.fixed, 0.0)
        else:
            wn = w[self.nb]
            # connected: both wet and the higher of the two stream-frame levels over the edge's lowest bed
            conn = self.use & wet[:, None] & wet[self.nb] & (np.maximum(w[:, None] + self.F, wn + self.Fn) > self.zlow + self.h_dry)
            den = (self.D ** 2 * conn).sum(axis=1)
            num = (self.D * (wn - w[:, None]) * conn).sum(axis=1)
            r = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 1.0)     # no neighbour to judge by: a stream
            lo, hi = self.ramp
            alpha = np.where(self.stream & wet, np.clip((r - lo) / (hi - lo), 0.0, 1.0), 0.0)
            if self.relax > 0.0:
                dt = float(self.domain.timestep or 0.0)
                alpha = self.alpha + (alpha - self.alpha) * min(dt / self.relax, 1.0)
        self.alpha = alpha
        self.stage.edge_values[:] = w[:, None] + alpha[:, None] * self.F
        self.height.edge_values[:] = h[:, None]
        self.xmom.edge_values[:] = self.xmom.centroid_values[:, None]
        self.ymom.edge_values[:] = self.ymom.centroid_values[:, None]
        self.calls += 1
        self.alpha_sum += alpha
