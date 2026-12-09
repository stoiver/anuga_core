"""Edge levels with the fall, for the all-floor stream fall with the pool rule (#508; a bench prototype, off by default, legacy mode only).

With the stream fall a cell's level is the stream's level at the cell's exit, and every edge of the cell is offered that one
level over the edge's real beds. Neighbours' levels then step by the fall between their exits, so (steep_edgetrace.py,
2026-12-09) the flux's level-jump term carries 20 to 63% of the discharge free of friction, and the pressure on the edges
gives 0.5 to 0.85 of the water's weight.

Here each fall cell offers edge e the level it reads there,

    eta_c + alpha_c F_ce,     F_ce = the cell's fall averaged along the edge (read `inset` inside the cell)

with alpha_c the pool rule's applied alpha (pool_fall.py), so storage, reading and edge levels share one alpha and a pond
(alpha 0) is a level pool. This is stream_frame.py's edge offset with the average along the edge in place of the value at
the edge's lowest point, on every fall cell.

Weight of the wedge (weight=True). The kernel's bed term B is the reaction of the real bed on a level pool at eta_c, which
holds less water than the cell: with the edge levels above, -sum n (P - B) = g grad(F) A (h - F_c) in uniform flow, short
of the weight by F_c / h. The source  -g alpha grad(F) (h - h_flat)  is the reaction on the rest: h the stored mean depth,
h_flat the mean depth of a level pool at eta_c over the cell's real beds; it is 0 at alpha 0.
"""
import numpy as np

G = 9.8


class Edge_frame:
    def __init__(self, domain, point_fall, pool, weight=False, npts=17, inset=0.5, h_dry=1.0e-3):
        self.domain, self.pool, self.weight, self.h_dry = domain, pool, weight, h_dry
        n = len(domain)
        nodes, tris = domain.nodes, domain.triangles
        cells = np.arange(n)
        V = nodes[tris]
        cen = V.mean(axis=1)
        s = (np.arange(npts) + 0.5) / npts
        nrm = -np.asarray(domain.normals).reshape(n, 3, 2)
        F = np.zeros((n, 3))
        for i in range(3):                                           # edge i lies opposite vertex i
            a, b = V[:, (i + 1) % 3], V[:, (i + 2) % 3]
            f = [point_fall(a[:, 0] + t * (b - a)[:, 0] + inset * nrm[:, i, 0], a[:, 1] + t * (b - a)[:, 1] + inset * nrm[:, i, 1], cells) for t in s]
            F[:, i] = np.mean(f, axis=0)
        self.F = np.where(pool.fallc[:, None], F, 0.0)
        # the fall's gradient in the cell, from its values just inside the corners
        P = V + 0.05 * (cen[:, None, :] - V)
        fv = np.stack([point_fall(P[:, j, 0], P[:, j, 1], cells) for j in range(3)], axis=1)
        A = np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]], axis=1)
        self.grad = np.where(pool.fallc[:, None], np.linalg.solve(A, np.stack([fv[:, 1] - fv[:, 0], fv[:, 2] - fv[:, 0]], axis=1)[:, :, None])[:, :, 0], 0.0)
        self.zraw = pool.zraw
        self.rows = np.flatnonzero(pool.fallc)
        self.wedge = np.zeros((n, 2))
        Q = domain.quantities
        self.stage, self.elev, self.height, self.xmom, self.ymom = (Q[k] for k in ("stage", "elevation", "height", "xmomentum", "ymomentum"))
        orig = domain.distribute_to_vertices_and_edges              # the pool rule's wrapper: alpha and the tables first

        def distribute(*args, **kwargs):
            orig(*args, **kwargs)
            self.edges()
        domain.distribute_to_vertices_and_edges = distribute
        if weight:
            domain.forcing_terms.append(self.force)
        print(f"==> edge frame: {len(self.rows)} fall cells; edge offsets 5/50/95% {np.percentile(self.F[self.rows], [5, 50, 95]).round(3)} m; "
              f"fall gradient, median size {np.median(np.hypot(*self.grad[self.rows].T)):.4f}; wedge weight {'on' if weight else 'off'}", flush=True)

    def edges(self):
        w = self.stage.centroid_values
        h = np.maximum(w - self.elev.centroid_values, 0.0)
        a = np.where(h > self.h_dry, self.pool.applied, 0.0)
        self.stage.edge_values[:] = w[:, None] + a[:, None] * self.F
        self.height.edge_values[:] = h[:, None]
        self.xmom.edge_values[:] = self.xmom.centroid_values[:, None]
        self.ymom.edge_values[:] = self.ymom.centroid_values[:, None]

    def force(self, domain):
        r = self.rows
        w = self.stage.centroid_values
        h = np.maximum(w - self.elev.centroid_values, 0.0)
        a = np.where(h[r] > self.h_dry, self.pool.applied[r], 0.0)
        hflat = np.maximum(w[r, None] - self.zraw[r], 0.0).mean(axis=1)
        s = -G * (a * np.maximum(h[r] - hflat, 0.0))[:, None] * self.grad[r]
        self.wedge[:] = 0.0
        self.wedge[r] = s
        self.xmom.explicit_update[r] += s[:, 0]
        self.ymom.explicit_update[r] += s[:, 1]
        cp = getattr(domain, "_subgrid_cell_pres", None)           # the draining-time limiter rebuilds the updates from this
        if cp is not None:
            cp[r] += s * domain.areas[r, None]
