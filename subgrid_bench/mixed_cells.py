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

mixed_flux.c computes every edge the same way, subface by subface, so an edge between the two kinds needs no rule
of its own. Compute mode legacy, Euler steps (DE0) only.

    python mixed_cells.py --check        the kernel against the production subgrid kernel, all cells subgrid
"""
import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def library():
    """mixed_flux.c, built beside it when the source is newer."""
    src, lib = HERE / "mixed_flux.c", HERE / "mixed_flux.so"
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["gcc", "-O3", "-fopenmp", "-foffload=disable", "-shared", "-fPIC", "-I", str(ROOT / "anuga/shallow_water/gpu"),
                        "-I", str(ROOT / "anuga/utilities"), str(src), "-o", str(lib), "-lm"], check=True)
    f = ctypes.CDLL(str(lib)).mixed_fluxes
    dbl = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    f.restype = ctypes.c_double
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    f.argtypes = ([ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_int64] + [dbl] * 8 + [i64] * 2
                  + [dbl] * 6 + [u8] + [dbl] * 9 + [ctypes.POINTER(ctypes.c_double)])
    return f


def edge_rows(domain, tables, bed, manning, nsub, standard=None, ds=0.1):
    """Subface beds and 1/n of every side of every edge, (3n, nsub) each, in order along the edge (the neighbour's
    row is the same edge the other way). A subgrid cell's row is the true bed, no lower than the cell's own lowest
    bed; a standard cell's row is its centroid bed."""
    from subgrid_tables import edge_subface_beds
    n = len(tables.area)
    z, inv = edge_subface_beds(domain, tables, nsub, bed, ds=ds, manning=manning, sort=False, zmin=np.full(n, -1.0e9))
    z = np.maximum(z, np.repeat(tables.zmin, 3)[:, None])
    if standard is not None:
        z[np.repeat(standard, 3)] = np.repeat(tables.zmin[standard], 3)[:, None]
    return np.ascontiguousarray(z), np.ascontiguousarray(inv)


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
    """

    def __init__(self, domain, op, standard, plane, beta=1.0, min_sub=1.0e-4, h_dry=1.0e-5, slope_subgrid=False, at=None):
        d = self.domain = domain
        assert d.multiprocessor_mode == 1, "mixed cells: compute mode legacy"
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
        self.nsub = self.rz.shape[1]
        rows = self.rz.reshape(n, 3, -1)
        assert np.ptp(rows[self.standard], axis=2).max(initial=0.0) == 0.0, "a standard cell's edge rows are its centroid bed"
        self.flat = np.ascontiguousarray((np.ptp(rows, axis=2) == 0.0) & (np.ptp(self.ri.reshape(n, 3, -1), axis=2) == 0.0), dtype=np.uint8)
        self.zeta_ev = np.zeros((n, 3))
        self.grad = np.zeros((n, 2))
        self.depth = np.zeros(n)
        nb = d.neighbours
        self.interior = nb >= 0
        self.nbi = np.where(self.interior, nb, np.arange(n)[:, None])
        c = d.centroid_coordinates if at is None else np.asarray(at, float)
        self.dxe = d.get_edge_midpoint_coordinates().reshape(n, 3, 2) - c[:, None, :]
        dxn = np.where(self.interior[:, :, None], c[self.nbi] - c[:, None, :], 2.0 * self.dxe)     # a wall mirrors the cell
        self.M = np.linalg.solve(np.einsum("kij,kil->kjl", dxn, dxn), dxn.transpose(0, 2, 1))       # least squares through the cell's own value
        self.rise = np.einsum("kij,kj->ki", dxn, np.where(self.standard[:, None], plane, 0.0))     # of the cell's own plane, to each neighbour
        self.ne = np.where(self.interior, d.neighbour_edges, 0)
        self.row_min = rows.min(axis=2)                            # the lowest bed of each side of each edge
        self.fn = library()
        if getattr(d, "_subgrid_slot_flux", None) is None:
            d._subgrid_slot_flux, d._subgrid_cell_pres = np.zeros((3 * n, 3)), np.zeros((n, 2))
            d._subgrid_phi, d.subgrid_limited_cell_steps = np.ones(n), 0
        if d.max_speed is None:
            d.max_speed = np.zeros(n)
        self.limited = np.zeros(2)                # cell-steps with the stage, the depth gradient cut back
        self.calls = 0
        orig = d.distribute_to_vertices_and_edges

        def distribute(*args, **kwargs):
            orig(*args, **kwargs)
            self.edges()
        d.distribute_to_vertices_and_edges = distribute
        d.compute_fluxes = self.compute_fluxes

    def edges(self):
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
        over = np.where(std[:, None], h[:, None], w[:, None] - self.row_min)        # each cell's depth over each of its edges
        conn = self.interior & wet[:, None] & wet[nb] & (over > self.min_sub) & (over[nb, self.ne] > self.min_sub)
        dw = np.where(conn, w[nb] - w[:, None], 0.0)
        gw = np.einsum("kij,kj->ki", self.M, dw)
        qw = np.einsum("kej,kj->ke", self.dxe, gw)
        pw = limit(dw, qw, self.beta)
        if not self.slope_subgrid:
            pw = np.where(std, pw, 0.0)
        se += pw[:, None] * qw
        self.grad[:] = pw[:, None] * gw
        # the standard cells' depth: what the neighbour's stage stands above this cell's own plane, carried to it
        dh = np.where(conn, dw - self.rise, 0.0)
        gh = np.einsum("kij,kj->ki", self.M, dh)
        qh = np.einsum("kej,kj->ke", self.dxe, gh)
        ph = limit(dh, qh, self.beta)
        ze[:] = np.where(std[:, None], w[:, None] + ph[:, None] * qh, se)           # centroid stage + (edge depth - centroid depth)
        self.limited += [(pw[std] < 0.999).sum(), (ph[std] < 0.999).sum()]

    def compute_fluxes(self):
        d = self.domain
        out = ctypes.c_double(0.0)
        S, X, Y = self.stage, self.xmom, self.ymom
        d.flux_timestep = self.fn(self.n, self.nsub, d.g, d.epsilon, d.low_froude,
                                  S.edge_values, self.zeta_ev, self.height.edge_values, X.edge_values, Y.edge_values,
                                  S.boundary_values, X.boundary_values, Y.boundary_values, d.neighbours, d.neighbour_edges,
                                  d.normals, d.edgelengths, d.radii, d.areas, self.rz, self.ri, self.flat, self.neff, self.grad, self.depth,
                                  S.explicit_update, X.explicit_update, Y.explicit_update, d.max_speed,
                                  d._subgrid_slot_flux, d._subgrid_cell_pres, ctypes.byref(out))
        d.boundary_flux_sum[0] = out.value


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


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    if "--check" in sys.argv:
        check()
