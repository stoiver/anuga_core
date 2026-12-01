"""Which part of the edge flux carries thin sheet flow down the bare slope of sheet_slope.py?

The mass flux of the central scheme through a subface, between a left and a right state, is

    F = (s+ uL hL - s- uR hR) / (s+ - s-)   +   s+ s- (levelR - levelL) / (s+ - s-)
        transport of each side's discharge        level difference times a wave speed

With one level a cell the level steps down S * (distance between centroids) from each cell to the next one down
the slope. In slow flow s+ s- / (s+ - s-) is close to -sqrt(g d) / 2, d the upper cell's level above the edge, so
the second part passes about sqrt(g d) / 2 * step however rough the ground is. Where the lower cell's level is
below the edge the step counts only down to the edge: sqrt(g d) / 2 * d, the form of a free overfall.

    python sheet_slope_split.py results_sheet/cause/sub_*.npz        # states saved by sheet_slope.py --state

For each steady state this repeats the kernel's flux on every row line in the middle of the plane, split into the
two parts. Their sum should be the inflow, and the second part close to the estimate above.
"""
import sys

import numpy as np

from sheet_slope import LY, MANNING, SLOPE, W

EPS = 1.0e-6


def parts(g, levL, levR, hmL, hmR, uhL, uhR, neL, neR, ez, invn):
    """Transport and level-difference parts of the mass flux on each subface (rows: edges, columns: subfaces).

    lev: level; hm: mean depth; uh: discharge along the edge normal; ne: effective Manning n of each side's cell.
    """
    def side(lev, hm, uh, ne):
        h = np.maximum(lev[:, None] - ez, 0.0)
        wet = hm > EPS
        a = np.where(wet, ne / np.cbrt(np.where(wet, hm, 1.0) ** 2), 0.0)
        u = np.where(wet, uh / np.where(wet, hm, 1.0), 0.0)[:, None] * a[:, None] * np.cbrt(h * h) * invn      # conveyance split
        return h, u, np.sqrt(g * h)
    hL, uL, cL = side(levL, hmL, uhL, neL)
    hR, uR, cR = side(levR, hmR, uhR, neR)
    sp = np.maximum(np.maximum(uL + cL, uR + cR), 0.0)
    sm = np.minimum(np.minimum(uL - cL, uR - cR), 0.0)
    den = sp - sm
    ok = (den >= EPS) & ((hL > 0.0) | (hR > 0.0))
    den = np.where(ok, den, 1.0)
    transport = np.where(ok, (sp * uL * hL - sm * uR * hR) / den, 0.0)
    level = np.where(ok, sp * sm * (np.maximum(levR[:, None], ez) - np.maximum(levL[:, None], ez)) / den, 0.0)
    return transport, level


def split(path):
    d = np.load(path)
    g, q, row = float(d["g"]), float(d["q"]), float(d["row"])
    lev, bed, xm, ym, nb = d["level"], d["bed"], d["xmom"], d["ymom"], d["neighbours"].reshape(-1)
    nrm, length = d["normals"].reshape(-1, 2), d["edgelengths"].reshape(-1)
    ez, invn, neff = d["edge_z"], d["edge_invn"], d["neff"]
    n, nsub = len(lev), ez.shape[1]
    h = lev - bed
    first_order = float(np.abs(d["stage_edge"] - lev[:, None]).max())    # the edge states are the cell's own
    own = np.repeat(np.arange(n), 3)
    ylow = d["nodes"][d["tris"]][:, :, 1].min(axis=1)
    # the south edge of every cell that has one, on a row line in the middle of the plane
    s = np.flatnonzero((nrm[:, 1] < -0.999) & (nb >= 0) & (ylow[own] > 100.0) & (ylow[own] < 300.0))
    k, m = own[s], nb[s]
    uh = lambda c: nrm[s, 0] * xm[c] + nrm[s, 1] * ym[c]
    t, lv = parts(g, lev[k], lev[m], h[k], h[m], uh(k), uh(m), neff[k], neff[m], ez[s], invn[s])
    dl = (length[s] / nsub)[:, None]
    lines = np.unique(np.round(ylow[k], 6))
    per_line = lambda f: np.array([(f * dl)[np.abs(ylow[k] - y) < 1e-6].sum() / W for y in lines])
    qt, ql = per_line(t), per_line(lv)
    mid = (ylow > 100.0) & (ylow + row < 300.0)
    depth = float((h * d["area"])[mid].sum() / d["area"][mid].sum())
    above = float((lev[k] - SLOPE * ylow[k]).mean())                    # the upper cell's level above the row line
    step = float((lev[k] - lev[m]).mean())
    return dict(g=g, q=q, row=row, lines=len(lines), first_order=first_order, depth=depth, above=above,
                estimate=0.5 * np.sqrt(g * above) * min(step, above),
                transport=float(qt.mean()), level=float(ql.mean()), spread=float((qt + ql).std()),
                step=step, manning_q=depth ** (5.0 / 3.0) * np.sqrt(SLOPE) / MANNING,
                cell_q=float(-(ym * d["area"])[mid].sum() / d["area"][mid].sum()))


if __name__ == "__main__":
    hn = lambda q: (q * MANNING / np.sqrt(SLOPE)) ** 0.6
    print("     g   row | depth mm: Manning    run | at a row line, mm: level above it, step in level | through a row line, L/s per m: "
          "inflow, transport, level part (estimate), sum | cells' own discharge (Manning at the run's depth)")
    for r in sorted((split(p) for p in sys.argv[1:]), key=lambda r: (-r["g"], r["row"])):
        assert r["first_order"] < 1e-12
        print(f"{r['g']:6.4f} {r['row']:5.1f} | {1e3*hn(r['q']):17.2f} {1e3*r['depth']:6.2f} | {1e3*r['above']:25.2f} {1e3*r['step']:14.2f}    | "
              f"{1e3*r['q']:36.3f} {1e3*r['transport']:9.3f} {1e3*r['level']:9.3f} ({1e3*r['estimate']:.3f}) {1e3*(r['transport']+r['level']):9.3f} | "
              f"{1e3*r['cell_q']:10.3f} ({1e3*r['manning_q']:.3f})")
