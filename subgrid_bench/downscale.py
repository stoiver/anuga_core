"""downscale.py RUN [STEP] [--pixel 1] (2026-12-16): the depth and the velocity of a steep-valley run (steep_valley.py --state)
on the ground's own pixels.

Depth: each pixel takes the water surface of the cell it lies in, less its own ground,
    h(x) = max(0, w_c + alpha_c * plane_c . (x - cen_c) - z(x)),
w_c the cell's level at its centroid, alpha_c its tilt (0 for a cell with one level and for standard ANUGA), plane_c the
gradient of its reference plane. This is the surface the subgrid solver stores the water under, so the pixels hold the
cell's volume (up to the difference between the pixels and the cell's storage samples).

Velocity (a model, not solved for): the cell's mean unit discharge (from its edge fluxes, cell_discharge) shared among
its pixels by conveyance,
    q(x) = qbar_c * K(x) / mean_c(K),     K = h^(5/3) / n,
in the cell's direction; speed = |q| / h. The cell's discharge is kept; the fast water goes where it is deep and smooth.
Flow that turns or eddies inside a cell is not represented.

For a standard run the same holds with alpha 0: on a fine mesh (the reference) it is close to the cell values themselves.

Library use: field(run, step, px, py) -> dict(h, qx, qy, speed, level, cell).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.tri import Triangulation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from steep_valley import profile_functions  # noqa: E402

D = HERE / "results_steep"
DRY = 1.0e-3


def ground(run, root=None):
    """bed(x, y) and n(x, y) of a run: the DEM for a b5dem.py run, else rebuilt from its arguments as steep_valley.main does."""
    j = json.load(open((root or D) / run / "summary.json"))
    a = argparse.Namespace(**j["args"])
    if j.get("bench") == "b5dem":
        import b5dem
        bed, man = b5dem.ground()
        return bed, man, a
    cross, nfun = profile_functions(a)

    def bed(x, y):
        z = a.s0 * np.asarray(y, float) + cross(np.asarray(x, float))
        if a.dam > 0.0:
            z = z + a.dam * np.maximum(0.0, 1.0 - np.abs(np.asarray(y, float) - 55.0) / 5.0)
        return z

    return bed, (lambda x, y: nfun(np.asarray(x, float))), a


def cell_discharge(s):
    """A subgrid cell's mean unit discharge (m2/s, x and y). From the edge fluxes where the state has them (slot_flux,
    legacy mode): qbar = -(1/A) sum_e F_e (m_e - c), F_e the volume flux into the cell through edge e (m3/s), m_e the
    edge's midpoint (Perot's reconstruction; exact for uniform flow). This is the water the solver moves. A one-level
    cell's momentum is not: on the Branch 5 bench it carries 40-70% of the discharge (the water steps down the level
    staircase through the edge fluxes), so the momentum is used only where the edge fluxes were not saved."""
    if "slot_flux" not in s.files:
        return s["xmom"], s["ymom"]
    n = len(s["area"])
    F = s["slot_flux"][:, 0].reshape(n, 3)
    nd, tr, c = s["nodes"], s["tris"], s["cen"]
    mid = np.stack([0.5 * (nd[tr[:, (i + 1) % 3]] + nd[tr[:, (i + 2) % 3]]) for i in range(3)], axis=1)   # edge i is opposite vertex i
    q = -(F[:, :, None] * (mid - c[:, None, :])).sum(axis=1) / s["area"][:, None]
    return q[:, 0], q[:, 1]


def field(run, step, px, py, root=None):
    s = np.load((root or D) / run / f"state_{step}.npz")
    bed, man, a = ground(run, root)
    cell = np.asarray(Triangulation(s["nodes"][:, 0], s["nodes"][:, 1], s["tris"]).get_trifinder()(px, py))
    inside = cell >= 0
    c = np.where(inside, cell, 0)
    w = s["level"]
    if "tilt_alpha" in s.files:
        al = np.where(s["tilt_planar"], s["tilt_alpha"], 0.0)
        pl = s["plane"]
        surf = w[c] + al[c] * (pl[c, 0] * (px - s["cen"][c, 0]) + pl[c, 1] * (py - s["cen"][c, 1]))
    else:
        surf = w[c]
    z = bed(px, py)
    if a.solver == "std":
        # a standard cell's answer is its own depth (its bed is the ground at its centroid): the cell values, no sharing
        hc = np.maximum(w - s["bed"], 0.0)
        h = np.where(inside, hc[c], 0.0)
        wet = h > DRY
        qx, qy = np.where(inside, s["xmom"][c], 0.0), np.where(inside, s["ymom"][c], 0.0)
        speed = np.where(wet, np.hypot(qx, qy) / np.where(wet, h, 1.0), 0.0)
        return dict(h=h, qx=qx, qy=qy, speed=speed, level=np.where(inside & wet, w[c], np.nan), z=z, cell=cell, wet=wet)
    h = np.where(inside, np.maximum(surf - z, 0.0), 0.0)
    K = h ** (5.0 / 3.0) / man(px, py)
    n = len(w)
    ksum = np.bincount(c[inside], K[inside], minlength=n)
    cnt = np.bincount(c[inside], minlength=n)
    kbar = np.where(cnt > 0, ksum / np.maximum(cnt, 1), 0.0)
    share = np.where(kbar[c] > 0.0, K / np.where(kbar[c] > 0.0, kbar[c], 1.0), 0.0)
    qbx, qby = cell_discharge(s)
    qx, qy = qbx[c] * share, qby[c] * share
    wet = h > DRY
    speed = np.where(wet, np.hypot(qx, qy) / np.where(wet, h, 1.0), 0.0)
    return dict(h=h, qx=qx, qy=qy, speed=speed, level=np.where(inside, surf, np.nan), z=z, cell=cell, wet=wet)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("step", type=int, nargs="?", default=3)
    ap.add_argument("--pixel", type=float, default=1.0)
    ap.add_argument("--png", type=Path, default=None)
    args = ap.parse_args()
    p = args.pixel
    gx, gy = np.meshgrid(np.arange(0.5 * p, 120.0, p), np.arange(0.5 * p, 600.0, p))
    f = field(args.run, args.step, gx.ravel(), gy.ravel())
    j = json.load(open(D / args.run / "summary.json"))
    reach = (gy.ravel() > 100.0) & (gy.ravel() < 500.0)
    print(f"{args.run} step {args.step} (Q {j['q'][args.step - 1]:g} m3/s): pixels hold {f['h'][reach].sum() * p * p:.1f} m3 in the reach, "
          f"the run {j['volume_reach'][args.step - 1]:.1f} m3; wet pixels {f['wet'].mean():.1%}; largest speed {f['speed'].max():.2f} m/s")
    if args.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(8, 12), sharey=True)
        for k, (key, lab) in enumerate((("h", "depth (m)"), ("speed", "speed (m/s)"))):
            im = ax[k].imshow(np.ma.masked_where(~f["wet"].reshape(gx.shape), f[key].reshape(gx.shape)), origin="lower", extent=(0, 120, 0, 600), cmap="Blues")
            fig.colorbar(im, ax=ax[k], label=lab, shrink=0.6)
        fig.suptitle(f"{args.run} step {args.step}")
        fig.savefig(args.png, dpi=110)


if __name__ == "__main__":
    main()
