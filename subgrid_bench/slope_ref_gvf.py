"""Steady reference for the slope with ditches of sheet_slope.py, by the backwater curve (no mesh).

The flow is the same at every x, so the steady state is one curve in y: discharge q everywhere, depth by
dh/ds = (S - Sf) / (1 - Fr^2) down the ground (s downstream, Sf = n^2 q^2 / h^(10/3)), critical depth at the free
fall at y = 0, and at each ditch a level pool joined to the sheet at its two lips. The join is done two ways, which
bracket what a ditch can do: energy kept at both lips, or the sheet's velocity head lost where it enters the pool.
The mean depth is taken as sheet_slope.py takes it: water volume over plan area for 100 < y < 300.

    python slope_ref_gvf.py [--q 0.6 3.4] [--first-ditch 37.5] [--steps 200000]
"""
import argparse

import numpy as np

from sheet_slope import DITCH_DEPTH, DITCH_WIDTH, LY, MANNING, SLOPE

G = 9.8


def profile(q, ditches, lost, ds):
    """Depth on a grid going upstream from the fall. Returns y, depth (bed to surface), for the ground and the pools."""
    hc = (q * q / G) ** (1.0 / 3.0)

    def rhs(h):                                    # dh/dy going upstream (y up the slope): -(S - Sf) / (1 - Fr^2)
        return -(SLOPE - (MANNING * q) ** 2 / h ** (10.0 / 3.0)) / (1.0 - q * q / (G * h ** 3))

    def energy_depth(E, zb, guess):                # subcritical depth with zb + h + q^2 / (2 g h^2) = E
        h = guess
        for _ in range(60):
            f = zb + h + q * q / (2 * G * h * h) - E
            h -= f / (1.0 - q * q / (G * h ** 3))
        return h
    ys, hs = [], []
    y, h = 0.0, 1.02 * hc                          # just above critical: the curve leaves it at once
    edges = sorted([(d - 0.5 * DITCH_WIDTH, d + 0.5 * DITCH_WIDTH) for d in ditches])
    for lo, hi in edges + [(LY, LY)]:
        n = max(int(np.ceil((lo - y) / ds)), 1)
        step = (lo - y) / n
        for _ in range(n):                         # RK4 up the ground to the south lip
            ys.append(y); hs.append(h)
            k1 = rhs(h); k2 = rhs(h + 0.5 * step * k1); k3 = rhs(h + 0.5 * step * k2); k4 = rhs(h + step * k3)
            h += step * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            y += step
        ys.append(y); hs.append(h)
        if lo >= LY:
            break
        E = SLOPE * lo + h + q * q / (2 * G * h * h)                       # energy level at the south lip
        zd = SLOPE * 0.5 * (lo + hi) - DITCH_DEPTH
        hp = energy_depth(E, zd, E - zd)                                   # the pool (friction across 0.8 m: nothing)
        wp = zd + hp
        for yy in (lo, hi):                                                # the walls of the ditch are vertical: two points at each lip
            ys.append(yy); hs.append(hp)
        y = hi
        h = (wp - SLOPE * hi) if lost else energy_depth(E, SLOPE * hi, E - SLOPE * hi)
    return np.array(ys), np.array(hs)


def mean_depth(y, h, a=100.0, b=300.0):
    m = (y >= a - 1e-9) & (y <= b + 1e-9)                  # y does not decrease; a wall is two points at one y
    yy, hh = y[m], h[m]
    return float(np.sum(0.5 * (hh[1:] + hh[:-1]) * np.diff(yy)) / (b - a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=float, nargs="+", default=[0.6, 3.4], help="L/s per metre")
    ap.add_argument("--first-ditch", type=float, default=37.5, help="y of the southmost ditch (37.5 with --heights 25; 12.5 with rows 12.1 0.8 12.1)")
    ap.add_argument("--ds", type=float, nargs="+", default=[0.01, 0.005])
    args = ap.parse_args()
    for qL in args.q:
        q = 1e-3 * qL
        hn = (q * MANNING / np.sqrt(SLOPE)) ** 0.6
        for name, ditches in (("bare", []), ("ditches", np.arange(args.first_ditch, LY, 25.0))):
            for lost in ((False,) if name == "bare" else (False, True)):
                out = []
                for ds in args.ds:
                    y, h = profile(q, ditches, lost, ds)
                    out.append(mean_depth(y, h))
                m = (y > 100) & (y < 125)
                yy, hh = y[m], h[m]
                g = hh < 0.3
                print(f"q {qL:g} L/s/m, {name}{', head lost entering the pool' if lost else (', energy kept' if name != 'bare' else '')}: mean depth 100 < y < 300 "
                      + " / ".join(f"{1000*v:.4f}" for v in out) + f" mm at ds {args.ds} m (Manning {1000*hn:.3f}); sheet in 100 < y < 125: {1000*hh[g].min():.3f} to {1000*hh[g].max():.3f} mm"
                      + (f", pool {1000*hh[~g].mean():.2f} mm deep" if (~g).any() else ""), flush=True)


if __name__ == "__main__":
    main()
