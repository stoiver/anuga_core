"""dam_score.py REF RUN... (2026-12-15): the Branch 5 bench with an embankment at y 55 (launch_b5c.sh), from the state_<k>.npz files.

Each coarse cell's level (its centroid level: for a planar cell the mean of its tilted surface) against the reference's wet
levels averaged over the fine cells whose centroids fall in it, at the end of each step. Bands along the valley: the pool
(y 70-200), the pool's head (200-300), the flowing reach (300-550); cells within 30 m of the thalweg, wet in both.
Also the volume upstream of the crest (y > 55) against the reference's."""
import sys
import numpy as np
from matplotlib.tri import Triangulation
from pathlib import Path

D = Path(__file__).resolve().parent / "results_steep"
BANDS = ((70, 200, "pool"), (200, 300, "head"), (300, 550, "flowing"))


def state(nm, k):
    return np.load(D / nm / f"state_{k}.npz")


ref, runs = sys.argv[1], sys.argv[2:]
k = 1
while (D / ref / f"state_{k}.npz").exists():
    R = state(ref, k); rc, rl, rb, ra = R["cen"], R["level"], R["bed"], R["area"]; rw = rl - rb > 1e-3
    vref = (ra * np.maximum(rl - rb, 0))[rc[:, 1] > 55].sum()
    print(f"step {k}: reference level at the thalweg, pool y 100 / head y 250 / flowing y 400: " +
          " / ".join(f"{rl[np.argmin(np.hypot(rc[:, 0] - 60, rc[:, 1] - yy))]:.3f}" for yy in (100, 250, 400)) + f"; volume above the crest {vref:,.0f} m3")
    for nm in runs:
        S = state(nm, k); c, lv, bd, ar = S["cen"], S["level"], S["bed"], S["area"]
        own = Triangulation(S["nodes"][:, 0], S["nodes"][:, 1], S["tris"]).get_trifinder()(rc[:, 0], rc[:, 1])
        ok = (own >= 0) & rw
        cnt = np.bincount(own[ok], minlength=len(c)); mean = np.bincount(own[ok], weights=rl[ok], minlength=len(c)) / np.maximum(cnt, 1)
        wet = (lv - bd > 1e-3) & (cnt > 0)
        out = []
        for y0, y1, lab in BANDS:
            m = wet & (c[:, 1] > y0) & (c[:, 1] < y1) & (np.abs(c[:, 0] - 60) < 30)
            d = lv[m] - mean[m]
            out.append(f"{lab} {d.mean():+.3f} (rms {np.sqrt((d ** 2).mean()):.3f}, n {m.sum()})" if m.any() else f"{lab} -")
        v = (ar * np.maximum(lv - bd, 0))[c[:, 1] > 55].sum()
        print(f"   {nm:24s} " + "; ".join(out) + f"; volume {v / vref:.3f}")
    k += 1
