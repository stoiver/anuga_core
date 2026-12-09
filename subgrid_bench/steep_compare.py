"""Score steep_valley.py runs against their fine reference.

    python steep_compare.py REF RUN [RUN ...] [--out results_steep/compare_X.txt]

For each step of the run (steady at its end): the thalweg's water surface in the reach 100 < y < 500 m against the
reference's at the same points (a point the run leaves dry counts at its bed), the mean depth there, the volume in
the reach, and the time for the discharge through y = 300 m and through the foot to make half of the step's change.
For steps of inflow: the discharge the run would pass at the reference's mean depth (its own three steady states,
joined by power laws).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REACH = (100.0, 500.0)
REACH_PTS = REACH
DEFAULTS = {"tailwater": -2.0}        # arguments added after the first runs were made


def load(name, root):
    d = root / name
    return json.loads((d / "summary.json").read_text()), np.load(d / "series.npz")


def half_time(tm, q, t0, t1, q_from, q_to):
    """Seconds after t0 at which q first passes half way from q_from to q_to (nan if it never does)."""
    m = (tm > t0) & (tm <= t1)
    t, v = tm[m], (q[m] - q_from) / (q_to - q_from)
    k = np.flatnonzero(v >= 0.5)
    if not len(k):
        return float("nan")
    k = k[0]
    if k == 0:
        return float(t[0] - t0)
    return float(t[k - 1] + (0.5 - v[k - 1]) / (v[k] - v[k - 1]) * (t[k] - t[k - 1]) - t0)


def score(S, D):
    py, pbed = D["py"], D["pbed"]
    m = (py > REACH_PTS[0]) & (py < REACH_PTS[1])
    hold = S["args"]["hold"]
    out = []
    qtot = [q + r / 3.6e6 * 120.0 * 600.0 for q, r in zip(S["q"], S["rain"])]
    for k in range(len(D["levels"])):
        lev = D["levels"][k]
        surf = np.maximum(lev, pbed)
        t0, t1 = k * hold, (k + 1) * hold
        sec = list(D["sections"])
        tt = {}
        for name, s in (("mid", 300.0), ("foot", 0.0)):
            j = sec.index(s)
            # the steady discharge through the section before and after: the inflow upstream of it
            share = (600.0 - s) / 600.0
            qa = (S["q"][k - 1] + S["rain"][k - 1] / 3.6e6 * 72000.0 * share) if k else 0.0
            qb = S["q"][k] + S["rain"][k] / 3.6e6 * 72000.0 * share
            tt[name] = half_time(D["tm"], D["qsec"][:, j], t0, t1, qa, qb)
        fl, sd = S["args"]["floor"], S["args"]["side"]
        A = S["volume_reach"][k] / (REACH[1] - REACH[0])                 # the uniform depth that holds the reach's volume: A = floor h + h^2 / side
        heq = 0.5 * sd * (-fl + np.sqrt(fl * fl + 4.0 * A / sd))
        out.append(dict(heq=float(heq), q=S["q"][k], rain=S["rain"][k], qtot=qtot[k], steady=S["steady"][k], surf=surf[m], depth=float((surf - pbed)[m].mean()),
                        dry=float((lev <= pbed + 1.0e-4)[m].mean()), volume=S["volume_reach"][k], t_mid=tt["mid"], t_foot=tt["foot"],
                        normal=S["normal_depth"][k]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--root", type=Path, default=HERE / "results_steep")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--reach", type=float, nargs=2, default=None, help="score the thalweg over this stretch of y (default 100 500; the volume stays that of 100 to 500)")
    args = ap.parse_args()
    global REACH_PTS
    REACH_PTS = tuple(args.reach) if args.reach else REACH
    Sr, Dr = load(args.ref, args.root)
    R = score(Sr, Dr)
    lines = []
    keys = ("floor", "side", "s0", "manning", "q", "rain", "hold", "tailwater")
    lines.append(f"reference {args.ref}: {Sr['mesh']['cells']:,} cells, {Sr['wall_s']:.0f} s, smallest step {Sr['dt_min']:.4f} s; " + ", ".join(f"{k} {Sr['args'].get(k, DEFAULTS.get(k))}" for k in keys))
    lines.append("step: Q m3/s (inflow + rain), reference: mean thalweg depth m (exact uniform depth for the inflow), volume in the reach m3, half-change time at y=300 and at the foot s")
    for k, r in enumerate(R):
        lines.append(f"  step {k + 1}: Q {r['qtot']:.2f} (inflow {r['q']:g}, rain {r['rain']:g} mm/h); depth {r['depth']:.3f} (exact {r['normal']:.3f}; from the volume {r['heq']:.3f}); volume {r['volume']:.1f}; "
                     f"half time {r['t_mid']:.0f}, {r['t_foot']:.0f}; outflow/inflow {r['steady']:.4f}")
    lines.append("")
    lines.append(f"{'run':28s} {'cells':>6s} {'wall':>5s} {'dtmin':>6s} step | {'out/in':>6s} {'depth':>6s} {'d-ref':>7s} {'level mean':>10s} {'rms':>6s} {'dry':>5s} {'vol/ref':>7s} "
                 f"{'h(vol)':>6s} {'-ref':>6s} {'t300':>5s} {'-ref':>5s} {'tfoot':>5s} {'-ref':>5s} {'Q at ref h(vol)':>14s}")
    for name in args.runs:
        try:
            S, D = load(name, args.root)
        except FileNotFoundError:
            lines.append(f"{name:28s} missing")
            continue
        diff = [k for k in keys if S["args"].get(k, DEFAULTS.get(k)) != Sr["args"].get(k, DEFAULTS.get(k))]
        X = score(S, D)
        hs, qq = np.array([x["heq"] for x in X]), np.array([x["qtot"] for x in X])
        for k, (x, r) in enumerate(zip(X, R)):
            e = x["surf"] - r["surf"]
            conv = ""
            if not any(S["rain"]) and len(X) > 1 and (hs > 0).all() and np.all(np.diff(hs) > 0):
                conv = f"{np.exp(np.interp(np.log(r['heq']), np.log(hs), np.log(qq), left=np.nan, right=np.nan)) / r['qtot']:14.3f}"
                if not np.isfinite(float(conv)):          # outside the run's own states: the nearest pair's power law
                    i = 0 if r["heq"] < hs[0] else len(hs) - 2
                    p = np.log(qq[i + 1] / qq[i]) / np.log(hs[i + 1] / hs[i])
                    conv = f"{qq[i] * (r['heq'] / hs[i]) ** p / r['qtot']:13.3f}*"
            wall_txt, dt_txt = (format(S["wall_s"], ".0f"), format(S["dt_min"], ".3f")) if k == 0 else ("", "")
            lines.append(f"{name if k == 0 else '':28s} {S['mesh']['cells'] if k == 0 else '':>6} {wall_txt:>5s} {dt_txt:>6s} {k + 1:4d} | "
                         f"{x['steady']:6.3f} {x['depth']:6.3f} {x['depth'] - r['depth']:+7.3f} {e.mean():+10.3f} {np.sqrt((e ** 2).mean()):6.3f} {x['dry']:5.2f} {x['volume'] / r['volume']:7.2f} {x['heq']:6.3f} {x['heq'] - r['heq']:+6.3f} "
                         f"{x['t_mid']:5.0f} {x['t_mid'] - r['t_mid']:+5.0f} {x['t_foot']:5.0f} {x['t_foot'] - r['t_foot']:+5.0f} {conv}")
        if diff:
            lines.append(f"{'':28s} NOT LIKE FOR LIKE: differs from the reference in {diff}")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
