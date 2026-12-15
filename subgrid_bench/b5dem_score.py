"""b5dem_score.py REF [RUN...] (2026-12-16): the b5dem.py runs on the ground's own 1 m pixels (downscale.field), against REF.

Per hold: the gates (the pixels hold each run's water; the discharge through 5 sections across the valley, from the
downscaled unit discharge, against the inflow) and the scores, on the pixels inside the corridor:
  level error   the run's surface less REF's, where both are wet and REF is over 0.05 m deep: median, 90% of |error|, and
                the same within 20 m of the thalweg
  wet           the share of REF's wet pixels (over 0.05 m) dry in the run, and of the run's wet pixels dry in REF
  water         the run's volume in the corridor / REF's
Writes results_b5dem/score.json and, with --maps, results_b5dem/maps.json (2 m pixels, mm as base64 uint16) for the report."""
import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b5dem  # noqa: E402
import downscale as ds  # noqa: E402

ROOT = b5dem.OUT
P = 1.0


def grid():
    from matplotlib.path import Path as MP
    poly, tags, t = b5dem.corridor()
    poly = np.asarray(poly)
    lo, hi = np.floor(poly.min(0)), np.ceil(poly.max(0))
    gx, gy = np.meshgrid(np.arange(lo[0] + 0.5 * P, hi[0], P), np.arange(lo[1] + 0.5 * P, hi[1], P))
    inside = MP(poly).contains_points(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    return gx, gy, inside, t, lo, hi


def sections(t, bed):
    """5 lines across the valley, square to the smoothed thalweg, at 15, 30, 45, 60 and 75% of its length; 0.5 m apart."""
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(t[:, :2], axis=0).T))]
    out = []
    for f in (0.15, 0.3, 0.45, 0.6, 0.75):
        i = int(np.searchsorted(s, f * s[-1]))
        tg = t[min(i + 1, len(t) - 1), :2] - t[max(i - 1, 0), :2]; tg /= np.linalg.norm(tg)
        nr = np.array([-tg[1], tg[0]])
        r = np.arange(-60.0, 60.0, 0.5)
        out.append((t[i, :2] + r[:, None] * nr, tg))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref"); ap.add_argument("runs", nargs="*")
    ap.add_argument("--maps", nargs="*", default=None, help="runs to put in maps.json (the reference first)")
    args = ap.parse_args()
    gx, gy, inside, t, lo, hi = grid()
    px, py = gx[inside], gy[inside]
    bed, man = b5dem.ground()
    from scipy.spatial import cKDTree
    dthal = cKDTree(t[:, :2]).query(np.c_[px, py])[0]
    near = dthal <= 20.0
    secs = sections(t, bed)
    names = [args.ref] + args.runs
    J = {n: json.load(open(ROOT / n / "summary.json")) for n in names}
    F = {n: [ds.field(n, k, px, py, root=ROOT) for k in (1, 2, 3)] for n in names}
    score = {}
    for n in names:
        rows = []
        S = np.load(ROOT / n / "series.npz")
        for k in (1, 2, 3):
            f, r = F[n][k - 1], F[args.ref][k - 1]
            q = J[n]["q"][k - 1]
            # the run's water at the end of the hold (its own cells) against its pixels
            i = int(np.argmin(np.abs(S["times"] - k * J[n]["args"]["hold"])))
            vpix = float(f["h"].sum() * P * P)
            # discharge through the sections, from the downscaled unit discharge
            qs = []
            for line, tg in secs:
                g = ds.field(n, k, line[:, 0], line[:, 1], root=ROOT)
                qs.append(float(((g["qx"] * tg[0] + g["qy"] * tg[1]) * 0.5).sum()))
            wr, wf = r["h"] > 0.05, f["h"] > 0.05
            both = wr & (f["h"] > 0.01)
            err = (f["level"] - r["level"])[both]
            errn = (f["level"] - r["level"])[both & near]
            rows.append(dict(q=q, vol_cells=float(S["vols"][i]), vol_pix=vpix, sections=qs,
                             lev_median=float(np.median(err)), lev_abs90=float(np.percentile(np.abs(err), 90)),
                             lev_near_median=float(np.median(errn)), lev_near_abs90=float(np.percentile(np.abs(errn), 90)), lev_near_absmax=float(np.abs(errn).max()),
                             dry_where_ref_wet=float((wr & ~(f["h"] > 0.01)).sum() / wr.sum()), wet_where_ref_dry=float((wf & ~(r["h"] > 0.01)).sum() / max(wf.sum(), 1)),
                             water_ratio=float(f["h"].sum() / r["h"].sum()), steady=J[n]["steady"][k - 1]))
            print(f"{n:16s} Q {q:4g}: cells {J[n]['mesh']['cells']:6d}; pixels/cells water {vpix / max(rows[-1]['vol_cells'], 1e-9):.3f}; sections {np.round(qs, 2)}; "
                  f"level err median {rows[-1]['lev_median']:+.3f}, |err| 90% {rows[-1]['lev_abs90']:.3f}; near the thalweg median {rows[-1]['lev_near_median']:+.3f}, 90% {rows[-1]['lev_near_abs90']:.3f}, max {rows[-1]['lev_near_absmax']:.3f}; "
                  f"dry where ref wet {rows[-1]['dry_where_ref_wet']:.3f}, wet where ref dry {rows[-1]['wet_where_ref_dry']:.3f}; water/ref {rows[-1]['water_ratio']:.3f}; out/in {rows[-1]['steady']:.4f}", flush=True)
        score[n] = dict(cells=J[n]["mesh"]["cells"], wall_s=J[n]["wall_s"], steps=J[n]["steps"], holds=rows)
    (ROOT / "score.json").write_text(json.dumps(score, indent=1))
    if args.maps:
        B = 2
        ny, nx = gx.shape[0] // B, gx.shape[1] // B
        b64 = lambda a: base64.b64encode(np.clip(np.round(a * 1000), 0, 65535).astype("<u2").tobytes()).decode()
        def block(v, wet):
            full = np.zeros(gx.shape); full[inside] = v
            w = np.zeros(gx.shape, bool); w[inside] = wet
            a = full[:ny * B, :nx * B].reshape(ny, B, nx, B); m = w[:ny * B, :nx * B].reshape(ny, B, nx, B)
            s = np.where(m, a, 0.0).sum(axis=(1, 3)) / np.maximum(m.sum(axis=(1, 3)), 1)
            return np.where(m.mean(axis=(1, 3)) >= 0.5, s, 0.0)
        maps = {}
        for n in args.maps:
            maps[n] = []
            for k in (1, 2, 3):
                f = F[n][k - 1]; wet = f["h"] > 0.01
                maps[n].append(dict(h=b64(block(f["h"], wet)), s=b64(block(f["speed"], wet))))
        insb = inside[:ny * B, :nx * B].reshape(ny, B, nx, B).mean(axis=(1, 3)) >= 0.5
        zb = np.zeros(gx.shape); zb[inside] = bed(px, py)
        zb = zb[:ny * B, :nx * B].reshape(ny, B, nx, B).mean(axis=(1, 3))
        poly = np.asarray(b5dem.corridor()[0])
        s0 = np.load(ROOT / args.maps[1] / "state_3.npz")
        e = np.unique(np.sort(np.concatenate([s0["tris"][:, [0, 1]], s0["tris"][:, [1, 2]], s0["tris"][:, [2, 0]]]), axis=1), axis=0)
        nd = s0["nodes"]
        out = dict(x0=float(lo[0]), y0=float(lo[1]), px=B, nx=nx, ny=ny, q=J[args.ref]["q"], runs=args.maps, maps=maps,
                   inside=base64.b64encode(np.packbits(insb.ravel())).decode(), z=base64.b64encode(np.round(zb * 100).astype("<u2").tobytes()).decode(),
                   poly=np.round(poly - lo, 1).tolist(), thalweg=np.round(t[:, :2] - lo, 1).tolist(),
                   edges=np.round(np.c_[nd[e[:, 0]] - lo, nd[e[:, 1]] - lo], 1).tolist(), score=score,
                   cells={n: J[n]["mesh"]["cells"] for n in names}, origin=b5dem.ORIGIN.tolist())
        (ROOT / "maps.json").write_text(json.dumps(out, separators=(",", ":")))
        print("maps.json", (ROOT / "maps.json").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
