"""b5dem_figure.py RUN [BASE] [--ref REF] [--out PNG] (2026-12-17): one figure of a b5dem.py coarse run against the reference.

Panels: the run's mesh on the hillshade with the control lines it was built on (sill crests, pool rims, the drop's lip,
constrictions) and each tilted cell's plane direction; the depth error (run - reference, downscaled to the 1 m pixels)
at the lowest and highest inflows; the long profile of the water level along the creek (the median over each 10 m
section of the thalweg) for the reference, RUN and, if given, BASE; and a table of scores for RUN (and BASE).

The scores use b5dem_score.py's definitions (pixels wet over 5 cm in the reference; "near the thalweg" within 20 m);
the profile rms and the level 10 m above the drop's lip are from the 10 m sections. Nothing is written but the PNG
(default results_b5dem/figure_RUN.png).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b5dem  # noqa: E402
import b5dem_score as sc  # noqa: E402
import downscale as ds  # noqa: E402


def control_lines(mesh):
    """The lines a mesh was built on, by kind (empty for a mesh without them)."""
    out = dict(sills=[], rims=[], lips=[], cons=[])
    if mesh == "coarse_crest":
        out["sills"] = [ln for *_, ln in b5dem.channel_sills()]
    elif mesh in ("coarse_rim", "coarse_lip", "coarse_xs"):
        sl = b5dem.channel_sills()
        out["sills"] = [ln for *_, ln in sl]; out["rims"] = list(b5dem.pool_rims(sl))
        if mesh == "coarse_lip":
            out["lips"] = [ln for *_, ln in b5dem.drop_lips()]
    elif mesh == "coarse_ctrl":
        sl, cons = b5dem.channel_controls()
        out["sills"] = [ln for *_, ln in sl]; out["rims"] = list(b5dem.pool_rims(sl))
        out["lips"] = [ln for *_, ln in b5dem.drop_lips()]; out["cons"] = [ln for *_, ln in cons]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("base", nargs="?", default=None)
    ap.add_argument("--ref", default="ref"); ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource, TwoSlopeNorm
    from scipy.spatial import cKDTree

    OUT = b5dem.OUT
    runs = [r for r in (args.run, args.base) if r]
    J = {r: json.load(open(OUT / r / "summary.json")) for r in runs + [args.ref]}
    q = J[args.ref]["q"]
    lo_k, hi_k = 1, len(q)
    poly, _, t = b5dem.corridor(); poly = np.asarray(poly); tt = t[:, :2]
    zg, _, x0, ytop = b5dem.rasters()
    lo, hi = poly.min(0) - 15, poly.max(0) + 15
    r0, r1 = int(ytop - hi[1]), int(ytop - lo[1]); c0, c1 = int(lo[0] - x0), int(hi[0] - x0)
    sub = zg[r0:r1, c0:c1]
    ls = LightSource(315, 45)
    ext = (lo[0], hi[0], lo[1], hi[1])
    s = np.load(OUT / args.run / f"state_{hi_k}.npz")
    nodes, tris, cen = s["nodes"], s["tris"], s["cen"]
    mesh = J[args.run]["args"]["mesh"]
    lines = control_lines(mesh)

    gx, gy, ins, _, _, _ = sc.grid()
    F = {(r, k): ds.field(r, k, gx.ravel(), gy.ravel(), root=OUT) for r in runs + [args.ref] for k in (lo_k, hi_k)}
    s_ = np.r_[0.0, np.cumsum(np.hypot(*np.diff(tt, axis=0).T))]
    dth, jt = cKDTree(tt).query(np.c_[gx.ravel(), gy.ravel()])
    jt = jt.reshape(gx.shape); near = (dth.reshape(gx.shape) <= 20.0)[ins]
    bed, _ = b5dem.ground()
    zb = bed(gx, gy)
    zl = np.array([np.nanmin(np.where(ins & (jt == j), zb, np.nan)) for j in range(len(tt))])

    def prof(r, k):
        L = np.where(F[r, k]["h"].reshape(gx.shape) > 0.01, F[r, k]["level"].reshape(gx.shape), np.nan)
        return np.array([np.nanmedian(L[ins & (jt == j)]) if np.isfinite(L[ins & (jt == j)]).any() else np.nan for j in range(len(tt))])
    P = {(r, k): prof(r, k) for r in runs + [args.ref] for k in (lo_k, hi_k)}
    lip_s = [b5dem.drop_lips()[0][0]] if b5dem.drop_lips() else []

    def scores(r, k):
        f, g = F[r, k], F[args.ref, k]
        fh, gh = f["h"].reshape(gx.shape)[ins], g["h"].reshape(gx.shape)[ins]
        fl, gl = f["level"].reshape(gx.shape)[ins], g["level"].reshape(gx.shape)[ins]
        wr = gh > 0.05; both = wr & (fh > 0.01)
        en = (fl - gl)[both & near]
        d = P[r, k] - P[args.ref, k]
        return dict(rms=np.sqrt(np.nanmean(d ** 2)), lip=(d[np.argmin(np.abs(s_ - (lip_s[0] - 10.0)))] if lip_s else np.nan),
                    med=np.median(en), a90=np.percentile(np.abs(en), 90), water=fh.sum() / gh.sum(),
                    dry=(wr & ~(fh > 0.01)).sum() / wr.sum())
    S = {(r, k): scores(r, k) for r in runs for k in (lo_k, hi_k)}

    fig = plt.figure(figsize=(18, 13.5), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 0.85])
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(ls.shade(sub, plt.cm.gist_earth, vert_exag=2, blend_mode="soft"), extent=ext)
    ax.triplot(nodes[:, 0], nodes[:, 1], tris, lw=0.4, color="k", alpha=0.7)
    ax.plot(*np.r_[poly, poly[:1]].T, color="0.2", lw=1.2)
    for key, c, lab in (("sills", "#d62728", "sill crests"), ("rims", "#ff7f0e", "pool rims"), ("lips", "#9467bd", "drop lip"),
                        ("cons", "#17becf", "constriction")):
        for i, ln in enumerate(lines[key]):
            ax.plot(*np.asarray(ln).T, color=c, lw=3, solid_capstyle="round", label=lab if i == 0 else None)
    if "plane" in s.files:
        pl = s["plane"]; tp = s["tilt_planar"]; mag = np.maximum(np.hypot(*pl.T), 1e-9)
        ax.quiver(cen[tp, 0], cen[tp, 1], -pl[tp, 0] / mag[tp], -pl[tp, 1] / mag[tp], color="white", edgecolor="k", linewidth=0.4,
                  scale=40, width=0.004, label="downhill on the cell plane")
    a_ = np.array(J[args.run]["mesh"]["area_min"]), np.array(J[args.run]["mesh"]["area_max"])
    ax.set_title(f"Mesh {mesh}: {len(tris)} cells, {a_[0]:.0f}–{a_[1]:.0f} m², min angle {J[args.run]['mesh']['smallest_angle']:.0f}°\n"
                 f"run {args.run}; arrows: plane direction", fontsize=11)
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)

    norm = TwoSlopeNorm(0.0, -0.5, 0.5)
    grey = ls.hillshade(sub, vert_exag=2)
    for col, k in ((1, lo_k), (2, hi_k)):
        a2 = fig.add_subplot(gs[0, col], sharex=ax, sharey=ax)
        a2.imshow(grey, extent=ext, cmap="gray", vmin=0, vmax=1.3)
        dh = (F[args.run, k]["h"] - F[args.ref, k]["h"]).reshape(gx.shape)
        wet = ((F[args.run, k]["h"] > 0.01) | (F[args.ref, k]["h"] > 0.01)).reshape(gx.shape) & ins
        im = a2.pcolormesh(gx, gy, np.where(wet, dh, np.nan), cmap="RdBu", norm=norm, shading="nearest")
        a2.contour(gx, gy, (F[args.ref, k]["h"].reshape(gx.shape) > 0.01) & ins, [0.5], colors="k", linewidths=0.8)
        a2.triplot(nodes[:, 0], nodes[:, 1], tris, lw=0.3, color="0.4", alpha=0.5)
        a2.set_title(f"{q[k - 1]:g} m³/s: depth error, {args.run} − {args.ref}\nred: too shallow or dry · blue: too deep · line: reference wet edge",
                     fontsize=11)
        a2.tick_params(labelleft=False)
    cb = fig.colorbar(im, ax=fig.axes[1:3], orientation="horizontal", shrink=0.6, aspect=40)
    cb.set_label("depth error (m), clipped at ±0.5")

    marks = [(s0, "lip") for s0 in lip_s] + [(sv, "sill") for sv, *_ in b5dem.channel_sills()]
    top = np.nanmax(P[args.ref, hi_k]) + 0.3
    for col, k in ((0, lo_k), (1, hi_k)):
        a = fig.add_subplot(gs[1, col]) if col == 0 else fig.add_subplot(gs[1, col], sharey=fig.axes[-1])
        a.fill_between(s_, zl, np.nanmin(zl) - 1, color="#c8b89a", lw=0)
        a.plot(s_, zl, color="#8c6d46", lw=1, label="bed (lowest in section)")
        a.plot(s_, P[args.ref, k], color="k", lw=2, label=f"reference ({args.ref})")
        if args.base:
            a.plot(s_, P[args.base, k], color="#e377c2", lw=1.5, ls="--", label=args.base)
        a.plot(s_, P[args.run, k], color="#1f77b4", lw=2, label=args.run)
        for sv, lab in marks:
            a.axvline(sv, color="0.6", lw=0.6, ls=":"); a.text(sv + 2, top - 0.35, lab, ha="left", fontsize=8, color="0.4")
        a.set_ylim(np.nanmin(zl) - 0.2, top); a.set_xlim(0, s_[-1]); a.grid(alpha=0.25)
        a.set_xlabel("distance down the creek (m)")
        a.set_title(f"{q[k - 1]:g} m³/s: water level along the creek\n(median over each 10 m section)", fontsize=11)
        if col == 0:
            a.set_ylabel("level (m)"); a.legend(fontsize=9, loc="upper right")
        else:
            a.tick_params(labelleft=False)

    a = fig.add_subplot(gs[1, 2]); a.axis("off")
    pair = lambda r, key, f: " / ".join(f(S[r, k][key]) for k in (lo_k, hi_k))
    cm = lambda v: f"{100 * v:+.0f}" if np.isfinite(v) else "–"
    spec = [("level 10 m above the lip (cm)", "lip", cm), ("profile rms (cm)", "rms", lambda v: f"{100 * v:.1f}"),
            ("median, near thalweg (cm)", "med", cm), ("90% |error| (cm)", "a90", lambda v: f"{100 * v:.0f}"),
            ("water / reference", "water", lambda v: f"{v:.2f}"), ("ref-wet ground dry", "dry", lambda v: f"{100 * v:.0f}%")]
    cols = ([args.base] if args.base else []) + [args.run]
    rows = [[""] + cols] + [[lab] + [pair(r, key, f) for r in cols] for lab, key, f in spec]
    w = 0.4 if args.base else 0.5
    tb = a.table(cellText=rows, loc="center", cellLoc="left", colWidths=[w] + [(1 - w) / len(cols)] * len(cols))
    tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 1.7)
    for j in range(len(cols) + 1):
        tb[0, j].set_text_props(weight="bold")
    a.set_title(f"scores at {q[lo_k - 1]:g} / {q[hi_k - 1]:g} m³/s", fontsize=11)
    fig.suptitle(f"Branch 5 on the real ground: {args.run} against {args.ref}", fontsize=14)
    out = Path(args.out) if args.out else OUT / f"figure_{args.run}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
