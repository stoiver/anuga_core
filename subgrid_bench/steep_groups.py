"""One tidy table of every steep_valley.py run: dimensionless groups and dimensionless errors, a row a run and step.

    python steep_groups.py [--out results_steep/groups.csv]

Each coarse run is set against the fine standard run with the same valley and forcing (floor, side, s0, manning, q,
rain, hold, tailwater). Groups: fall across a cell over the reference depth (with the cell's length taken along the
thalweg, measured: reach length / thalweg cells in the reach), cell width over floor width, mesh angle, where the
thalweg lies in the cells, side slope, the reference's Froude number, the share of the discharge that is rain.
Errors: level error over depth, volume-depth error over depth, discharge at the reference depth over the discharge,
half-change times over the reference's, volume over the reference's.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import steep_compare as C

HERE = Path(__file__).resolve().parent
KEYS = ("floor", "side", "s0", "manning", "q", "rain", "hold", "tailwater")
G = 9.8


def get(S, k):
    return S["args"].get(k, C.DEFAULTS.get(k))


def kind(a):
    """The cell representation, from the run's arguments."""
    s = a["solver"]
    if s == "std":
        return "standard" + ("_first_order" if a.get("order", 2) == 1 else "")
    if s == "planar":
        k = "planar_stream_plane" if a.get("plane", "fit") == "stream" else "planar_fit"
        return k + (f"_ditch{a['ditch_slope']}" if a.get("ditch_slope") else "") + ("" if a.get("var_tilt", True) else "_plain")
    k = "one_level"
    if s == "subfall":
        k = "stream_fall" if a.get("fall_route_v", False) else "stream_fall_flat_routing"       # before 2026-12-09 10:30 the floor's middle kept its fall
        if a.get("fall_floor") is not None:
            k += "_all_floor"
        if a.get("fall_pool"):
            k += "_pool_rule"
        if a.get("fall_exit"):
            k += f"_exit{a['fall_exit']:g}"
    return k + ("_stream_frame" if a.get("stream_frame") else "") + ("_weight" if a.get("frame_weight") else "") + ("_p1" if a.get("p1") else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=HERE / "results_steep")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.root / "groups.csv"
    runs = {}
    for d in sorted(args.root.iterdir()):
        if (d / "summary.json").exists() and (d / "series.npz").exists():
            S = json.loads((d / "summary.json").read_text())
            if S["args"].get("still") is None and len(S["steady"]):
                runs[d.name] = S
    refs = {n: S for n, S in runs.items() if S["args"]["solver"] == "std" and S["args"]["mesh"] == "fine" and S["args"].get("fine_area", 0.5) == 0.5}
    rows = []
    for name, S in runs.items():
        if name in refs or S["args"]["mesh"] == "fine" or get(S, "tailwater") != -2.0:
            continue                                     # the tailwater runs have no sound reference (it sloshes)
        ref = [n for n, R in refs.items() if all(get(R, k) == get(S, k) for k in KEYS)]
        if not ref:
            continue
        Sr = refs[ref[0]]
        X, R = C.score(S, np.load(args.root / name / "series.npz")), C.score(Sr, np.load(args.root / ref[0] / "series.npz"))
        if len(X) != len(R):
            continue
        D = np.load(args.root / name / "series.npz")
        a = S["args"]
        py, pc = D["py"], D["cell_of_point"]
        m = (py > C.REACH[0]) & (py < C.REACH[1])
        length = (C.REACH[1] - C.REACH[0]) / len(np.unique(pc[m]))            # the thalweg's length in a cell, mean
        mesh = a["mesh"]
        angle = 0.0 if mesh == "rows" else (float(mesh[4:]) if mesh.startswith("tilt") else float("nan"))
        dx = a["dx"] or 2.0 * a["row"]
        on_nodes = bool(mesh == "rows" and abs(((a["xc"] / (0.5 * dx)) + 0.5) % 1.0 - 0.5) < 1.0e-6)
        hs, qq = np.array([x["heq"] for x in X]), np.array([x["qtot"] for x in X])
        for k, (x, r) in enumerate(zip(X, R)):
            h = r["depth"]
            area = a["floor"] * r["heq"] + r["heq"] ** 2 / a["side"]
            top = a["floor"] + 2.0 * r["heq"] / a["side"]
            qmid = S["q"][k] + S["rain"][k] / 3.6e6 * 72000.0 * 0.5               # the discharge at mid valley
            froude = qmid / area / np.sqrt(G * area / top)
            conv = float("nan")
            if not any(S["rain"]) and len(X) > 1 and (hs > 0).all() and np.all(np.diff(hs) > 0):
                i = int(np.clip(np.searchsorted(hs, r["heq"]) - 1, 0, len(hs) - 2))
                p = np.log(qq[i + 1] / qq[i]) / np.log(hs[i + 1] / hs[i])
                conv = float(qq[i] * (r["heq"] / hs[i]) ** p / r["qtot"])
            e = x["surf"] - r["surf"]
            rows.append(dict(
                run=name, reference=ref[0], kind=kind(a), mesh=mesh, step=k + 1, cells=S["mesh"]["cells"], steady_out_over_in=round(x["steady"], 4),
                q_inflow=S["q"][k], rain_mm_h=S["rain"][k], s0=a["s0"], side_slope=a["side"], floor=a["floor"], manning=a["manning"], row=a["row"],
                ref_depth=round(h, 4), exact_depth=round(r["normal"], 4),
                # groups
                fall_over_depth=round(a["s0"] * length / h, 4), fall_row_over_depth=round(a["s0"] * a["row"] / h, 4), thalweg_length_in_cell=round(length, 2),
                cell_width_over_floor=round(S["mesh"]["thalweg_cell_width_mean"] / a["floor"], 3), mesh_angle_deg=angle, thalweg_on_nodes=int(on_nodes),
                froude_ref=round(float(froude), 3), rain_share_of_discharge=round(1.0 - S["q"][k] / x["qtot"], 3) if x["qtot"] else float("nan"),
                depth_over_floor=round(h / a["floor"], 4),
                wet_width_over_cell_width=round(top / S["mesh"]["thalweg_cell_width_mean"], 3), inflow_wide=int(bool(a.get("inflow_wide", False))),
                # errors
                level_err_over_depth=round(float(e.mean()) / h, 4), level_rms_over_depth=round(float(np.sqrt((e ** 2).mean())) / h, 4),
                vol_depth_err_over_depth=round((x["heq"] - r["heq"]) / r["heq"], 4), volume_over_ref=round(x["volume"] / r["volume"], 4),
                q_at_ref_depth_over_q=round(conv, 4), t_mid_over_ref=round(x["t_mid"] / r["t_mid"], 4), t_foot_over_ref=round(x["t_foot"] / r["t_foot"], 4),
                thalweg_dry_share=round(x["dry"], 3), level_err_m=round(float(e.mean()), 4)))
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} rows from {len({r['run'] for r in rows})} runs -> {out}")
    # how far one group explains the level error, kind by kind (inflow steps, steady, thalweg not on the nodes kept apart)
    print("level error over depth against fall over depth, least squares through the origin, steady inflow steps:")
    for kd in sorted({r["kind"] for r in rows}):
        for nodes in (0, 1, None):
            sel = [r for r in rows if r["kind"] == kd and r["rain_mm_h"] == 0 and abs(r["steady_out_over_in"] - 1) < 0.01
                   and ((r["mesh"] != "rows") if nodes is None else (r["mesh"] == "rows" and r["thalweg_on_nodes"] == nodes))]
            if len(sel) < 3:
                continue
            x, y = np.array([r["fall_over_depth"] for r in sel]), np.array([r["level_err_over_depth"] for r in sel])
            c = float((x * y).sum() / (x * x).sum())
            res = y - c * x
            label = {0: "rows, thalweg mid-cell", 1: "rows, thalweg on nodes", None: "45 degrees and free"}[nodes]
            print(f"  {kd:34s} {label:24s} n {len(sel):3d}  slope {c:+.3f}  rms of the residual {np.sqrt((res ** 2).mean()):.3f}  (rms of the error itself {np.sqrt((y ** 2).mean()):.3f}); fall/depth {x.min():.2f} to {x.max():.2f}")


if __name__ == "__main__":
    sys.exit(main())
