"""One stream cell's edge fluxes by hand, from a state saved by steep_valley.py --state --mode legacy.

    python steep_handcheck.py results_steep/hand_subfall/state_1.npz [--y 300] [--xc 60]

For the thalweg cell nearest y and each of its edges: the levels on the two sides, the edge's lowest bed, the mass
flux the kernel stored, and the same flux rebuilt here from core_compute_fluxes_subgrid's formulas, split into
  left    the cell's own side: sum over the subfaces of u_j h_j, weight s_max / (s_max - s_min)
  right   the neighbour's side, weight -s_min / (s_max - s_min)
  level   the level-difference term, s_max s_min (w_R - w_L) / (s_max - s_min)
and what the cell's own momentum would send through the edge were the depth at the edge the cell's mean depth.
"""
import argparse

import numpy as np

G, H_DRY = 9.8, 1.0e-6


def edge_flux(D, k, i, low_froude=1):
    nb, ne = int(D["neighbours"][k, i]), int(D["neighbour_edges"][k, i])
    n1, n2 = D["normals"][k, 2 * i:2 * i + 2]
    nsub = D["edge_z"].shape[1]
    dl = D["edgelengths"][k, i] / nsub
    z, invn = D["edge_z"][3 * k + i], D["edge_invn"][3 * k + i]
    wl, hle = D["stage_edge"][k, i], D["height_edge"][k, i]
    ql = np.array([D["xmom_edge"][k, i], D["ymom_edge"][k, i]]) * (hle >= H_DRY)
    if nb < 0:
        return None
    wr, hre = D["stage_edge"][nb, ne], D["height_edge"][nb, ne]
    qr = np.array([D["xmom_edge"][nb, ne], D["ymom_edge"][nb, ne]]) * (hre >= H_DRY)
    aL = D["neff"][k] / np.cbrt(hle * hle) if hle > 0 else 0.0
    aR = D["neff"][nb] / np.cbrt(hre * hre) if hre > 0 else 0.0
    out = dict(left=0.0, right=0.0, level=0.0, total=0.0, areaL=0.0, areaR=0.0, wet=0)
    for j in range(nsub):
        hL, hR = max(wl - z[j], 0.0), max(wr - z[j], 0.0)
        if hL == 0.0 and hR == 0.0:
            continue
        wL, wR = aL * np.cbrt(hL * hL) * invn[j], aR * np.cbrt(hR * hR) * invn[j]
        uL = (n1 * ql[0] + n2 * ql[1]) * wL / hle if hle > 0 else 0.0
        uR = (n1 * qr[0] + n2 * qr[1]) * wR / hre if hre > 0 else 0.0
        cL, cR = np.sqrt(G * hL), np.sqrt(G * hR)
        smax, smin = max(uL + cL, uR + cR, 0.0), min(uL - cL, uR - cR, 0.0)
        den = smax - smin
        if den < 1.0e-6:
            continue
        a, b, c = smax * uL * hL / den, -smin * uR * hR / den, smax * smin * (max(wr, z[j]) - max(wl, z[j])) / den
        out["left"] += a * dl; out["right"] += b * dl; out["level"] += c * dl; out["total"] += (a + b + c) * dl
        out["areaL"] += hL * dl; out["areaR"] += hR * dl; out["wet"] += 1
    out.update(nb=nb, wl=float(wl), wr=float(wr), zmin=float(z.min()), hle=float(hle), hre=float(hre), length=float(D["edgelengths"][k, i]),
               normal=(float(n1), float(n2)), qn=float(n1 * ql[0] + n2 * ql[1]), kernel=-float(D["slot_flux"][3 * k + i, 0]) if "slot_flux" in D else float("nan"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("--y", type=float, default=300.0)
    ap.add_argument("--xc", type=float, default=60.0)
    ap.add_argument("--cells", type=int, default=2)
    args = ap.parse_args()
    D = np.load(args.state)
    cen, tris, nodes = D["cen"], D["tris"], D["nodes"]
    v = nodes[tris]
    on = (v[:, :, 0].min(axis=1) < args.xc + 1e-3) & (v[:, :, 0].max(axis=1) > args.xc + 1e-3) & (D["level"] - D["bed"] > 1e-3)
    order = np.flatnonzero(on)[np.argsort(np.abs(cen[on, 1] - args.y))][:args.cells]
    tz = D["table_z"]
    for k in order:
        h = D["level"][k] - D["bed"][k]
        print(f"cell {k}: centroid {cen[k].round(2).tolist()}, corners {v[k].round(1).tolist()}")
        print(f"   level {D['level'][k]:.4f}, lowest storage bed {tz[k].min():.4f} (depth over it {D['level'][k] - tz[k].min():.4f}), mean depth {h:.4f}, "
              f"momentum ({D['xmom'][k]:+.4f}, {D['ymom'][k]:+.4f}), share of the table wet {(tz[k] < D['level'][k]).mean():.2f}")
        tot = 0.0
        for i in range(3):
            e = edge_flux(D, k, i)
            if e is None:
                print(f"   edge {i}: boundary")
                continue
            tot += e["total"]
            print(f"   edge {i} to cell {e['nb']} (normal {e['normal'][0]:+.2f}, {e['normal'][1]:+.2f}; {e['length']:.1f} m): level here {e['wl']:.4f}, there {e['wr']:.4f} (drop {e['wl'] - e['wr']:+.4f}); "
                  f"lowest edge bed {e['zmin']:.4f}; depth over it here {e['wl'] - e['zmin']:.4f}, there {e['wr'] - e['zmin']:.4f}")
            print(f"        flow area at the edge, this side {e['areaL']:.3f} m2, the other side {e['areaR']:.3f} m2; the cell's mean depth x edge length {e['hle'] * e['length']:.3f} m2")
            print(f"        outflow m3/s: kernel {e['kernel']:+.4f}; by hand {e['total']:+.4f} = this side {e['left']:+.4f} + other side {e['right']:+.4f} + level term {e['level']:+.4f}; "
                  f"cell momentum x edge length {e['qn'] * e['length']:+.4f}")
        print(f"   sum of the three edges by hand {tot:+.5f} m3/s (0 in a steady state)")


if __name__ == "__main__":
    main()
