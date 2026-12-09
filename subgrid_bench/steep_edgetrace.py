"""Edge-by-edge trace of floor cells of the wide-floor steep valley, from states saved by steep_valley.py --state.

    python steep_edgetrace.py RUN STEP [--cells K K ...] [--ncells 2] [--y 300] [--ref wide_ref]

For each traced cell (a side cell of the floor: no corner on the thalweg, none on the valley sides) and each edge:
the edge beds the kernel uses, the levels and depths on the two sides, the mass and momentum fluxes rebuilt from
core_compute_fluxes_subgrid's formulas (checked against the kernel's stored slot fluxes), and what uniform flow at the
reference's depth sends through the same edge. Then the cell's momentum balance down the valley, each term over the
weight of the reference's water on the slope (g h_ref S0 A), so uniform flow reads  gravity +1, friction -1, rest 0.
Then the same balance averaged over every floor side cell in the reach.

Terms (down the valley, per cell):
  adv      net advective momentum flux in over the edges (kernel F1, F2)
  press    -sum_e n_e (P_e - B_e): pressure on the real edge beds less the still-level force (gravity and the
           surface slope together)
  fric     Manning with the cell's n_eff and mean depth
"""
import argparse
import json
from pathlib import Path

import numpy as np

G, H_DRY, EPS = 9.8, 1.0e-6, 1.0e-6
R = Path(__file__).resolve().parent / "results_steep"


def edge(D, k, i):
    """the kernel's sums for slot (k, i), by hand, in pieces"""
    nb, ne = int(D["neighbours"][k, i]), int(D["neighbour_edges"][k, i])
    n1, n2 = D["normals"][k, 2 * i:2 * i + 2]
    nsub = D["edge_z"].shape[1]
    L = D["edgelengths"][k, i]
    dl = L / nsub
    z, invn = D["edge_z"][3 * k + i], D["edge_invn"][3 * k + i]
    wl, hle = D["stage_edge"][k, i], D["height_edge"][k, i]
    ql = np.array([D["xmom_edge"][k, i], D["ymom_edge"][k, i]]) * (hle >= H_DRY)
    wr, hre = D["stage_edge"][nb, ne], D["height_edge"][nb, ne]
    qr = np.array([D["xmom_edge"][nb, ne], D["ymom_edge"][nb, ne]]) * (hre >= H_DRY)
    aL = D["neff"][k] / np.cbrt(hle * hle) if hle > 0 else 0.0
    aR = D["neff"][nb] / np.cbrt(hre * hre) if hre > 0 else 0.0
    etac = D["level"][k]
    o = dict(mL=0.0, mR=0.0, mJ=0.0, f1=np.zeros(3), f2=np.zeros(3), P=0.0, B=0.0, aL=0.0, aR=0.0, aC=0.0)
    for j in range(nsub):
        hc = max(etac - z[j], 0.0)
        o["B"] += 0.5 * G * hc * hc * dl
        o["aC"] += hc * dl
        hL, hR = max(wl - z[j], 0.0), max(wr - z[j], 0.0)
        if hL == 0.0 and hR == 0.0:
            continue
        wL, wR = aL * np.cbrt(hL * hL) * invn[j], aR * np.cbrt(hR * hR) * invn[j]
        rl = np.array([n1 * ql[0] + n2 * ql[1], -n2 * ql[0] + n1 * ql[1]]) * wL
        rr = np.array([n1 * qr[0] + n2 * qr[1], -n2 * qr[0] + n1 * qr[1]]) * wR
        uL, vL = (rl / hle if hle > 0 else np.zeros(2))
        uR, vR = (rr / hre if hre > 0 else np.zeros(2))
        uhL, vhL, uhR, vhR = hL * uL, hL * vL, hR * uR, hR * vR
        cL, cR = np.sqrt(G * hL), np.sqrt(G * hR)
        fr = np.sqrt(max(0.001, min(1.0, (uR * uR + uL * uL + vR * vR + vL * vL) / (cL * cL + cR * cR + 1.0e-10))))
        smax, smin = max(uL + cL, uR + cR, 0.0), min(uL - cL, uR - cR, 0.0)
        den = smax - smin
        o["aL"] += hL * dl
        o["aR"] += hR * dl
        if den < EPS:
            o["P"] += 0.25 * G * (hL * hL + hR * hR) * dl
            continue
        o["mL"] += smax * uL * hL / den * dl
        o["mR"] += -smin * uR * hR / den * dl
        o["mJ"] += smax * smin * (max(wr, z[j]) - max(wl, z[j])) / den * dl
        o["f1"] += np.array([smax * uL * uhL, -smin * uR * uhR, fr * smax * smin * (uhR - uhL)]) / den * dl
        f0 = (smax * uL * hL - smin * uR * hR + smax * smin * (max(wr, z[j]) - max(wl, z[j]))) / den
        o["f2"] += np.array([f0 * vL if f0 > 0 else 0.0, f0 * vR if f0 <= 0 else 0.0, 0.0]) * dl     # tangential upwind (low_froude bit 4), as steep_valley.py sets
        o["P"] += 0.5 * G * (smax * hL * hL - smin * hR * hR) / den * dl
    # outward fluxes; the kernel's slot flux is the inflow
    o["mass"] = o["mL"] + o["mR"] + o["mJ"]
    o["fx"] = n1 * o["f1"] - n2 * o["f2"]           # three pieces: own side, other side, jump
    o["fy"] = n2 * o["f1"] + n1 * o["f2"]
    o.update(nb=nb, n=(float(n1), float(n2)), L=float(L), z=z, wl=float(wl), wr=float(wr), hle=float(hle), hre=float(hre), etac=float(etac),
             kern=-D["slot_flux"][3 * k + i] / max(D["phi"][k] if D["slot_flux"][3 * k + i, 0] < 0 else D["phi"][nb], 1e-300) if "slot_flux" in D else np.full(3, np.nan))
    return o


def uniform(D, k, i, href_x, s0, n_man, xc, nq=32):
    """uniform flow at the reference's depth through edge i of cell k (outward): mass, momentum down the valley, level and depth along the edge"""
    v = D["nodes"][D["tris"][k]]
    a, b = v[(i + 1) % 3], v[(i + 2) % 3]
    t = (np.arange(nq) + 0.5) / nq
    p = a[None, :] + t[:, None] * (b - a)[None, :]
    h = href_x(p[:, 0] - xc)
    q = h ** (5.0 / 3.0) * np.sqrt(s0) / n_man                  # down the valley (-y)
    n2 = D["normals"][k, 2 * i + 1]
    dl = D["edgelengths"][k, i] / nq
    mass = float((-q * n2).sum() * dl)
    return dict(mass=mass, momd=float((-q * n2 * q / np.maximum(h, 1e-12)).sum() * dl), h=float(h.mean()), level=float((s0 * p[:, 1] + h).mean()), bed=float((s0 * p[:, 1]).mean()),
                pres=float((0.5 * G * h * h).sum() * dl))


def balance(D, k):
    """the cell's momentum balance down the valley (m4/s2): adv, press, fric; and the pieces"""
    es = [edge(D, k, i) for i in range(3)]
    A = D["area"][k]
    adv = sum(e["fy"].sum() for e in es)
    press = sum(e["n"][1] * (e["P"] - e["B"]) for e in es)      # -(-n_y (P - B)) : force down the valley
    h = D["level"][k] - D["bed"][k]
    q = np.array([D["xmom"][k], D["ymom"][k]])
    fric = -G * D["friction"][k] ** 2 * np.hypot(*q) * (-q[1]) / h ** (7.0 / 3.0) * A if h > 1e-5 else 0.0
    if "wedge" in D:                                            # edge_frame.py's weight of the wedge, counted with the pressure and bed term
        press += -D["wedge"][k, 1] * A
    return es, dict(adv=adv, press=press, fric=fric, h=h, q=q, A=A)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("step", type=int)
    ap.add_argument("--cells", type=int, nargs="*", default=None)
    ap.add_argument("--ncells", type=int, default=2)
    ap.add_argument("--y", type=float, default=300.0)
    ap.add_argument("--ref", default="wide_ref")
    ap.add_argument("--thalweg", action="store_true", help="the cells the thalweg crosses, any valley: Froude number, the shares of the outflow, depths at the outflow edges (no reference)")
    ap.add_argument("--quiet", action="store_true", help="only the average over the floor cells")
    args = ap.parse_args()
    D = dict(np.load(R / args.run / f"state_{args.step}.npz"))
    S = json.loads((R / args.run / "summary.json").read_text())["args"]
    s0, nm, xc, fl = S["s0"], S["manning"], S["xc"], S["floor"]
    if args.thalweg:
        v = D["nodes"][D["tris"]]
        on = (v[:, :, 0].min(axis=1) < xc - 1e-3) & (v[:, :, 0].max(axis=1) > xc + 1e-3) & (v[:, :, 1].min(axis=1) > 100) & (v[:, :, 1].max(axis=1) < 500)
        rows = []
        for k in np.flatnonzero(on):
            es, b = balance(D, k)
            out = [e for e in es if e["mass"] > 0]
            qout = sum(e["mass"] for e in out)
            if qout <= 0.0 or b["h"] <= 1.0e-5:
                continue
            deep = D["level"][k] - D["table_z"][k].min()
            sp = np.hypot(*b["q"]) / b["h"]
            rows.append([sp / np.sqrt(G * deep), sum(e["mJ"] for e in out) / qout, sum(e["mL"] for e in out) / qout, sum(e["mR"] for e in out) / qout,
                         sum((e["wl"] - e["wr"]) * e["mass"] for e in out) / qout, deep, sum((e["wl"] - e["z"].min()) * e["mass"] for e in out) / qout,
                         sum(e["n"][1] * (e["P"] - e["B"]) for e in es) / (G * b["h"] * s0 * b["A"]), (D["friction"][k] * sp / b["h"] ** (2 / 3)) ** 2 / s0])
        m = np.array(rows).mean(axis=0)
        print(f"{args.run} step {args.step}: {len(rows)} thalweg cells: Froude number (on the deepest depth) {m[0]:.2f}; outflow: level-jump share {m[1]:.2f}, own side {m[2]:.2f}, other side {m[3]:.2f}; "
              f"level drop across the outflow edges {m[4]:.3f} m; deepest depth in the cell {m[5]:.3f}, over the lowest bed of the outflow edges {m[6]:.3f}; "
              f"pressure and bed / own weight {m[7]:.2f}; friction slope / S0 {m[8]:.2f}")
        return
    Dr = np.load(R / args.ref / "series.npz")
    xs = Dr["xsec_x"]
    relbed = S["side"] * np.maximum(np.abs(xs) - 0.5 * fl, 0.0)
    hx = np.where(np.isfinite(Dr["xsec_level"][args.step - 1]), Dr["xsec_level"][args.step - 1] - relbed, 0.0)
    href_x = lambda dx: np.interp(dx, xs, hx)
    href = float(href_x(np.array([10.0]))[0])
    v = D["nodes"][D["tris"]]
    dx = np.abs(v[:, :, 0] - xc)
    side = (dx.min(axis=1) > 1.0) & (dx.max(axis=1) < 0.5 * fl - 0.01) & (v[:, :, 1].min(axis=1) > 100) & (v[:, :, 1].max(axis=1) < 500)
    cells = args.cells if args.cells else list(np.flatnonzero(side)[np.argsort(np.abs(D["cen"][side, 1] - args.y))][:args.ncells])
    print(f"{args.run} step {args.step}: reference depth on the floor {href:.3f} m, unit discharge {href ** (5 / 3) * np.sqrt(s0) / nm:.4f} m2/s; fall_exit {S.get('fall_exit', 0)}; {int(side.sum())} floor side cells in the reach")
    for k in ([] if args.quiet else cells):
        es, b = balance(D, k)
        W = G * href * s0 * b["A"]
        ymin = v[k][:, 1].min()
        tz = D["table_z"][k]
        print(f"\ncell {k}: centroid ({D['cen'][k][0]:.1f}, {D['cen'][k][1]:.1f}), corners {v[k].round(1).tolist()}, area {b['A']:.1f} m2")
        print(f"   level {D['level'][k]:.4f}; real floor at the lowest corner {s0 * ymin:.4f}, at the centroid {s0 * D['cen'][k][1]:.4f}; storage beds {tz.min():.4f} to {tz.max():.4f}; mean depth {b['h']:.4f} "
              f"(reference {href:.4f}); level less the reference's surface at the centroid {D['level'][k] - s0 * D['cen'][k][1] - href:+.4f}")
        qref = href ** (5 / 3) * np.sqrt(s0) / nm
        print(f"   momentum ({b['q'][0]:+.4f}, {b['q'][1]:+.4f}) m2/s (reference (0, {-qref:.4f})); speed {np.hypot(*b['q']) / b['h']:.3f} m/s (reference {qref / href:.3f}); n_eff {D['friction'][k]:.4f} (n {nm}); "
              f"friction slope {(D['friction'][k] * np.hypot(*b['q']) / b['h'] ** (5 / 3)) ** 2:.4f} (S0 {s0})")
        for i, e in enumerate(es):
            u = uniform(D, k, i, href_x, s0, nm, xc)
            print(f"   edge {i} to cell {e['nb']}: normal ({e['n'][0]:+.2f}, {e['n'][1]:+.2f}), {e['L']:.1f} m; edge beds {e['z'].min():.3f} / {e['z'].mean():.3f} / {e['z'].max():.3f} (real floor along it, mean {u['bed']:.3f})")
            print(f"        levels: this side {e['wl']:.4f}, other side {e['wr']:.4f}, reference {u['level']:.4f}; mean depth over the edge beds: this side {e['aL'] / e['L']:.4f}, other side {e['aR'] / e['L']:.4f}, "
                  f"cell level {e['aC'] / e['L']:.4f}, reference {u['h']:.4f}; depth used for speed: this side {e['hle']:.4f}, other {e['hre']:.4f}")
            print(f"        mass out m3/s: {e['mass']:+.4f} = own side {e['mL']:+.4f} + other side {e['mR']:+.4f} + level jump {e['mJ']:+.4f}  (kernel {e['kern'][0]:+.4f}; uniform flow {u['mass']:+.4f})")
            print(f"        momentum down the valley out, m4/s2: {-e['fy'].sum():+.4f} = own {-e['fy'][0]:+.4f} + other {-e['fy'][1]:+.4f} + jump {-e['fy'][2]:+.4f}  (kernel {-e['kern'][2]:+.4f}; uniform flow {u['momd']:+.4f})")
            print(f"        pressure on the edge P {e['P']:.4f}, still-level force B {e['B']:.4f}, uniform flow {u['pres']:.4f}; force on the cell down the valley from P - B: {e['n'][1] * (e['P'] - e['B']):+.4f} "
                  f"({e['n'][1] * (e['P'] - e['B']) / W:+.3f} of the reference weight)")
        print(f"   balance down the valley over g h_ref S0 A = {W:.3f}: advection {b['adv'] / W:+.3f}, pressure and bed {b['press'] / W:+.3f}, friction {b['fric'] / W:+.3f}, "
              f"sum {(b['adv'] + b['press'] + b['fric']) / W:+.3f}   (uniform flow: 0, +1, -1)")
        print(f"   mass: sum of the edges {sum(e['mass'] for e in es):+.5f} m3/s; kernel's stored pressure sum {-D['cell_pres'][k, 1]:+.4f} against by hand {b['press']:+.4f}")
    # every floor side cell
    rows = []
    for k in np.flatnonzero(side):
        es, b = balance(D, k)
        W = G * href * s0 * b["A"]
        ymin = v[k][:, 1].min()
        out = [e for e in es if e["mass"] > 0]
        qout = sum(e["mass"] for e in out)
        jump = sum(e["mJ"] for e in out) / qout
        own = sum(e["mL"] for e in out) / qout
        # width the cell presents to the flow, and the discharge uniform flow would pass through its outflow edges
        quni = sum(uniform(D, k, i, href_x, s0, nm, xc)["mass"] for i, e in enumerate(es) if e["mass"] > 0)
        aown = sum(e["aL"] for e in out)
        auni = sum(uniform(D, k, i, href_x, s0, nm, xc)["h"] * e["L"] for i, e in enumerate(es) if e["mass"] > 0)
        rows.append([b["adv"] / W, b["press"] / W, b["fric"] / W, b["h"] / href, np.hypot(*b["q"]) / (href ** (5 / 3) * np.sqrt(s0) / nm), qout / quni, jump, own, aown / auni,
                     D["level"][k] - s0 * D["cen"][k][1] - href, (D["friction"][k] * np.hypot(*b["q"]) / b["h"] ** (5 / 3)) ** 2 / s0,
                     np.abs([e["mass"] - e["kern"][0] for e in es]).max() / max(qout, 1e-12),
                     np.hypot(*b["q"]) / b["h"] / np.sqrt(G * b["h"]), sum((e["wl"] - e["wr"]) * e["mass"] for e in out) / qout,
                     sum(e["n"][1] * (e["P"] - e["B"]) for e in es) / (G * b["h"] * s0 * b["A"]), b["A"]])
    a = np.array(rows)
    m, sd = a.mean(axis=0), a.std(axis=0)
    print(f"\nall {len(a)} floor side cells, mean (spread): balance over the reference weight: advection {m[0]:+.3f} ({sd[0]:.3f}), pressure and bed {m[1]:+.3f} ({sd[1]:.3f}), friction {m[2]:+.3f} ({sd[2]:.3f})")
    print(f"   mean depth / reference {m[3]:.3f} ({sd[3]:.3f}); |momentum| / reference unit discharge {m[4]:.3f} ({sd[4]:.3f}); friction slope / S0 {m[10]:.3f} ({sd[10]:.3f}); "
          f"level less the reference surface at the centroid {m[9]:+.3f} ({sd[9]:.3f})")
    print(f"   outflow edges: discharge / uniform flow through the same edges {m[5]:.3f} ({sd[5]:.3f}); share of it from the level-jump term {m[6]:.3f} ({sd[6]:.3f}), from the cell's own side {m[7]:.3f} ({sd[7]:.3f}); "
          f"own-side flow area / uniform flow's {m[8]:.3f} ({sd[8]:.3f})")
    drop = m[13]
    hbar = m[3] * href
    fr = m[12]
    print(f"   Froude number of the cells {fr:.2f}; level drop across the outflow edges {drop:.3f} m = {drop / hbar:.2f} of the cells' depth; "
          f"estimate of the jump share, (1 - Fr^2) / (2 Fr) x drop / depth x (flow area both sides wet): {(1 - fr * fr) / (2 * fr) * drop / hbar:.2f}; "
          f"pressure and bed over the cells' OWN weight g h S0 A {m[14]:.3f} ({sd[14]:.3f}); mean cell area {m[15]:.0f} m2")
    print(f"   by hand against the kernel's stored mass flux: largest difference / outflow, mean over cells {m[11]:.4f}")


if __name__ == "__main__":
    main()
