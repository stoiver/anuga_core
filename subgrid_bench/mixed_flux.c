// Experimental edge flux for mixed cells (#508): standard second-order cells and subgrid cells in one mesh.
// Bench only; built and loaded by mixed_cells.py. The production kernel is core_compute_fluxes_subgrid in
// anuga/shallow_water/gpu/core_kernels.c, and this one gives the same numbers when every cell is a first-order
// subgrid cell (mixed_cells.py --check).
//
// Each side of an edge brings, for every subface j of the edge,
//     its bed            z_j = row_z[j] + (stage_e - zeta_e)
//     its water level    stage_e
// row_z is the side's own table of subface beds, zeta_e its level at the edge in the frame of that table.
//   subgrid cell   row_z is the true bed along the edge and zeta_e = stage_e: the bed stays where it is
//   standard cell  row_z is the centroid bed and zeta_e = centroid stage + (edge depth - centroid depth), so
//                  z_j = edge stage - edge depth, the bed ANUGA's standard flux takes from its two edge values
// The two sides meet on the higher bed of each subface (hydrostatic reconstruction, as the standard flux does on
// the whole edge): h = max(stage_e - max(z_L, z_R), 0) on each side, then the central flux of that subface.
//
// Pressure and gravity. With pf_j the subface pressure flux, the cell gets
//     - sum_e n_e sum_j (pf_j - g h_j^2 / 2) dl   -   g V G
// h_j the cell's own subface depth after the reconstruction, V its volume and G the gradient of its water surface.
// A cell at rest has pf_j = g h_j^2 / 2 and G = 0. For a level surface (G = 0) between sides with the same beds
// this is the production kernel's P_e - B_e.
//
// tilt_w, tilt_z (3n): the rise of a side's water level and of its bed from one end of the edge to the other
// (vertex i+1 to i+2), about the values at the midpoint. A planar cell's level and plane are planes, not one value
// an edge; zero for the other kinds.
//
// cell_split (n, 2): how a cell's discharge is shared among the subfaces of its edges, for its part along
// cell_dir and its part across it. Negative: by conveyance (h^(2/3) / n, the production rule: right along a
// channel). Otherwise the fixed factor given: 1 for the direction across ditches, where every subface carries the
// cell's discharge per metre.
//
// cell_omega (n): the weight of the fixed factor in the part across cell_dir, the rest by conveyance: the share is
// (1 - omega) (by conveyance) + omega (fixed factor). 1: the fixed factor alone, as before. In still water the
// fixed factor hands a ditch's subface the cell's discharge per metre where the pressure acts on its whole depth,
// and a pond over ditches is then linearly unstable (lake_rest.py); mixed_cells.py sets omega from the friction
// slope of the discharge across, which is second order in the discharge.
//
// cell_dir (n, 2): the unit vector along the cell's ditches; (1, 0) makes the two parts the x and y discharge.
//
// cell_dref (n): a cell's depth above its plane (0 for the kinds without one), for the fixed shares.
//
// row_w (3n, nsub): each subface's share of its edge's length, in the row's order (the neighbour's row is the same
// shares the other way). Equal shares, or breaks put where the bed steps (edge_rows_breaks), so that no subface
// lies half in a ditch; a share of zero is a subface not used.
//
// cell_pool (n): the level of a pool that stands in the cell beside its sheet (mixed_cells.Pool_tables): the cell's
// water level on a subface is the higher of the pool and its own level there. -1e30: none. edge_wall (3n): the
// boundary edges that are walls (they mirror the cell, pool and all). cell_lev (n): the level each cell's water
// would stand at as a pool alone. tail (n), out: the tailwater of each cell for its next step, the lowest over
// the subfaces of its edges that are not walls of
//     max(bed of the subface, cell_lev of the other side)   where the other side is wet on the subface,
//     the bed of the subface                                 where it is not (the cell falls free over it).
// (The other side's own surface on the subface in place of cell_lev lets a still pond settle with every pool
// low and a wedge of sheet on top of each: each cell is then its neighbours' tailwater. Its volume cannot.)
//
// thin_h (3n): the thin layer calculation of Stelling (2022, Computers & Fluids 247:105645, eqs 17 to 21) on cells
// with one level. Per edge slot, the cell's thin layer depth for that edge (its volume over its whole area; or the
// volume above the edge's lowest bed over the area, mixed_cells.py); negative: the cell takes no part. Where the
// lower of the two levels at an edge is at or below the lowest bed of the edge (the higher side falls free over
// it), the higher side's wet section A_H = sum of its subface depths is cut to min(A_H, A_T), A_T = thin layer
// depth times the edge's length: every subface depth of that side is scaled by A_T / A_H. thin_out (n, 2): the
// smallest such factor over the cell's edges (1: none cut) and the thin layer depth that went with it.
//
// row_flat marks the sides whose row is one value throughout (a standard cell): an edge between two of them is one
// subface, the whole edge.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include "gpu_device_helpers.h"

#define MIXED_H_DRY 1.0e-6

// diagnostics (0 in every run of record): 1 the fixed share without the (own / dref)^(5/3) bound; 2 without the
// cell depth / own depth factor; 4 the ditch subfaces (own depth more than twice dref) take the share by conveyance;
// 8 pool-and-sheet cells: the tailwater from the neighbours' own surfaces (the first rule tried)
int64_t mixed_debug = 0;
// a diagnostic: print to stderr every subface of cell mixed_probe_cell whose wave speed is over mixed_probe_speed
int64_t mixed_probe_cell = -1;
// the edge cap (mixed_cells.EDGE_CAP, 2026-12-04, off by default): the discharge a side sends through an edge,
// sum_j |q_j . n| (h_j / h) dl_j with q_j its discharge on subface j after the shares, is at most |q| area / inradius;
// the side's q_j on that edge are scaled down together where it is more. 3: counted only, the momentum form (below). With it a step at CFL c takes at most c of
// the cell's water and momentum through an edge, which the step limit assumes. 1: applied; 2: counted only.
// mixed_cap_out (3n, or NULL): the factor of each cell's own side at each of its edges (1: not bound).
int64_t mixed_edge_cap = 0;
double *mixed_cap_out = NULL;
double mixed_probe_speed = 1.0e300;

double mixed_fluxes(int64_t n, int64_t nsub, double g, double epsilon, int64_t low_froude,
                    const double *stage_ev, const double *zeta_ev, const double *height_ev,
                    const double *xmom_ev, const double *ymom_ev,
                    const double *stage_bv, const double *xmom_bv, const double *ymom_bv,
                    const int64_t *neighbours, const int64_t *neighbour_edges,
                    const double *normals, const double *edgelengths, const double *radii, const double *areas,
                    const double *row_z, const double *row_invn, const uint8_t *row_flat, const double *cell_neff,
                    const double *grad, const double *depth, const double *cell_split, const double *cell_dir,
                    const double *cell_omega, const double *tilt_w, const double *tilt_z, const double *cell_dref, const double *row_w,
                    const double *cell_pool, const uint8_t *edge_wall, const double *cell_lev, double *tail,
                    const double *thin_h, double *thin_out,
                    double *stage_eu, double *xmom_eu, double *ymom_eu, double *max_speed,
                    double *slot_flux, double *cell_pres, double *boundary_flux) {
    double local_timestep = 1.0e+100;
    double bsum = 0.0;

    #pragma omp parallel for reduction(min:local_timestep) reduction(+:bsum)
    for (int64_t k = 0; k < n; k++) {
        double ql[3], qr[3], qlj[3], qrj[3], ef[3];
        double speed_max_cell = 0.0;
        double seu = 0.0, xeu = 0.0, yeu = 0.0, xpr = 0.0, ypr = 0.0;
        double tmin = 1.0e30;
        double capmin = 1.0, capdepth = 0.0;

        for (int i = 0; i < 3; i++) {
            int64_t ki = 3 * k + i;
            ql[0] = stage_ev[ki];
            ql[1] = xmom_ev[ki];
            ql[2] = ymom_ev[ki];
            double hle = height_ev[ki];
            if (hle < MIXED_H_DRY) { ql[1] = 0.0; ql[2] = 0.0; }
            double shiftL = ql[0] - zeta_ev[ki];
            double n1 = normals[2 * ki];
            double n2 = normals[2 * ki + 1];

            int64_t neighbour = neighbours[ki];
            int is_boundary = (neighbour < 0);
            int64_t nm = ki;                 // the other side's slot; a boundary mirrors this side's beds
            double hre, shiftR = shiftL;
            if (is_boundary) {
                int64_t m = -neighbour - 1;
                qr[0] = stage_bv[m];
                qr[1] = xmom_bv[m];
                qr[2] = ymom_bv[m];
                hre = fmax(qr[0] - (ql[0] - hle), 0.0);
            } else {
                nm = 3 * neighbour + neighbour_edges[ki];
                qr[0] = stage_ev[nm];
                qr[1] = xmom_ev[nm];
                qr[2] = ymom_ev[nm];
                hre = height_ev[nm];
                shiftR = qr[0] - zeta_ev[nm];
            }
            if (hre < MIXED_H_DRY) { qr[1] = 0.0; qr[2] = 0.0; }

            double aL = (hle > 0.0) ? cell_neff[k] / cbrt(hle * hle) : 0.0;
            double aR = (!is_boundary && hre > 0.0) ? cell_neff[neighbour] / cbrt(hre * hre) : 0.0;
            qlj[0] = ql[0];
            qrj[0] = qr[0];
            const int64_t kr = is_boundary ? k : neighbour;
            const double sLx = cell_split[2 * k], sLy = cell_split[2 * k + 1];
            const double sRx = cell_split[2 * kr], sRy = cell_split[2 * kr + 1];
            const double dL = cell_dref[k], dR = cell_dref[kr];
            const double oL = cell_omega[k], oR = cell_omega[kr];
            const double eLx = cell_dir[2 * k], eLy = cell_dir[2 * k + 1];
            const double eRx = cell_dir[2 * kr], eRy = cell_dir[2 * kr + 1];
            const double aLq = ql[1] * eLx + ql[2] * eLy, tLq = ql[2] * eLx - ql[1] * eLy;    // along, across
            const double aRq = qr[1] * eRx + qr[2] * eRy, tRq = qr[2] * eRx - qr[1] * eRy;

            const double twL = tilt_w[ki], tzL = tilt_z[ki];
            const double twR = is_boundary ? 0.0 : tilt_w[nm], tzR = is_boundary ? 0.0 : tilt_z[nm];
            double F0 = 0.0, F1 = 0.0, F2 = 0.0, W = 0.0, smax = 0.0;
            const double poolL = cell_pool[k];
            const double poolR = is_boundary ? (edge_wall[ki] ? poolL : -1.0e30) : cell_pool[neighbour];
            const double levR = is_boundary ? qr[0] : cell_lev[neighbour];
            double emin = 1.0e30, sill = 1.0e30;        // sill: for mixed_debug 8 only
            const int64_t kn = ki * nsub;
            const int64_t nn = nm * nsub;
            const int64_t nj = (row_flat[ki] && row_flat[nm]) ? 1 : nsub;
            double pos = 0.0;
            double capL = 1.0, capR = 1.0;
            const double hTL = thin_h[ki], hTR = is_boundary ? -1.0 : thin_h[nm];
            if (hTL >= 0.0 || hTR >= 0.0) {
                // the thin layer: the lowest bed of the edge and each side's wet section (per metre of the edge)
                double zlow = 1.0e300, AL = 0.0, AR = 0.0, p2 = 0.0;
                for (int64_t j = 0; j < nj; j++) {
                    int64_t jr = is_boundary ? j : nsub - 1 - j;
                    const double wj = (nj == 1) ? 1.0 : row_w[kn + j];
                    double sl = p2 + 0.5 * wj - 0.5, sr = -sl;
                    p2 += wj;
                    if (wj <= 0.0) continue;
                    double zl = row_z[kn + j] + shiftL + tzL * sl;
                    double zr = is_boundary ? zl : row_z[nn + jr] + shiftR + tzR * sr;
                    double zh = fmax(zl, zr);
                    zlow = fmin(zlow, zh);
                    AL += fmax(ql[0] + twL * sl - zh, 0.0) * wj;
                    AR += fmax((is_boundary ? qr[0] + twL * sl : qr[0] + twR * sr) - zh, 0.0) * wj;
                }
                if (fmin(ql[0], qr[0]) <= zlow) {
                    if (ql[0] > qr[0]) { if (hTL >= 0.0 && AL > hTL) capL = hTL / AL; }
                    else if (qr[0] > ql[0]) { if (hTR >= 0.0 && AR > hTR) capR = hTR / AR; }
                }
                if (capL < capmin) { capmin = capL; capdepth = hTL; }
            }
            double capqL = 1.0, capqR = 1.0, DL = 0.0, DR = 0.0, EL = 0.0, ER = 0.0;
            for (int pass = mixed_edge_cap ? 0 : 1; pass < 2; pass++) {
            pos = 0.0;
            if (pass == 1 && mixed_edge_cap) {
                const double limL = hypot(ql[1], ql[2]) * areas[k] / radii[k] * ((mixed_edge_cap == 3) ? EL : 1.0);
                const double limR = hypot(qr[1], qr[2]) * areas[kr] / radii[kr] * ((mixed_edge_cap == 3) ? ER : 1.0);
                if (DL > limL) capqL = limL / DL;
                if (DR > limR) capqR = limR / DR;
                if (is_boundary) capqR = capqL;                      // a wall mirrors the cell
                if (mixed_cap_out) mixed_cap_out[ki] = capqL;
                if (mixed_edge_cap != 1) { capqL = 1.0; capqR = 1.0; }
            }
            for (int64_t j = 0; j < nj; j++) {
                int64_t jr = is_boundary ? j : nsub - 1 - j;          // the neighbour walks the edge the other way
                const double wj = (nj == 1) ? 1.0 : row_w[kn + j];   // the subface's share of the edge's length
                double sl = pos + 0.5 * wj - 0.5, sr = -sl;          // its middle, from the edge's midpoint
                pos += wj;
                if (wj <= 0.0) continue;
                const double dl = edgelengths[ki] * wj;
                double lvL = ql[0] + twL * sl;
                double lvR = is_boundary ? qr[0] + twL * sl : qr[0] + twR * sr;
                double zl = row_z[kn + j] + shiftL + tzL * sl;
                double zr = is_boundary ? zl : row_z[nn + jr] + shiftR + tzR * sr;
                double zh = fmax(zl, zr);
                lvL = fmax(lvL, poolL);
                lvR = fmax(lvR, poolR);
                double hL = capL * fmax(lvL - zh, 0.0);
                double hR = capR * fmax(lvR - zh, 0.0);
                // the cut side's level on the subface goes with its depth: the flux's level-difference term is
                // (wave speed) x (difference of the levels above the bed), and with the level left where it was the
                // cut changed the wave speed only (bare plane, 0.6 L/s/m: 1.97 mm against 1.13 without the cut)
                if (capL < 1.0) lvL = zh + hL;
                if (capR < 1.0) lvR = zh + hR;
                if (mixed_debug & 8) {
                    // the first rule tried: the other side's own surface at its lowest wet subface, the edge's lowest
                    // bed where it is wet nowhere
                    sill = fmin(sill, zh);
                    if (hR > MIXED_H_DRY) emin = fmin(emin, lvR);
                } else emin = fmin(emin, (hR > MIXED_H_DRY) ? fmax(zh, levR) : zh);
                qlj[0] = lvL;
                qrj[0] = lvR;
                if (hL == 0.0 && hR == 0.0) continue;
                double wL = aL * cbrt(hL * hL) * row_invn[kn + j];
                double wR = is_boundary ? wL : aR * cbrt(hR * hR) * row_invn[nn + jr];
                // the flux function carries a side's velocity q / (cell depth) to the subface, so its discharge
                // there is q hL / hle. A fixed share puts the side's own depth on the subface in place of the cell
                // depth: the discharge is then q hL / (own depth), q itself unless the other side's bed is higher,
                // as for a standard cell. Where the side's own depth on the subface is less than the cell's depth
                // above its plane (dref) the share falls as the conveyance does, (own / dref)^(5/3): shallow
                // subfaces beside deeper ones along an edge are in parallel. With no water above the plane the
                // share is by conveyance.
                double ownL = lvL - zl, ownR = lvR - zr;
                double uL = (ownL > MIXED_H_DRY) ? hle / ownL : 0.0;
                double uR = (ownR > MIXED_H_DRY) ? hre / ownR : 0.0;
                if (mixed_debug & 2) { uL = (ownL > MIXED_H_DRY) ? 1.0 : 0.0; uR = (ownR > MIXED_H_DRY) ? 1.0 : 0.0; }
                if (ownL < dL && !(mixed_debug & 1)) uL *= pow(fmax(ownL, 0.0) / dL, 5.0 / 3.0);
                if (ownR < dR && !(mixed_debug & 1)) uR *= pow(fmax(ownR, 0.0) / dR, 5.0 / 3.0);
                int cL = dL <= MIXED_H_DRY, cR = dR <= MIXED_H_DRY;
                if (mixed_debug & 4) { cL = cL || ownL > 2.0 * dL; cR = cR || ownR > 2.0 * dR; }
                const double qLa = aLq * ((sLx < 0.0 || cL) ? wL : sLx * uL), qLt = tLq * ((sLy < 0.0 || cL) ? wL : ((oL >= 1.0) ? sLy * uL : (1.0 - oL) * wL + oL * sLy * uL));
                const double qRa = aRq * ((sRx < 0.0 || cR) ? wR : sRx * uR), qRt = tRq * ((sRy < 0.0 || cR) ? wR : ((oR >= 1.0) ? sRy * uR : (1.0 - oR) * wR + oR * sRy * uR));
                qlj[1] = qLa * eLx - qLt * eLy;
                qlj[2] = qLa * eLy + qLt * eLx;
                qrj[1] = qRa * eRx - qRt * eRy;
                qrj[2] = qRa * eRy + qRt * eRx;
                if (pass == 0) {
                    if (mixed_edge_cap == 3) {
                        // counted only: the momentum the side's own flux takes through the edge, sum u_n^2 h dl,
                        // against |q| (area / inradius) x the edge's largest (|u_n| + sqrt(g h))
                        if (hle > 0.0) { const double un = fabs(n1 * qlj[1] + n2 * qlj[2]) / hle; DL += un * un * hL * dl; if (hL > 0.0) EL = fmax(EL, un + sqrt(g * hL)); }
                        if (hre > 0.0) { const double un = fabs(n1 * qrj[1] + n2 * qrj[2]) / hre; DR += un * un * hR * dl; if (hR > 0.0) ER = fmax(ER, un + sqrt(g * hR)); }
                        continue;
                    }
                    if (hle > 0.0) DL += fabs(n1 * qlj[1] + n2 * qlj[2]) * (hL / hle) * dl;        // through the edge: the normal part
                    if (hre > 0.0) DR += fabs(n1 * qrj[1] + n2 * qrj[2]) * (hR / hre) * dl;
                    continue;
                }
                qlj[1] *= capqL; qlj[2] *= capqL;
                qrj[1] *= capqR; qrj[2] *= capqR;
                double ms = 0.0, pf = 0.0;
                gpu_flux_function_central(qlj, qrj, hL, hR, hle, hre, n1, n2, epsilon, zh, g, ef, &ms, &pf, low_froude);
                F0 -= ef[0] * dl;
                F1 -= ef[1] * dl;
                F2 -= ef[2] * dl;
                W += (pf - 0.5 * g * hL * hL) * dl;
                smax = fmax(smax, ms);
                if (k == mixed_probe_cell && ms > mixed_probe_speed)
                    fprintf(stderr, "PROBE cell %ld edge %d nb %ld sub %ld w %.4f ms %.6g | L: lv %.9g zl %.9g own %.4g hL %.4g hle %.6g dref %.4g q (%.4g %.4g) share (%.3g %.3g) omega %.3g uL %.5g qlj (%.5g %.5g) tw %.4g tz %.4g cap %.3g | R: lv %.9g zr %.9g own %.4g hR %.4g hre %.6g dref %.4g q (%.4g %.4g) share (%.3g %.3g) omega %.3g uR %.5g qrj (%.5g %.5g) tw %.4g tz %.4g | zh %.9g cL %d cR %d neffL %.5g neffR %.5g invnL %.4g wL %.5g wR %.5g\n",
                            (long)k, i, (long)neighbour, (long)j, wj, ms, lvL, zl, ownL, hL, hle, dL, ql[1], ql[2], sLx, sLy, oL, uL, qlj[1], qlj[2], twL, tzL, capL,
                            lvR, zr, ownR, hR, hre, dR, qr[1], qr[2], sRx, sRy, oR, uR, qrj[1], qrj[2], twR, tzR, zh, cL, cR, cell_neff[k], cell_neff[kr], row_invn[kn + j], wL, wR);
                if (k == mixed_probe_cell && mixed_probe_speed < 0.0)       // every subface with its flux (this cell is L; ef leaves it)
                    fprintf(stderr, "PROBEF cell %ld edge %d nb %ld sub %ld dl %.9g n %.9g %.9g hL %.9g hR %.9g hle %.9g hre %.9g lvL %.9g lvR %.9g zh %.9g qlj %.9g %.9g qrj %.9g %.9g ef %.9g %.9g %.9g pf %.9g ms %.9g\n",
                            (long)k, i, (long)neighbour, (long)j, dl, n1, n2, hL, hR, hle, hre, lvL, lvR, zh, qlj[1], qlj[2], qrj[1], qrj[2], ef[0], ef[1], ef[2], pf, ms);
            }
            }
            double work = W;
            if (!(is_boundary && edge_wall[ki])) tmin = fmin(tmin, ((mixed_debug & 8) && emin > 1.0e29) ? sill : emin);

            seu += F0;
            xeu += F1 - n1 * work;
            yeu += F2 - n2 * work;
            xpr -= n1 * work;
            ypr -= n2 * work;
            slot_flux[3 * ki] = F0;
            slot_flux[3 * ki + 1] = F1;
            slot_flux[3 * ki + 2] = F2;
            speed_max_cell = fmax(speed_max_cell, smax);
            if (is_boundary) bsum += F0;
        }

        // gravity along the cell's own water surface
        double body = g * depth[k] * areas[k];
        xeu -= body * grad[2 * k];
        yeu -= body * grad[2 * k + 1];
        xpr -= body * grad[2 * k];
        ypr -= body * grad[2 * k + 1];

        if (speed_max_cell > epsilon) local_timestep = fmin(local_timestep, radii[k] / speed_max_cell);
        max_speed[k] = speed_max_cell;
        tail[k] = tmin;
        thin_out[2 * k] = capmin;
        thin_out[2 * k + 1] = capdepth;
        double inv_area = 1.0 / areas[k];
        stage_eu[k] = seu * inv_area;
        xmom_eu[k] = xeu * inv_area;
        ymom_eu[k] = yeu * inv_area;
        cell_pres[2 * k] = xpr;
        cell_pres[2 * k + 1] = ypr;
    }
    *boundary_flux = bsum;
    return local_timestep;
}


// The level of a blended cell (mixed_cells.Blend_tables): the storage is
//     V(eta) / A = (1 - theta) d_L(eta) + theta d_P(eta)
// d_L the mean depth of the cell's level table and d_P that of its planar table, both at the level eta at the
// centroid. Each is piecewise linear, convex and rising, and so is the blend: Newton's method from above the root
// comes down on it and stops in the root's own piece. z*: (n, m) sorted beds; S*: their prefix sums.
static inline double blend_table_depth(const double *z, const double *S, int64_t m, double eta, int64_t *cnt) {
    int64_t lo = 0, hi = m;
    while (lo < hi) {
        int64_t mid = (lo + hi) >> 1;
        if (z[mid] < eta) lo = mid + 1; else hi = mid;
    }
    *cnt = lo;
    return lo ? ((double) lo * eta - S[lo - 1]) / (double) m : 0.0;
}

void blend_eta(int64_t n, int64_t m, const double *zL, const double *SL, const double *zP, const double *SP,
               const double *theta, const double *h, double *eta) {
    #pragma omp parallel for
    for (int64_t k = 0; k < n; k++) {
        const double *zl = zL + k * m, *sl = SL + k * m, *zp = zP + k * m, *sp = SP + k * m;
        const double th = theta[k];
        const double dry = (th >= 1.0) ? zp[0] : ((th <= 0.0) ? zl[0] : fmin(zl[0], zp[0]));
        if (h[k] <= 0.0) { eta[k] = dry; continue; }
        double e = fmax(zl[m - 1], zp[m - 1]) + h[k] + 1.0;
        for (int64_t it = 0; it < 8 * m; it++) {
            int64_t jl, jp;
            double f = (1.0 - th) * blend_table_depth(zl, sl, m, e, &jl) + th * blend_table_depth(zp, sp, m, e, &jp) - h[k];
            double slope = ((1.0 - th) * (double) jl + th * (double) jp) / (double) m;
            if (f <= 0.0 || slope <= 0.0) break;
            double e1 = e - f / slope;
            if (e1 >= e) break;
            e = e1;
        }
        eta[k] = fmax(e, dry);
    }
}


// The pool-and-sheet cell (mixed_cells.Pool_tables). M samples a cell: bed b and the rise r of the cell's plane from
// its centroid, in two orders: sorted by b (bS, with prefix sums bP), and sorted by the bed less the rise, the bed in
// the frame of the plane (zS, prefix zP). Paired, in any order: (pb, pr).
// The surface is the higher of a level pool at T and a sheet at es + r. Given the mean depth h and the tailwater T:
//   T <= -1e29               no tailwater: the sheet alone, es from zS.                              kind 1
//   h <= d_level(T)          a pool alone at its own level pl <= T, from bS.                         kind 0
//   otherwise                pool at T and es with  mean max(max(T, es + r) - b, 0) = h.            kind 2, or 1
//                            where the pool lies under the sheet everywhere (the sheet alone holds h).
// vs: the mean depth of the columns whose top is the sheet. Newton from above on a convex piecewise linear function.
static inline double pool_depth(const double *z, const double *P, int64_t m, double eta) {
    int64_t lo = 0, hi = m;
    while (lo < hi) { int64_t mid = (lo + hi) >> 1; if (z[mid] < eta) lo = mid + 1; else hi = mid; }
    return lo ? ((double) lo * eta - P[lo - 1]) / (double) m : 0.0;
}

static inline double pool_level(const double *z, const double *P, int64_t m, double h) {
    // the level with pool_depth = h: the largest j with (j z_j - P_{j-1}) / m <= h, j samples wet
    if (h <= 0.0) return z[0];
    int64_t lo = 1, hi = m;                      // number of wet samples
    while (lo < hi) {
        int64_t mid = (lo + hi + 1) >> 1;        // mid samples wet needs the level above z[mid - 1]
        double v = ((double) (mid - 1) * z[mid - 1] - (mid > 1 ? P[mid - 2] : 0.0)) / (double) m;
        if (v < h) lo = mid; else hi = mid - 1;
    }
    return (h * (double) m + P[lo - 1]) / (double) lo;
}

void pool_invert(int64_t n, int64_t m, const double *bS, const double *bP, const double *zS, const double *zP,
                 const double *pb, const double *pr, const double *T, const double *h,
                 double *pl, double *es, double *vs, int64_t *kind, double *lev) {
    #pragma omp parallel for
    for (int64_t k = 0; k < n; k++) {
        const double *b = bS + k * m, *bp = bP + k * m, *z = zS + k * m, *zp = zP + k * m;
        const double *qb = pb + k * m, *qr = pr + k * m;
        const double hk = fmax(h[k], 0.0), Tk = T[k];
        lev[k] = pool_level(b, bp, m, hk);
        if (Tk <= -1.0e29) {
            pl[k] = -1.0e30; es[k] = pool_level(z, zp, m, hk); vs[k] = hk; kind[k] = 1;
            continue;
        }
        if (hk <= pool_depth(b, bp, m, Tk)) {
            pl[k] = pool_level(b, bp, m, hk); es[k] = -1.0e30; vs[k] = 0.0; kind[k] = 0;
            continue;
        }
        double e = pool_level(z, zp, m, hk);     // the sheet alone: at or above the answer
        double f = 0.0, v = 0.0;
        int64_t under = 1;
        for (int it = 0; it < 100; it++) {
            double sum = 0.0, top = 0.0;
            int64_t cnt = 0, pool_top = 0;
            for (int64_t i = 0; i < m; i++) {
                const double sh = e + qr[i];
                if (sh > Tk) { if (sh > qb[i]) { sum += sh - qb[i]; top += sh - qb[i]; cnt++; } }
                else if (Tk > qb[i]) { sum += Tk - qb[i]; pool_top++; }
            }
            f = sum / (double) m; v = top / (double) m;
            under = (pool_top == 0);
            if (under && it == 0) break;                                    // the sheet alone holds it
            const double res = f - hk;
            if (cnt == 0 || fabs(res) <= 4.0e-16 * fmax(1.0, fabs(e))) break;
            const double step = res * (double) m / (double) cnt;
            if (e - step == e) break;
            e -= step;
        }
        pl[k] = Tk; es[k] = e;
        if (under) { vs[k] = hk; kind[k] = 1; } else { vs[k] = fmin(v, hk); kind[k] = 2; }
    }
}

// The mean depth under max(T, es + r) (for checks).
void pool_volume(int64_t n, int64_t m, const double *pb, const double *pr, const double *T, const double *es, double *h) {
    for (int64_t k = 0; k < n; k++) {
        double sum = 0.0;
        for (int64_t i = 0; i < m; i++) sum += fmax(fmax(T[k], es[k] + pr[k * m + i]) - pb[k * m + i], 0.0);
        h[k] = sum / (double) m;
    }
}


// Variable-tilt cells (mixed_cells.Tilt_tables): the level w at the centroid of a water surface with the gradient
// alpha * (the plane's) that holds the mean depth h over the cell's m samples (bed pb, rise of the plane pr):
//     mean_j max(w + alpha pr_j - pb_j, 0) = h.
// In the frame of the surface the bed is c_j = pb_j - alpha pr_j and the storage is piecewise linear, convex and
// rising in w: Newton's method from the level with every sample wet (at or above the root) comes down on it and
// stops when the wet set no longer changes. Also, at that level: zmin, the lowest c; frac, the wet share of the
// samples; mwr, the mean rise of the wet samples less pr0 (the mean rise of them all); kc, the conveyance
// mean_j depth_j^(5/3) pin_j (pin: 1 / Manning's n).
void tilt_invert(int64_t n, int64_t m, const double *pb, const double *pr, const double *pin, const double *pr0,
                 const double *alpha, const double *h, double *w, double *mwr, double *kc, double *frac, double *zmin) {
    #pragma omp parallel for
    for (int64_t k = 0; k < n; k++) {
        const double *b = pb + k * m, *r = pr + k * m, *in = pin + k * m;
        const double a = alpha[k];
        if (h[k] < 0.0) continue;      /* the caller's own: cells of another kind, and full tilt with every sample wet */
        double cmin = 1.0e300, csum = 0.0;
        for (int64_t j = 0; j < m; j++) {
            const double c = b[j] - a * r[j];
            cmin = fmin(cmin, c);
            csum += c;
        }
        zmin[k] = cmin;
        if (h[k] <= 0.0) { w[k] = cmin; mwr[k] = 0.0; kc[k] = 0.0; frac[k] = 0.0; continue; }
        const double target = (double) m * h[k];
        double e = (target + csum) / (double) m;
        int64_t prev = m;
        for (int64_t it = 0; it < m + 2; it++) {
            int64_t cnt = 0;
            double s = 0.0;
            for (int64_t j = 0; j < m; j++) {
                const double c = b[j] - a * r[j];
                if (c < e) { cnt++; s += c; }
            }
            if (cnt == prev || cnt == 0) break;
            e = (target + s) / (double) cnt;
            prev = cnt;
        }
        int64_t cnt = 0;
        double sr = 0.0, sk = 0.0;
        if (a >= 1.0) {      /* full tilt: the conveyance is the planar table's (Tilt_tables._conveyance), not needed here */
            for (int64_t j = 0; j < m; j++) {
                const double d = e - (b[j] - a * r[j]);
                if (d > 0.0) { cnt++; sr += r[j]; }
            }
        } else {
            for (int64_t j = 0; j < m; j++) {
                const double d = e - (b[j] - a * r[j]);
                if (d > 0.0) { cnt++; sr += r[j]; sk += d * cbrt(d * d) * in[j]; }
            }
        }
        w[k] = e;
        frac[k] = (double) cnt / (double) m;
        mwr[k] = cnt ? sr / (double) cnt - pr0[k] : 0.0;
        kc[k] = sk / (double) m;
    }
}


// tilt_invert from the full-tilt sorted arrays alone (Tilt_tables_lean, store 2: the unsorted samples are not kept):
// sc the bed in the full-tilt frame (rising), Sr the running sums of the rise in that order (m + 1 a cell), sin the
// 1/n in that order. The rise of sample j is Sr[j+1] - Sr[j] and the bed in the frame of alpha is sc_j + (1 - alpha) rise_j.
void tilt_invert_s(int64_t n, int64_t m, const double *sc, const double *Sr, const double *sin, const double *pr0,
                   const double *alpha, const double *h, double *w, double *mwr, double *kc, double *frac, double *zmin) {
    #pragma omp parallel for
    for (int64_t k = 0; k < n; k++) {
        const double *c1 = sc + k * m, *R = Sr + k * (m + 1), *in = sin + k * m;
        const double a = alpha[k], om = 1.0 - alpha[k];
        if (h[k] < 0.0) continue;
        double cmin = 1.0e300, csum = 0.0;
        for (int64_t j = 0; j < m; j++) {
            const double c = c1[j] + om * (R[j + 1] - R[j]);
            cmin = fmin(cmin, c);
            csum += c;
        }
        zmin[k] = cmin;
        if (h[k] <= 0.0) { w[k] = cmin; mwr[k] = 0.0; kc[k] = 0.0; frac[k] = 0.0; continue; }
        const double target = (double) m * h[k];
        double e = (target + csum) / (double) m;
        int64_t prev = m;
        for (int64_t it = 0; it < m + 2; it++) {
            int64_t cnt = 0;
            double s = 0.0;
            for (int64_t j = 0; j < m; j++) {
                const double c = c1[j] + om * (R[j + 1] - R[j]);
                if (c < e) { cnt++; s += c; }
            }
            if (cnt == prev || cnt == 0) break;
            e = (target + s) / (double) cnt;
            prev = cnt;
        }
        int64_t cnt = 0;
        double sr = 0.0, sk = 0.0;
        for (int64_t j = 0; j < m; j++) {
            const double r = R[j + 1] - R[j];
            const double d = e - (c1[j] + om * r);
            if (d > 0.0) { cnt++; sr += r; if (a < 1.0) sk += d * cbrt(d * d) * in[j]; }
        }
        w[k] = e;
        frac[k] = (double) cnt / (double) m;
        mwr[k] = cnt ? sr / (double) cnt - pr0[k] : 0.0;
        kc[k] = sk / (double) m;
    }
}


// The same storage for the cells at alpha 0 or 1, where the bed in the surface's frame does not change: the
// samples sorted once (sc, rising; Sc and Sr the running sums of sc and of the rise in that order, m + 1 a cell;
// sin the 1/n in that order). The number of wet samples by bisection, then the level; the conveyance over the wet
// samples only. tilt_invert reads every sample of every cell each step (1.6 GB a step on the ditch plane).
// use: the cells to do. rsum: the mean rise of the wet samples (want_r). kc: the conveyance (want_k).
// The samples' conveyance of full-tilt cells from the samples in groups (2026-12-05, the cheap form of the conveyance
// floor's pass). The sorted samples of a cell are in nb[k] groups: group b is the samples bstart[b] to bstart[b+1],
// with the weight bw[b] = sum of 1/n and the level bc[b] = their mean level weighted by 1/n. A group wholly under
// water counts as one sample at its level (with the second-order term bv, the spread of its levels); the last `margin` such groups and the group the water's edge is in are
// summed sample by sample. w and frac (wet samples / m) are those tilt_sorted has just set.
void tilt_kbins(int64_t n, int64_t m, const double *sc, const double *sin, int64_t nbmax, const int64_t *bstart,
                const double *bc, const double *bw, const double *bv, const int64_t *nb, const uint8_t *use, int64_t margin,
                const double *w, const double *frac, double *kc) {
    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t k = 0; k < n; k++) {
        if (!use[k]) continue;
        const int64_t cnt = (int64_t) (frac[k] * (double) m + 0.5);
        if (cnt <= 0) { kc[k] = 0.0; continue; }
        const int64_t *st = bstart + k * (nbmax + 1);
        const double *c = sc + k * m, *in = sin + k * m, *cb = bc + k * nbmax, *wb = bw + k * nbmax, *vb = bv + k * nbmax;
        const double e = w[k];
        int64_t lo = 0, hi = nb[k];                 // the number of groups wholly within the first cnt samples
        while (lo < hi) {
            int64_t mid = (lo + hi + 1) / 2;
            if (st[mid] <= cnt) lo = mid; else hi = mid - 1;
        }
        int64_t bf = lo - margin;
        if (bf < 0) bf = 0;
        double sk = 0.0;
        for (int64_t b = 0; b < bf; b++) {           // d^(5/3) about the group's level, to second order: + (5/9) d^(-1/3) x (sum of 1/n x deviation^2)
            const double d = e - cb[b];
            if (d > 0.0) { const double c3 = cbrt(d); sk += d * c3 * c3 * wb[b] + (5.0 / 9.0) * vb[b] / c3; }
        }
        for (int64_t j = st[bf]; j < cnt; j++) { const double d = e - c[j]; if (d > 0.0) sk += d * cbrt(d * d) * in[j]; }
        kc[k] = sk / (double) m;
    }
}

void tilt_sorted(int64_t n, int64_t m, const double *sc, const double *Sc, const double *Sr, const double *sin,
                 const uint8_t *use, int64_t want_r, int64_t want_k, const double *h,
                 double *w, double *rsum, double *kc, double *frac) {
    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t k = 0; k < n; k++) {
        if (!use[k]) continue;
        const double *c = sc + k * m, *S = Sc + k * (m + 1);
        if (h[k] <= 0.0) { w[k] = c[0]; frac[k] = 0.0; if (want_r) rsum[k] = 0.0; if (want_k) kc[k] = 0.0; continue; }
        const double target = (double) m * h[k];
        int64_t lo = 1, hi = m;                    // the smallest cnt with (level at sample cnt) holding the target
        while (lo < hi) {
            int64_t mid = (lo + hi) / 2;
            if ((double) mid * c[mid] - S[mid] >= target) hi = mid; else lo = mid + 1;
        }
        const int64_t cnt = lo;
        const double e = (target + S[cnt]) / (double) cnt;
        w[k] = e;
        frac[k] = (double) cnt / (double) m;
        if (want_r) rsum[k] = Sr[k * (m + 1) + cnt] / (double) cnt;
        if (want_k) {
            const double *in = sin + k * m;
            double sk = 0.0;
            for (int64_t j = 0; j < cnt; j++) { const double d = e - c[j]; if (d > 0.0) sk += d * cbrt(d * d) * in[j]; }
            kc[k] = sk / (double) m;
        }
    }
}
