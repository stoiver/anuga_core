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
// row_flat marks the sides whose row is one value throughout (a standard cell): an edge between two of them is one
// subface, the whole edge.
#include <math.h>
#include <stdint.h>
#include "gpu_device_helpers.h"

#define MIXED_H_DRY 1.0e-6

double mixed_fluxes(int64_t n, int64_t nsub, double g, double epsilon, int64_t low_froude,
                    const double *stage_ev, const double *zeta_ev, const double *height_ev,
                    const double *xmom_ev, const double *ymom_ev,
                    const double *stage_bv, const double *xmom_bv, const double *ymom_bv,
                    const int64_t *neighbours, const int64_t *neighbour_edges,
                    const double *normals, const double *edgelengths, const double *radii, const double *areas,
                    const double *row_z, const double *row_invn, const uint8_t *row_flat, const double *cell_neff,
                    const double *grad, const double *depth,
                    double *stage_eu, double *xmom_eu, double *ymom_eu, double *max_speed,
                    double *slot_flux, double *cell_pres, double *boundary_flux) {
    double local_timestep = 1.0e+100;
    double bsum = 0.0;

    #pragma omp parallel for reduction(min:local_timestep) reduction(+:bsum)
    for (int64_t k = 0; k < n; k++) {
        double ql[3], qr[3], qlj[3], qrj[3], ef[3];
        double speed_max_cell = 0.0;
        double seu = 0.0, xeu = 0.0, yeu = 0.0, xpr = 0.0, ypr = 0.0;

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

            double F0 = 0.0, F1 = 0.0, F2 = 0.0, W = 0.0, smax = 0.0;
            const int64_t kn = ki * nsub;
            const int64_t nn = nm * nsub;
            const int64_t nj = (row_flat[ki] && row_flat[nm]) ? 1 : nsub;
            double dl = edgelengths[ki] / (double)nj;
            for (int64_t j = 0; j < nj; j++) {
                int64_t jr = is_boundary ? j : nsub - 1 - j;          // the neighbour walks the edge the other way
                double zl = row_z[kn + j] + shiftL;
                double zr = is_boundary ? zl : row_z[nn + jr] + shiftR;
                double zh = fmax(zl, zr);
                double hL = fmax(ql[0] - zh, 0.0);
                double hR = fmax(qr[0] - zh, 0.0);
                if (hL == 0.0 && hR == 0.0) continue;
                double wL = aL * cbrt(hL * hL) * row_invn[kn + j];
                double wR = is_boundary ? wL : aR * cbrt(hR * hR) * row_invn[nn + jr];
                qlj[1] = ql[1] * wL;
                qlj[2] = ql[2] * wL;
                qrj[1] = qr[1] * wR;
                qrj[2] = qr[2] * wR;
                double ms = 0.0, pf = 0.0;
                gpu_flux_function_central(qlj, qrj, hL, hR, hle, hre, n1, n2, epsilon, zh, g, ef, &ms, &pf, low_froude);
                F0 += ef[0];
                F1 += ef[1];
                F2 += ef[2];
                W += pf - 0.5 * g * hL * hL;
                smax = fmax(smax, ms);
            }
            F0 *= -dl;
            F1 *= -dl;
            F2 *= -dl;
            double work = W * dl;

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
