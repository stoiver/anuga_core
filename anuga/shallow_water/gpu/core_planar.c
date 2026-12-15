// Planar subgrid cells with variable tilt (#508): the device form of the bench prototype. See core_planar.h.
// Each kernel follows its Python or C original in subgrid_bench (mixed_cells.py, mixed_flux.c) operation for operation,
// so that compute mode unified reproduces the prototype in mode 1 to round-off.

#include <math.h>
#include <stdint.h>
#include "core_planar.h"
#include "gpu_device_helpers.h"
#include "gpu_omp_macros.h"

#ifdef CPU_ONLY_MODE
#define PLANAR_LOOP _Pragma("omp parallel for schedule(static)")
#else
#define PLANAR_LOOP _Pragma("omp target teams distribute parallel for")
#endif

#define PLANAR_H_DRY 1.0e-6          // mixed_flux.c MIXED_H_DRY

// The sample arrays: npl rows of w, row-major on the host and the device. PL_ROW is a row's first element, PL_ST
// the step from one sample to the next. (A sample-major copy on the device was tried, 2026-12-15: no faster.)
#define PL_ROW(base, r, w) ((base) + (anuga_int) (r) * (w))
#define PL_ST 1

#pragma omp declare target
// ANUGA's limiter (mixed_cells.limit): one factor for the cell, so that the edge increments dq stay within beta
// times the range of the differences dn to the neighbours.
static inline double planar_limit(const double dn[3], const double dq[3], double beta) {
    double mx = fmax(fmax(dn[0], dn[1]), dn[2]), mn = fmin(fmin(dn[0], dn[1]), dn[2]);
    const double qmax = beta * fmax(mx, 0.0), qmin = beta * fmin(mn, 0.0);
    double r = 1.0e300;
    for (int i = 0; i < 3; i++) {
        double ri = 1.0;
        if (dq[i] > qmax) ri = qmax / dq[i];
        else if (dq[i] < qmin) ri = qmin / dq[i];
        r = fmin(r, ri);
    }
    return r;
}

// A side's subface bed in the frame of its storage surface (Mixed_cells.rows_now).
static inline double planar_row(const double *rz_true, const double *up, anuga_int s, double a, double zmin) {
    return fmax(rz_true[s] - a * up[s], zmin);
}

// Kc of the planar table P at the level e (SubgridTables.conveyance, core_subgrid_table_conveyance's sums).
static inline double planar_table_conveyance(const double *zi, const double *inv, anuga_int m, double e) {
    const double p = 5.0 / 3.0;
    double acc = 0.0, hprev = -1.0, ph = 0.0;
    if (e > zi[0]) {
        for (anuga_int k = 0; k < m; k++) {
            const double hk = e - zi[k];
            if (hk <= 0.0) continue;
            if (hk != hprev) { ph = pow(hk, p); hprev = hk; }
            acc += ph * inv[k];
        }
    }
    return acc / (double) m;
}

// tilt_sorted (mixed_flux.c) for one cell: the level holding h from the sorted samples c with running sums S.
// Returns the count of wet samples; *e the level.
static inline anuga_int planar_sorted_level(const double *c, const double *S, anuga_int st, anuga_int m, double h, double *e) {
    const double target = (double) m * h;
    anuga_int lo = 1, hi = m;
    while (lo < hi) {
        anuga_int mid = (lo + hi) / 2;
        if ((double) mid * c[mid * st] - S[mid * st] >= target) hi = mid; else lo = mid + 1;
    }
    *e = (target + S[lo * st]) / (double) lo;
    return lo;
}
// core_subgrid_count_le (core_kernels.c, file-local there): the count of V <= t, robust to rounding ties.
static inline anuga_int planar_count_le(const double *V, anuga_int m, double t) {
    if (!(t == t)) return 0;
    const double tol = 1.0e-9 * (fabs(t) + fabs(V[m - 1]) + 1.0);
    anuga_int lo = 0, hi = m;
    while (lo < hi) {
        const anuga_int mid = (lo + hi) / 2;
        if (V[mid] <= t) lo = mid + 1; else hi = mid;
    }
    anuga_int a = lo, b = lo;
    while (a > 0 && V[a - 1] > t - tol) a--;
    while (b < m && V[b] <= t + tol) b++;
    anuga_int cnt = a;
    for (anuga_int k = a; k < b; k++) cnt += (V[k] <= t);
    return cnt;
}
#pragma omp end declare target

// ----------------------------------------------------------------------------------------------------------------
// Edges (Mixed_cells.edges_tilt with vtilt, no ditch slope, no tilt sheet, limit_alpha False, unconnected 0).
// ----------------------------------------------------------------------------------------------------------------
void core_planar_edges(struct domain *D, struct planar_cells *P) {
    const anuga_int n = D->number_of_elements;
    const double * restrict stage_cv = D->stage_centroid_values;
    const double * restrict bed_cv = D->bed_centroid_values;
    const double * restrict xmom_cv = D->xmom_centroid_values;
    const double * restrict ymom_cv = D->ymom_centroid_values;
    double * restrict stage_ev = D->stage_edge_values;
    double * restrict height_ev = D->height_edge_values;
    double * restrict xmom_ev = D->xmom_edge_values;
    double * restrict ymom_ev = D->ymom_edge_values;
    const anuga_int * restrict nbr = D->neighbours;
    const anuga_int * restrict nbe = D->neighbour_edges;
    const unsigned char * restrict planar = P->planar;
    const double * restrict plane = P->plane;
    const double * restrict plane_c = P->plane_c;
    const double * restrict shat = P->shat;
    const double * restrict s0 = P->s0;
    const double * restrict Mls = P->Mls;
    const double * restrict Ma = P->Ma;
    const double * restrict dxe = P->dxe;
    const double * restrict evec = P->evec;
    const double * restrict rise = P->rise;
    const double * restrict edge_low = P->edge_low;
    const double * restrict edge_ap = P->edge_ap;
    const double * restrict alpha = P->alpha;
    const double * restrict mwr = P->mwr;
    const double * restrict zmin_now = P->zmin_now;
    double * restrict alpha_next = P->alpha_next;
    double * restrict wl = P->wl;
    double * restrict depth = P->depth;
    double * restrict grad = P->grad;
    double * restrict zeta_ev = P->zeta_ev;
    double * restrict tilt_w = P->tilt_w;
    double * restrict tilt_z = P->tilt_z;
    const double min_sub = P->min_sub, h_dry = P->h_dry, beta = P->beta;
    const double tlo = P->tilt_lo, thi = P->tilt_hi;
    const int aconn = P->alpha_connect;

    PLANAR_LOOP
    for (anuga_int k = 0; k < n; k++) {
        const double w = stage_cv[k];
        const double h = fmax(w - bed_cv[k], 0.0);
        depth[k] = h;
        wl[k] = w + alpha[k] * mwr[k];
    }

    PLANAR_LOOP
    for (anuga_int k = 0; k < n; k++) {
        const double w = stage_cv[k], h = depth[k], a = alpha[k];
        const int wet = h > h_dry;
        const int tilt = planar[k];
        double dw[3], dwa[3], dh[3], dwc[3];
        int conn[3];
        for (int i = 0; i < 3; i++) {
            const anuga_int ki = 3 * k + i;
            const anuga_int nb = nbr[ki];
            const int interior = nb >= 0;
            double over = a * (w - plane_c[k]) + (1.0 - a) * (w - fmax(edge_low[ki], zmin_now[k]));
            int c = 0, ca = 0;
            dwc[i] = 0.0;
            if (interior) {
                const anuga_int ne = nbe[ki], kn = 3 * nb + ne;
                const double wn = stage_cv[nb], an = alpha[nb];
                const int wetn = depth[nb] > h_dry;
                const double overn = an * (wn - plane_c[nb]) + (1.0 - an) * (wn - fmax(edge_low[kn], zmin_now[nb]));
                dwc[i] = wl[nb] - wl[k];
                c = wet && wetn && (over > min_sub) && (overn > min_sub);
                if (aconn) {
                    const int ft = (tilt ? (w - plane_c[k]) - edge_ap[ki] : w - edge_low[ki]) > min_sub;
                    const int ftn = (planar[nb] ? (wn - plane_c[nb]) - edge_ap[kn] : wn - edge_low[kn]) > min_sub;
                    ca = wet && wetn && ft && ftn;
                } else {
                    ca = wet && wetn && ((over > min_sub) || (overn > min_sub));
                }
            }
            conn[i] = c;
            dw[i] = c ? dwc[i] : (interior ? rise[ki] : 0.0);
            dwa[i] = ca ? dwc[i] : 0.0;
            dh[i] = c ? dwc[i] - rise[ki] : 0.0;
        }
        const double *Mk = Mls + 6 * k, *Mak = Ma + 6 * k, *de = dxe + 6 * k;
        // gw = M dw; the limited gradient of the level
        double gw0 = Mk[0] * dw[0] + Mk[1] * dw[1] + Mk[2] * dw[2];
        double gw1 = Mk[3] * dw[0] + Mk[4] * dw[1] + Mk[5] * dw[2];
        double dq[3];
        for (int i = 0; i < 3; i++) dq[i] = de[2 * i] * gw0 + de[2 * i + 1] * gw1;
        const double pw = planar_limit(dw, dq, beta);
        const double GwP0 = pw * gw0, GwP1 = pw * gw1;
        // alpha from the unlimited gradient over the interior edges
        const double ga0 = Mak[0] * dwa[0] + Mak[1] * dwa[1] + Mak[2] * dwa[2];
        const double ga1 = Mak[3] * dwa[0] + Mak[4] * dwa[1] + Mak[5] * dwa[2];
        double along = (ga0 * shat[2 * k] + ga1 * shat[2 * k + 1]) / fmax(s0[k], 1.0e-300);
        if (!(along == along)) along = 0.0;
        else if (along > 1.0e308) along = 1.0e308;
        else if (along < -1.0e308) along = -1.0e308;
        double an = 0.0;
        if (wet && s0[k] > 0.0) {
            an = (along - tlo) / (thi - tlo);
            an = fmin(fmax(an, 0.0), 1.0);
        }
        alpha_next[k] = an;
        double Gw0 = an * GwP0 + ((1.0 - an) * an * s0[k]) * shat[2 * k];
        double Gw1 = an * GwP1 + ((1.0 - an) * an * s0[k]) * shat[2 * k + 1];
        const int low = tilt && (w - plane_c[k] <= min_sub);
        if (low) { Gw0 = a * plane[2 * k]; Gw1 = a * plane[2 * k + 1]; }
        grad[2 * k] = low ? 0.0 : Gw0;
        grad[2 * k + 1] = low ? 0.0 : Gw1;
        // the bed: the limited gradient of the depth above the plane
        const double gh0 = Mk[0] * dh[0] + Mk[1] * dh[1] + Mk[2] * dh[2];
        const double gh1 = Mk[3] * dh[0] + Mk[4] * dh[1] + Mk[5] * dh[2];
        for (int i = 0; i < 3; i++) dq[i] = de[2 * i] * gh0 + de[2 * i + 1] * gh1;
        const double ph = planar_limit(dh, dq, beta);
        const double Bv0 = a * (low ? plane[2 * k] : GwP0 - ph * gh0);
        const double Bv1 = a * (low ? plane[2 * k + 1] : GwP1 - ph * gh1);
        (void) conn;
        for (int i = 0; i < 3; i++) {
            const anuga_int ki = 3 * k + i;
            const double se = w + (de[2 * i] * Gw0 + de[2 * i + 1] * Gw1);
            stage_ev[ki] = se;
            zeta_ev[ki] = se - (de[2 * i] * Bv0 + de[2 * i + 1] * Bv1);
            height_ev[ki] = h;
            xmom_ev[ki] = xmom_cv[k];
            ymom_ev[ki] = ymom_cv[k];
            tilt_w[ki] = evec[2 * ki] * Gw0 + evec[2 * ki + 1] * Gw1;
            tilt_z[ki] = evec[2 * ki] * Bv0 + evec[2 * ki + 1] * Bv1;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// The edge flux (mixed_fluxes with no pools, thin layer, edge cap or fixed shares: every subface's discharge by
// conveyance, as the production subgrid kernel; the levels and beds of a side tilt along the edge).
// ----------------------------------------------------------------------------------------------------------------
double core_planar_fluxes(struct domain *D, struct planar_cells *P, const double *sub_invn, const double *cell_neff,
                          double *slot_flux, double *cell_pres) {
    const anuga_int n = D->number_of_elements, nsub = P->nsub;
    const double g = D->g, epsilon = D->epsilon;
    const anuga_int low_froude = D->low_froude;
    const double * restrict stage_ev = D->stage_edge_values;
    const double * restrict height_ev = D->height_edge_values;
    const double * restrict xmom_ev = D->xmom_edge_values;
    const double * restrict ymom_ev = D->ymom_edge_values;
    const double * restrict stage_bv = D->stage_boundary_values;
    const double * restrict xmom_bv = D->xmom_boundary_values;
    const double * restrict ymom_bv = D->ymom_boundary_values;
    const anuga_int * restrict nbr = D->neighbours;
    const anuga_int * restrict nbe = D->neighbour_edges;
    const anuga_geom_t * restrict normals = D->normals;
    const anuga_geom_t * restrict edgelengths = D->edgelengths;
    const anuga_geom_t * restrict radii = D->radii;
    const anuga_geom_t * restrict areas = D->areas;
    double * restrict stage_eu = D->stage_explicit_update;
    double * restrict xmom_eu = D->xmom_explicit_update;
    double * restrict ymom_eu = D->ymom_explicit_update;
    double * restrict max_speed = D->max_speed;
    const double * restrict zeta_ev = P->zeta_ev;
    const double * restrict rz_true = P->rz_true;
    const double * restrict up = P->up;
    const double * restrict row_w = P->row_w;
    const unsigned char * restrict flat = P->flat;
    const double * restrict alpha = P->alpha;
    const double * restrict zmin_now = P->zmin_now;
    const double * restrict grad = P->grad;
    const double * restrict depth = P->depth;
    const double * restrict tilt_w = P->tilt_w;
    const double * restrict tilt_z = P->tilt_z;
    double local_timestep = 1.0e+100, bsum = 0.0;

    #ifdef CPU_ONLY_MODE
    #pragma omp parallel for reduction(min:local_timestep) reduction(+:bsum)
    #else
    #pragma omp target teams distribute parallel for reduction(min:local_timestep) reduction(+:bsum)
    #endif
    for (anuga_int k = 0; k < n; k++) {
        double ql[3], qr[3];
        double speed_max_cell = 0.0;
        double seu = 0.0, xeu = 0.0, yeu = 0.0, xpr = 0.0, ypr = 0.0;
        const double ak = alpha[k], zk = zmin_now[k];
        for (int i = 0; i < 3; i++) {
            const anuga_int ki = 3 * k + i;
            ql[0] = stage_ev[ki];
            ql[1] = xmom_ev[ki];
            ql[2] = ymom_ev[ki];
            const double hle = height_ev[ki];
            if (hle < PLANAR_H_DRY) { ql[1] = 0.0; ql[2] = 0.0; }
            const double shiftL = ql[0] - zeta_ev[ki];
            const double n1 = normals[2 * ki], n2 = normals[2 * ki + 1];
            const anuga_int neighbour = nbr[ki];
            const int is_boundary = (neighbour < 0);
            anuga_int nm = ki;
            double hre, shiftR = shiftL, ar = ak, zr_ = zk;
            if (is_boundary) {
                const anuga_int m = -neighbour - 1;
                qr[0] = stage_bv[m];
                qr[1] = xmom_bv[m];
                qr[2] = ymom_bv[m];
                hre = fmax(qr[0] - (ql[0] - hle), 0.0);
            } else {
                nm = 3 * neighbour + nbe[ki];
                qr[0] = stage_ev[nm];
                qr[1] = xmom_ev[nm];
                qr[2] = ymom_ev[nm];
                hre = height_ev[nm];
                shiftR = qr[0] - zeta_ev[nm];
                ar = alpha[neighbour];
                zr_ = zmin_now[neighbour];
            }
            if (hre < PLANAR_H_DRY) { qr[1] = 0.0; qr[2] = 0.0; }
            const double aL = (hle > 0.0) ? cell_neff[k] / cbrt(hle * hle) : 0.0;
            const double aR = (!is_boundary && hre > 0.0) ? cell_neff[neighbour] / cbrt(hre * hre) : 0.0;
            const double twL = tilt_w[ki], tzL = tilt_z[ki];
            const double twR = is_boundary ? 0.0 : tilt_w[nm], tzR = is_boundary ? 0.0 : tilt_z[nm];
            double F0 = 0.0, F1 = 0.0, F2 = 0.0, W = 0.0, smax = 0.0;
            const anuga_int kn = ki * nsub, nn = nm * nsub;
            const anuga_int nj = (flat[ki] && flat[nm]) ? 1 : nsub;
            const double ql0 = ql[0], ql1 = ql[1], ql2 = ql[2], qr0 = qr[0], qr1 = qr[1], qr2 = qr[2];
            double pos = 0.0;
            for (anuga_int j = 0; j < nj; j++) {
                double qlj[3], qrj[3], ef[3];
                const anuga_int jr = is_boundary ? j : nsub - 1 - j;
                const double wj = (nj == 1) ? 1.0 : row_w[kn + j];
                const double sl = pos + 0.5 * wj - 0.5, sr = -sl;
                pos += wj;
                if (wj <= 0.0) continue;
                const double dl = edgelengths[ki] * wj;
                const double lvL = ql0 + twL * sl;
                const double lvR = is_boundary ? qr0 + twL * sl : qr0 + twR * sr;
                const double zl = planar_row(rz_true, up, kn + j, ak, zk) + shiftL + tzL * sl;
                const double zr = is_boundary ? zl : planar_row(rz_true, up, nn + jr, ar, zr_) + shiftR + tzR * sr;
                const double zh = fmax(zl, zr);
                const double hL = 1.0 * fmax(lvL - zh, 0.0);
                const double hR = 1.0 * fmax(lvR - zh, 0.0);
                if (hL == 0.0 && hR == 0.0) continue;
                const double wL = aL * cbrt(hL * hL) * sub_invn[kn + j];
                const double wR = is_boundary ? wL : aR * cbrt(hR * hR) * sub_invn[nn + jr];
                qlj[0] = lvL;
                qrj[0] = lvR;
                qlj[1] = ql1 * wL;
                qlj[2] = ql2 * wL;
                qrj[1] = qr1 * wR;
                qrj[2] = qr2 * wR;
                double ms = 0.0, pf = 0.0;
                gpu_flux_function_central(qlj, qrj, hL, hR, hle, hre, n1, n2, epsilon, zh, g, ef, &ms, &pf, low_froude);
                F0 -= ef[0] * dl;
                F1 -= ef[1] * dl;
                F2 -= ef[2] * dl;
                W += (pf - 0.5 * g * hL * hL) * dl;
                smax = fmax(smax, ms);
            }
            const double work = W;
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
        const double body = g * depth[k] * areas[k];
        xeu -= body * grad[2 * k];
        yeu -= body * grad[2 * k + 1];
        xpr -= body * grad[2 * k];
        ypr -= body * grad[2 * k + 1];
        if (speed_max_cell > epsilon) local_timestep = fmin(local_timestep, radii[k] / speed_max_cell);
        max_speed[k] = speed_max_cell;
        const double inv_area = 1.0 / areas[k];
        stage_eu[k] = seu * inv_area;
        xmom_eu[k] = xeu * inv_area;
        ymom_eu[k] = yeu * inv_area;
        cell_pres[2 * k] = xpr;
        cell_pres[2 * k + 1] = ypr;
    }
    if (D->boundary_flux_sum != NULL) D->boundary_flux_sum[0] = bsum;
    return local_timestep;
}

// ----------------------------------------------------------------------------------------------------------------
// The storage operator's step (Subgrid_storage_operator.__call__ with Tilt_tables_lean, store 2, kc floor groups,
// the speed cap, the conveyance split and Mixed_cells.tensor_friction with the identity tensor, form "paths").
// ----------------------------------------------------------------------------------------------------------------
double core_planar_storage_update(struct domain *D, struct planar_cells *P, anuga_int m,
                                  const double *tz, const double *tV, const double *tS, const double *tinvn,
                                  const double *n_base, double *cell_neff, double cfl, double cap_exponent,
                                  double cap_min_depth, double cap_min_fraction, double max_step, double fr_cap) {
    const anuga_int n = D->number_of_elements, M = P->M, nbmax = P->nbmax, npl = P->npl;
    const double g = D->g;
    (void) npl;
    double * restrict stage_cv = D->stage_centroid_values;
    double * restrict bed_cv = D->bed_centroid_values;
    double * restrict xmom_cv = D->xmom_centroid_values;
    double * restrict ymom_cv = D->ymom_centroid_values;
    double * restrict friction_cv = D->friction_centroid_values;
    const double * restrict max_speed = D->max_speed;
    const anuga_geom_t * restrict radii = D->radii;
    const unsigned char * restrict planar = P->planar;
    const anuga_int * restrict ipl = P->ipl;
    const double * restrict s0s = P->s0s, * restrict S0 = P->S0, * restrict in0 = P->in0;
    const double * restrict s1 = P->s1, * restrict S1 = P->S1, * restrict R1 = P->R1, * restrict in1 = P->in1;
    const double * restrict pr0p = P->pr0p, * restrict pinmax = P->pinmax, * restrict s1lo = P->s1lo;
    const anuga_int * restrict bstart = P->bstart, * restrict nbin = P->nbin;
    const double * restrict bc = P->bc, * restrict bw = P->bw, * restrict bv = P->bv;
    double * restrict alpha = P->alpha;
    const double * restrict alpha_next = P->alpha_next;
    double * restrict mwr = P->mwr, * restrict zmin_now = P->zmin_now, * restrict kcv = P->kc, * restrict frac = P->frac;
    double * restrict wv = P->w, * restrict tfull = P->tfull;
    const double kfl = P->kc_floor, tfloor = P->tfloor, dt = P->dt;
    const double hmin = cap_min_depth > 1.0e-6 ? cap_min_depth : 1.0e-6;
    const double p53 = 5.0 / 3.0;
    double limit = 1.0e+100;

    #ifdef CPU_ONLY_MODE
    #pragma omp parallel for schedule(static) reduction(min:limit)
    #else
    #pragma omp target teams distribute parallel for reduction(min:limit)
    #endif
    for (anuga_int k = 0; k < n; k++) {
        const double h = fmax(stage_cv[k] - bed_cv[k], 0.0);
        const double *zP = tz + k * m, *iP = tinvn + k * m;
        double e, a = 0.0, kraw, kp, kpre = -1.0;
        if (planar[k]) {
            a = alpha_next[k];
            const anuga_int r = ipl[k];
            double km = 0.0, f = 0.0, mw = 0.0, zm;
            if (a <= 0.0) {
                // tilt_sorted on the beds at alpha 0, with the samples' conveyance
                const anuga_int st = PL_ST;
                const double *c = PL_ROW(s0s, r, M), *S = PL_ROW(S0, r, M + 1), *in = PL_ROW(in0, r, M);
                if (h <= 0.0) { e = c[0]; f = 0.0; km = 0.0; }
                else {
                    const anuga_int cnt = planar_sorted_level(c, S, st, M, h, &e);
                    f = (double) cnt / (double) M;
                    double sk = 0.0;
                    const double ee = e;
                    for (anuga_int j = 0; j < cnt; j++) { const double d = ee - c[j * st]; if (d > 0.0) sk += d * cbrt(d * d) * in[j * st]; }
                    km = sk / (double) M;
                }
                mw = 0.0;
                zm = c[0];
            } else if (a >= 1.0) {
                // tilt_sorted at full tilt, with the mean rise of the wet samples
                const anuga_int st = PL_ST;
                const double *c = PL_ROW(s1, r, M), *S = PL_ROW(S1, r, M + 1);
                double rs = 0.0;
                if (h <= 0.0) { e = c[0]; f = 0.0; rs = 0.0; }
                else {
                    const anuga_int cnt = planar_sorted_level(c, S, st, M, h, &e);
                    f = (double) cnt / (double) M;
                    rs = PL_ROW(R1, r, M + 1)[cnt * st] / (double) cnt;
                }
                mw = (f > 0.0) ? rs - pr0p[r] : 0.0;
                zm = c[0];
                km = 0.0;
                if (kfl > 0.0) {
                    // the samples' conveyance only where the floor could bind (tilt_kbins)
                    kpre = planar_table_conveyance(zP, iP, m, fmax(e, zP[0]));
                    const double cb = cbrt(fmax(e - s1lo[r], 0.0));
                    const double bound = h * (cb * cb) * pinmax[r];
                    if (kpre < kfl * bound) {
                        const anuga_int cnt = (anuga_int) (f * (double) M + 0.5);
                        if (cnt <= 0) km = 0.0;
                        else {
                            const anuga_int *stb = PL_ROW(bstart, r, nbmax + 1);
                            const double *cr = PL_ROW(s1, r, M), *in = PL_ROW(in1, r, M);
                            const double *cbk = PL_ROW(bc, r, nbmax), *wbk = PL_ROW(bw, r, nbmax), *vbk = PL_ROW(bv, r, nbmax);
                            anuga_int lo = 0, hi = nbin[r];
                            while (lo < hi) {
                                anuga_int mid = (lo + hi + 1) / 2;
                                if (stb[mid * st] <= cnt) lo = mid; else hi = mid - 1;
                            }
                            anuga_int bf = lo - 8;
                            if (bf < 0) bf = 0;
                            double sk = 0.0;
                            const double ee = e;
                            for (anuga_int b = 0; b < bf; b++) {
                                const double d = ee - cbk[b * st];
                                if (d > 0.0) { const double c3 = cbrt(d); sk += d * c3 * c3 * wbk[b * st] + (5.0 / 9.0) * vbk[b * st] / c3; }
                            }
                            double sk2 = sk;                     // one running sum, as tilt_kbins
                            for (anuga_int j = stb[bf * st]; j < cnt; j++) { const double d = ee - cr[j * st]; if (d > 0.0) sk2 += d * cbrt(d * d) * in[j * st]; }
                            sk = sk2;
                            km = sk / (double) M;
                        }
                    }
                }
            } else {
                // tilt_invert_s: the bed in the frame of alpha, c1 + (1 - alpha) rise
                const anuga_int st = PL_ST;
                const double *c1 = PL_ROW(s1, r, M), *R = PL_ROW(R1, r, M + 1), *in = PL_ROW(in1, r, M);
                const double om = 1.0 - a;
                double cmin = 1.0e300, csum = 0.0;
                for (anuga_int j = 0; j < M; j++) {
                    const double c = c1[j * st] + om * (R[(j + 1) * st] - R[j * st]);
                    cmin = fmin(cmin, c);
                    csum += c;
                }
                zm = cmin;
                if (h <= 0.0) { e = cmin; mw = 0.0; km = 0.0; f = 0.0; }
                else {
                    const double target = (double) M * h;
                    e = (target + csum) / (double) M;
                    anuga_int prev = M;
                    for (anuga_int it = 0; it < M + 2; it++) {
                        anuga_int cnt = 0;
                        double s = 0.0;
                        const double ee = e;
                        for (anuga_int j = 0; j < M; j++) {
                            const double c = c1[j * st] + om * (R[(j + 1) * st] - R[j * st]);
                            if (c < ee) { cnt++; s += c; }
                        }
                        if (cnt == prev || cnt == 0) break;
                        e = (target + s) / (double) cnt;
                        prev = cnt;
                    }
                    anuga_int cnt = 0;
                    double sr = 0.0, sk = 0.0;
                    const double ee = e;
                    for (anuga_int j = 0; j < M; j++) {
                        const double rr = R[(j + 1) * st] - R[j * st];
                        const double d = ee - (c1[j * st] + om * rr);
                        if (d > 0.0) { cnt++; sr += rr; if (a < 1.0) sk += d * cbrt(d * d) * in[j * st]; }
                    }
                    f = (double) cnt / (double) M;
                    mw = cnt ? sr / (double) cnt - pr0p[r] : 0.0;
                    km = sk / (double) M;
                }
            }
            mwr[k] = mw; zmin_now[k] = zm; frac[k] = f;
            // _conveyance: the samples' (kraw) by 1 - alpha and the planar table's (kp, floored at the samples') by alpha
            kraw = km;
            // at alpha 0 the planar table's conveyance has no weight (kc = 1 kraw + 0 kp, as the prototype's sum)
            kp = (a <= 0.0) ? 0.0 : ((kpre >= 0.0) ? kpre : planar_table_conveyance(zP, iP, m, fmax(e, zP[0])));
            if (kfl > 0.0 && a > 0.0 && kp < kfl * kraw) kp = kfl * kraw;
            if (a >= 1.0) kraw = kp;
        } else {
            // a cell with one level: the planar table P's own level and conveyance
            const double target = (double) m * h;
            const anuga_int cnt = planar_count_le(tV + k * m, m, target);
            anuga_int j = cnt - 1;
            if (j < 0) j = 0;
            e = (target + tS[k * m + j]) / (double) (j + 1);
            mwr[k] = 0.0; zmin_now[k] = zP[0]; frac[k] = 0.0;
            kp = planar_table_conveyance(zP, iP, m, e);
            kraw = kp;
        }
        alpha[k] = a;
        const double kc = (1.0 - a) * kraw + a * kp;
        kcv[k] = kc;
        wv[k] = e;
        bed_cv[k] = e - h;
        stage_cv[k] = e;
        // _update: the speed cap
        if (fr_cap > 0.0) {
            const double qx = xmom_cv[k], qy = ymom_cv[k];
            const double qmax = h * fr_cap * sqrt(g * fmax(e - zmin_now[k], 0.0));
            const double q = sqrt(qx * qx + qy * qy);
            if (q > qmax) { const double sc = qmax / q; xmom_cv[k] = qx * sc; ymom_cv[k] = qy * sc; }
        }
        // the conveyance split
        double ne = n_base[k];
        if (kc > 0.0 && h > 0.0) ne = pow(h, p53) / kc;
        cell_neff[k] = ne;
        // Mixed_cells.tensor_friction: first the transverse part of the last friction, with the step just taken
        {
            double *tf = tfull + 5 * k;
            const double tx = tf[0], ty = tf[1], c0 = tf[2], cl = tf[3], ct = tf[4];
            const double drop = (ct > c0) ? 1.0 - (1.0 + dt * c0) / (1.0 + dt * ct) : 0.0;
            const double dropl = (cl > c0) ? 1.0 - (1.0 + dt * c0) / (1.0 + dt * cl) : 0.0;
            const double X = xmom_cv[k], Y = ymom_cv[k];
            const double qT = tx * X + ty * Y, qL = ty * X - tx * Y;
            xmom_cv[k] = X - (drop * qT * tx + dropl * qL * ty);
            ymom_cv[k] = Y - (drop * qT * ty - dropl * qL * tx);
        }
        {
            // K = (1 - theta) kraw I + theta kp R, R the identity: isotropic, its axis x
            const double X = xmom_cv[k], Y = ymom_cv[k];
            const double t1 = planar[k] ? a : 1.0;
            const double av = (1.0 - t1) * kraw + t1 * kp * 1.0, bvv = t1 * kp * 0.0, dv = (1.0 - t1) * kraw + t1 * kp * 1.0;
            const double mean = 0.5 * (av + dv), half = 0.5 * (av - dv);
            const double rad = hypot(half, bvv);
            const double th = 0.5 * atan2(2.0 * bvv, av - dv);
            const double cx = cos(th), sx = sin(th);
            const double KL = mean + rad, KT = fmax(mean - rad, 1.0e-6 * mean);
            const double qL = cx * X + sx * Y, qT = -sx * X + cx * Y;
            const double qn = hypot(qL, qT);
            const int ok = (KT > 0.0) && (h > 0.0);
            double cl = 0.0, ct = 0.0, c0 = 0.0;
            ne = n_base[k];
            if (ok) {
                const int shut = KT <= tfloor * (1.0 + 1.0e-9) * KL;
                const double aL = fabs(qL), aT = fabs(qT);
                const double Kd = fmax(KL - KT, 0.0);
                // the two paths' slope m (the prototype bisects for c in 40 halvings). The identity tensor has
                // Kd = 0: then c = |qL| / |q| and m = |q| / K, which the bisection reaches to 1e-12.
                double c, mm;
                if (Kd == 0.0) {
                    c = (qn > 0.0) ? aL / qn : 0.5;
                    mm = qn / KT;
                } else {
                    double lo = 0.0, hi = 1.0;
                    for (int it = 0; it < 40; it++) {
                        const double cm = 0.5 * (lo + hi);
                        const int upc = aT * (KT * cm + Kd * sqrt(cm)) - aL * KT * sqrt(1.0 - cm * cm) > 0.0;
                        if (upc) hi = cm; else lo = cm;
                    }
                    c = 0.5 * (lo + hi);
                    mm = (c > 0.5) ? aL / (KT * c + Kd * sqrt(c)) : aT / (KT * sqrt(1.0 - c * c));
                }
                if (!(qn > 0.0)) mm = 0.0;
                ct = g * h * mm / KT;
                cl = g * h * mm * sqrt(c) / (KT * sqrt(c) + Kd);
                if (shut) { cl = g * h * aL / (KL * KL); ct = 1.0e30; }
                c0 = fmin(cl, ct);
                ne = (qn > 0.0) ? sqrt(c0 * pow(h, 7.0 / 3.0) / (g * qn)) : pow(h, p53) / KL;
            }
            if (!(ne == ne)) ne = 0.0;
            else if (ne > 1.0e308) ne = 1.0e6;
            friction_cv[k] = ne;
            double *tf = tfull + 5 * k;
            tf[0] = -sx; tf[1] = cx;
            tf[2] = (c0 == c0) ? c0 : 0.0; tf[3] = (cl == cl) ? cl : 0.0; tf[4] = (ct == ct) ? ct : 0.0;
        }
        // the step cap (Tilt_tables.wet_area is the whole cell: f = 1)
        if (h > hmin && 1.0 >= cap_min_fraction) {
            double c = sqrt(xmom_cv[k] * xmom_cv[k] + ymom_cv[k] * ymom_cv[k]) / h + sqrt(g * h);
            if (max_speed[k] > c) c = max_speed[k];
            const double fp = (cap_exponent == 0.0) ? 1.0 : pow(1.0, cap_exponent);
            const double lim = fp * radii[k] / c;
            if (lim < limit) limit = lim;
        }
    }
    if (limit >= 1.0e+100) return max_step;
    limit *= cfl;
    return limit < max_step ? limit : max_step;
}
