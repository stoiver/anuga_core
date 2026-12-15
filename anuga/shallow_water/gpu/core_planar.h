// Planar subgrid cells with variable tilt on the device (#508, 2026-12-15).
//
// The per-step work of the bench prototype subgrid_bench/mixed_cells.py (Mixed_cells with Tilt_tables_lean, vtilt,
// tensor_full with the identity tensor, the conveyance split with no fixed shares) in compute mode unified. Only
// that configuration: no standard cells, pools, blends, thin layer, ditch slopes, tilt sheet or edge cap. Mode 1
// keeps the prototype; this reproduces it step for step (mixed_cells.py --check-unified).
//
// A step (gpu_evolve_one_euler_step):
//   core_planar_edges      the edge values and the tilt of every cell (Mixed_cells.edges_tilt), after the usual
//                          extrapolation and before the boundaries
//   core_planar_fluxes     the edge flux (mixed_flux.c mixed_fluxes, the parts this configuration uses)
//   (the draining limiter and the update as for the production subgrid)
// then the storage operator (gpu_subgrid_storage_update):
//   core_planar_storage_update   Tilt_tables_lean.eta, _conveyance, the operator's _update and the tensor friction

#ifndef CORE_PLANAR_H
#define CORE_PLANAR_H

#include "sw_domain.h"

struct planar_cells {
    anuga_int n, nsub, M, npl, nbmax;
    double tilt_lo, tilt_hi, min_sub, h_dry, beta, kc_floor, tfloor;
    int alpha_connect;              // MIXED_ALPHA_CONNECT: for alpha, neighbours need water over the edge at full tilt on both sides
    double dt;                      // the step just taken (the transverse friction's), set by the Euler step
    // static, a cell each
    unsigned char *planar;          // (n) 1: a variable-tilt cell; 0: a cell with one level (the planar table P's own)
    anuga_int *ipl;                 // (n) its row in the sample arrays, or -1
    double *plane, *plane_c;        // (n, 2) the plane's gradient (0 where not planar), (n) its level at the centroid
    double *shat, *s0;              // (n, 2) unit vector up the plane, (n) its slope (0: none)
    double *Mls, *Ma;               // (n, 2, 3) least squares through the cell's own value: all edges (walls mirrored), interior only
    double *dxe, *evec;             // (n, 3, 2) centroid to edge midpoints; edge vectors (vertex i+1 to i+2)
    double *rise;                   // (n, 3) of the cell's own plane to each neighbour
    double *edge_low, *edge_ap;     // (n, 3) the lowest true bed of each edge; it less the own plane at the edge midpoint
    double *rz_true, *up, *row_w;   // (3n, nsub) the true subface beds, the plane's rise to each subface, its share of the edge
    unsigned char *flat;            // (3n) a side whose row is one value
    // the planar table P (cells that are not planar take their level and conveyance from it): the subgrid's tables
    // samples of the planar cells, a row each (npl rows)
    double *s0s, *S0, *in0;         // alpha 0: beds sorted, running sums (M + 1), 1/n in that order
    double *s1, *S1, *R1, *in1;     // alpha 1: beds in the full-tilt frame sorted, running sums of them and of the rise (M + 1), 1/n
    double *pr0p, *pinmax, *s1lo;   // (npl) the mean rise, the largest 1/n, the lowest full-tilt bed
    anuga_int *bstart, *nbin;       // the conveyance floor's groups (tilt_kbins): (npl, nbmax + 1), (npl)
    double *bc, *bw, *bv;           // (npl, nbmax)
    // state (Python's arrays, n each, Tilt_tables_lean's)
    double *alpha, *alpha_next, *mwr, *zmin_now, *kc, *frac, *w;
    double *tfull;                  // (n, 5) transverse unit vector, c0, cL, cT of the last friction (Mixed_cells.tfull)
    // scratch (allocated here)
    double *wl, *depth, *grad, *zeta_ev, *tilt_w, *tilt_z;
};

// The edge values and tilt (Mixed_cells.edges_tilt). After the extrapolation, before the boundaries.
void core_planar_edges(struct domain *D, struct planar_cells *P);

// The edge flux. Writes the explicit updates, max_speed, slot_flux and cell_pres; returns the local time step.
double core_planar_fluxes(struct domain *D, struct planar_cells *P, const double *sub_invn, const double *cell_neff,
                          double *slot_flux, double *cell_pres);

// The storage operator's step for these cells. tz, tV, tS, tinvn (n, m): the planar table P. Returns the step cap.
double core_planar_storage_update(struct domain *D, struct planar_cells *P, anuga_int m,
                                  const double *tz, const double *tV, const double *tS, const double *tinvn,
                                  const double *n_base, double *cell_neff, double cfl, double cap_exponent,
                                  double cap_min_depth, double cap_min_fraction, double max_step, double fr_cap);

#endif
