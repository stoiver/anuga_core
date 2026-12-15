// Subgrid terrain on the device (#508 prototype, mode 2, Euler step).
//
// gpu_subgrid_init maps the subface beds and the storage tables and allocates
// the draining limiter's scratch. gpu_evolve_one_euler_step then calls the
// subgrid edge flux and the draining limiter in place of the central flux, and
// the storage operator calls gpu_subgrid_storage_update after the forcing
// operators, so a step makes no host round trip. The kernels themselves are in
// core_kernels.c, shared with mode 1.

#include <stdlib.h>
#include <omp.h>
#include "gpu_domain.h"
#include "core_kernels.h"
#include "core_planar.h"

int gpu_subgrid_init(struct gpu_domain *GD, anuga_int nsub, anuga_int m,
                     double *sub_z, double *sub_invn,
                     double *tz, double *tV, double *tS, double *tinvn,
                     double *n_base, double *cell_neff, int drain_limiter,
                     double cfl, double cap_exponent, double cap_min_depth,
                     double cap_min_fraction, double cap, double fr_cap) {
    if (!GD->gpu_initialized) {
        gpu_set_error(GD, "gpu_subgrid_init: the domain arrays are not mapped yet");
        return -1;
    }
    if (GD->subgrid != NULL) gpu_subgrid_finalize(GD);
    struct gpu_subgrid *S = (struct gpu_subgrid *) calloc(1, sizeof(struct gpu_subgrid));
    if (S == NULL) {
        gpu_set_error(GD, "gpu_subgrid_init: out of memory");
        return -1;
    }
    anuga_int n = GD->D.number_of_elements;
    S->nsub = nsub;
    S->m = m;
    S->sub_z = sub_z;
    S->sub_invn = sub_invn;
    S->tz = tz;
    S->tV = tV;
    S->tS = tS;
    S->tinvn = tinvn;
    S->n_base = n_base;
    S->cell_neff = (sub_invn != NULL) ? cell_neff : NULL;
    S->cfl = cfl;
    S->cap_exponent = cap_exponent;
    S->cap_min_depth = cap_min_depth;
    S->cap_min_fraction = cap_min_fraction;
    S->cap = cap;
    S->fr_cap = fr_cap;
    if (drain_limiter) {
        S->slot_flux = (double *) calloc((size_t) (9 * n), sizeof(double));
        S->cell_pres = (double *) calloc((size_t) (2 * n), sizeof(double));
        S->phi = (double *) calloc((size_t) n, sizeof(double));
        if (S->slot_flux == NULL || S->cell_pres == NULL || S->phi == NULL) {
            free(S->slot_flux); free(S->cell_pres); free(S->phi); free(S);
            gpu_set_error(GD, "gpu_subgrid_init: out of memory for the limiter scratch");
            return -1;
        }
    }
    S->edge_scratch = (double *) calloc((size_t) (15 * n), sizeof(double));
    S->sub_scratch = (double *) calloc((size_t) (18 * n * nsub + 48 * n), sizeof(double));
    if (S->edge_scratch == NULL || S->sub_scratch == NULL) {
        free(S->edge_scratch); free(S->sub_scratch);
        free(S->slot_flux); free(S->cell_pres); free(S->phi); free(S);
        gpu_set_error(GD, "gpu_subgrid_init: out of memory for the edge flux scratch");
        return -1;
    }
    // The friction the storage operator set on the host, and the bed and level
    // of set_initial_level, may be newer than the device copies.
    double *friction_cv = GD->D.friction_centroid_values;
    double *bed_cv = GD->D.bed_centroid_values;
    double *stage_cv = GD->D.stage_centroid_values;
    #pragma omp target update to(friction_cv[0:n], bed_cv[0:n], stage_cv[0:n])

    #pragma omp target enter data map(to: sub_z[0:3*n*nsub], tz[0:n*m], tV[0:n*m], tS[0:n*m], tinvn[0:n*m], n_base[0:n])
    if (S->sub_invn != NULL) {
        double *si = S->sub_invn, *cn = S->cell_neff;
        #pragma omp target enter data map(to: si[0:3*n*nsub], cn[0:n])
    }
    if (S->slot_flux != NULL) {
        double *sf = S->slot_flux, *cp = S->cell_pres, *ph = S->phi;
        #pragma omp target enter data map(to: sf[0:9*n], cp[0:2*n], ph[0:n])
    }
    {
        double *es = S->edge_scratch, *ss = S->sub_scratch;
        #pragma omp target enter data map(alloc: es[0:15*n], ss[0:18*n*nsub+48*n])
    }
    S->uniform = (m <= 126) ? (unsigned char *) calloc((size_t) n, sizeof(unsigned char)) : NULL;
    if (S->uniform != NULL) {
        for (anuga_int i = 0; i < n; i++) {
            const double *zr = tz + i * m, *vr = tinvn + i * m;
            int u = (zr[0] == zr[m - 1]);              // sorted: the ends equal means every bed does
            for (anuga_int k = 1; u && k < m; k++) u = (vr[k] == vr[0]);
            anuga_int c0 = 0;                          // the dry count, as the linear scan has it
            for (anuga_int k = 0; k < m; k++) c0 += (tV[i * m + k] <= 0.0);
            S->uniform[i] = (unsigned char) (u | ((c0 + 1) << 1));
        }
        unsigned char *un = S->uniform;
        #pragma omp target enter data map(to: un[0:n])
    }
    GD->subgrid = S;
    return 0;
}

double gpu_subgrid_storage_update(struct gpu_domain *GD, double max_step) {
    struct gpu_subgrid *S = GD->subgrid;
    if (S == NULL) return max_step;
    if (S->planar != NULL) {
        S->cap = core_planar_storage_update(&GD->D, S->planar, S->m, S->tz, S->tV, S->tS, S->tinvn, S->n_base,
                                            S->cell_neff, S->cfl, S->cap_exponent, S->cap_min_depth,
                                            S->cap_min_fraction, max_step, S->fr_cap);
        return S->cap;
    }
    S->cap = core_subgrid_storage_update(&GD->D, S->m, S->tz, S->tV, S->tS, S->tinvn,
                                         S->n_base, S->cell_neff, S->cfl, S->cap_exponent,
                                         S->cap_min_depth, S->cap_min_fraction, max_step,
                                         S->tL, S->tlev, S->tR, S->tensor_form, S->fr_cap, S->tfull,
                                         S->uniform);
    return S->cap;
}

// The whole tensor friction's transverse part, after the step's momentum update.
void gpu_subgrid_tensor_transverse(struct gpu_domain *GD, double dt) {
    struct gpu_subgrid *S = GD->subgrid;
    if (S == NULL || S->tfull == NULL) return;
    core_subgrid_tensor_transverse(&GD->D, dt, S->tfull);
}

// Conveyance tensor tables (SubgridTables.add_tensor): from now on the storage
// update takes the friction from the tensor's conveyance along the discharge
// (tensor_form 0, 1), or the step applies the whole tensor friction (2, 3).
int gpu_subgrid_set_tensor(struct gpu_domain *GD, anuga_int tL, double *tlev, double *tR, int tensor_form) {
    struct gpu_subgrid *S = GD->subgrid;
    if (S == NULL || S->tlev != NULL) {
        gpu_set_error(GD, "gpu_subgrid_set_tensor: needs gpu_subgrid_init first, once");
        return -1;
    }
    anuga_int n = GD->D.number_of_elements;
    if (tensor_form >= 2) {
        double *tf = (double *) calloc((size_t) (4 * n), sizeof(double));
        if (tf == NULL) {
            gpu_set_error(GD, "gpu_subgrid_set_tensor: out of memory");
            return -1;
        }
        #pragma omp target enter data map(to: tf[0:4*n])
        S->tfull = tf;
    }
    #pragma omp target enter data map(to: tlev[0:n*tL], tR[0:n*tL*3])
    S->tL = tL;
    S->tlev = tlev;
    S->tR = tR;
    S->tensor_form = tensor_form;
    return 0;
}

// The pond store: tables and the volumes held go to the device, which owns the
// volumes from then on (gpu_subgrid_sync_ponds brings them back to the host).
int gpu_subgrid_set_ponds(struct gpu_domain *GD, const struct subgrid_ponds *ponds) {
    struct gpu_subgrid *S = GD->subgrid;
    if (S == NULL || S->ponds != NULL) {
        gpu_set_error(GD, "gpu_subgrid_set_ponds: needs gpu_subgrid_init first, once");
        return -1;
    }
    struct subgrid_ponds *P = (struct subgrid_ponds *) malloc(sizeof(struct subgrid_ponds));
    if (P == NULL) {
        gpu_set_error(GD, "gpu_subgrid_set_ponds: out of memory");
        return -1;
    }
    *P = *ponds;
    anuga_int npd = P->npd, nc = P->nc, ntab = P->ntab;
    anuga_int *cells = P->cells, *cstart = P->cstart, *tstart = P->tstart;
    double *tb = P->tb, *tslope = P->tslope, *tvol = P->tvol, *tat = P->tat;
    double *zs = P->zs, *Vzs = P->Vzs, *vmax = P->vmax, *shigh = P->shigh, *zlow = P->zlow, *w = P->w;
    double *V = P->V, *dV = P->dV;
    #pragma omp target enter data map(to: cells[0:nc], cstart[0:nc+1], tstart[0:npd+1])
    #pragma omp target enter data map(to: tb[0:ntab], tslope[0:ntab], tvol[0:ntab], tat[0:ntab])
    #pragma omp target enter data map(to: zs[0:npd], Vzs[0:npd], vmax[0:npd], shigh[0:npd], zlow[0:npd], w[0:npd])
    #pragma omp target enter data map(to: V[0:npd], dV[0:npd])
    S->ponds = P;
    return 0;
}

double gpu_subgrid_pond_exchange(struct gpu_domain *GD, double dt) {
    struct gpu_subgrid *S = GD->subgrid;
    if (S == NULL || S->ponds == NULL) return 0.0;
    return core_subgrid_pond_exchange(&GD->D, S->m, S->tz, S->tV, S->tS, S->ponds, dt);
}

void gpu_subgrid_sync_ponds(struct gpu_domain *GD) {
    struct gpu_subgrid *S = GD->subgrid;
    if (S == NULL || S->ponds == NULL) return;
    anuga_int npd = S->ponds->npd;
    double *V = S->ponds->V;
    #pragma omp target update from(V[0:npd])
}

#define PLANAR_ARRAYS(X) \
    X(double, plane, 2 * n) X(double, plane_c, n) X(double, shat, 2 * n) X(double, s0, n) \
    X(double, Mls, 6 * n) X(double, Ma, 6 * n) X(double, dxe, 6 * n) X(double, evec, 6 * n) X(double, rise, 3 * n) \
    X(double, edge_low, 3 * n) X(double, edge_ap, 3 * n) \
    X(double, rz_true, 3 * n * nsub) X(double, up, 3 * n * nsub) X(double, row_w, 3 * n * nsub) \
    X(double, s0s, npl * M) X(double, S0, npl * (M + 1)) X(double, in0, npl * M) \
    X(double, s1, npl * M) X(double, S1, npl * (M + 1)) X(double, R1, npl * (M + 1)) X(double, in1, npl * M) \
    X(double, pr0p, npl) X(double, pinmax, npl) X(double, s1lo, npl) \
    X(double, bc, npl * nbmax) X(double, bw, npl * nbmax) X(double, bv, npl * nbmax) \
    X(double, alpha, n) X(double, alpha_next, n) X(double, mwr, n) X(double, zmin_now, n) X(double, kc, n) \
    X(double, frac, n) X(double, w, n) X(double, tfull, 5 * n)
#define PLANAR_SCRATCH(X) \
    X(double, wl, n) X(double, depth, n) X(double, grad, 2 * n) X(double, zeta_ev, 3 * n) \
    X(double, tilt_w, 3 * n) X(double, tilt_z, 3 * n)


// Planar cells: P's arrays (Python's) go to the device; the state too, from the host's values now. The
// configuration needs the draining limiter and the conveyance split (their scratch and cell_neff).
int gpu_subgrid_set_planar(struct gpu_domain *GD, const struct planar_cells *Pin) {
    struct gpu_subgrid *S = GD->subgrid;
    if (S == NULL || S->planar != NULL || S->slot_flux == NULL || S->cell_neff == NULL || S->sub_invn == NULL) {
        gpu_set_error(GD, "gpu_subgrid_set_planar: needs gpu_subgrid_init first, once, with the draining limiter and the conveyance split");
        return -1;
    }
    struct planar_cells *P = (struct planar_cells *) malloc(sizeof(struct planar_cells));
    if (P == NULL) { gpu_set_error(GD, "gpu_subgrid_set_planar: out of memory"); return -1; }
    *P = *Pin;
    const anuga_int n = P->n, nsub = P->nsub, M = P->M, npl = P->npl > 0 ? P->npl : 0, nbmax = P->nbmax;
    (void) npl; (void) M; (void) nbmax;
#define PLANAR_ALLOC(t, f, len) P->f = (t *) calloc((size_t) (len) > 0 ? (size_t) (len) : 1, sizeof(t)); if (P->f == NULL) { gpu_set_error(GD, "gpu_subgrid_set_planar: out of memory"); return -1; }
    PLANAR_SCRATCH(PLANAR_ALLOC)
#undef PLANAR_ALLOC
#define PLANAR_MAP(t, f, len) { t *a_ = P->f; const anuga_int l_ = (len); _Pragma("omp target enter data map(to: a_[0:l_])") }
    PLANAR_ARRAYS(PLANAR_MAP)
    PLANAR_SCRATCH(PLANAR_MAP)
#undef PLANAR_MAP
    {
        unsigned char *pl = P->planar, *fl = P->flat;
        anuga_int *ip = P->ipl, *bs = P->bstart, *nb = P->nbin;
        const anuga_int lb = npl * (nbmax + 1);
        #pragma omp target enter data map(to: pl[0:n], fl[0:3*n], ip[0:n], bs[0:lb], nb[0:npl])
    }
    // the friction and the split's n that the host set with the initial level
    double *friction_cv = GD->D.friction_centroid_values, *cn = S->cell_neff;
    #pragma omp target update to(friction_cv[0:n], cn[0:n])
    S->planar = P;
    return 0;
}

// The state back to Python's arrays (diagnostics, checkpoints).
void gpu_subgrid_sync_planar(struct gpu_domain *GD) {
    struct gpu_subgrid *S = GD->subgrid;
    if (S == NULL || S->planar == NULL) return;
    struct planar_cells *P = S->planar;
    const anuga_int n = P->n;
    double *al = P->alpha, *an = P->alpha_next, *mw = P->mwr, *zm = P->zmin_now, *kc = P->kc, *fr = P->frac, *w = P->w, *tf = P->tfull;
    double *gr = P->grad, *dp = P->depth;
    #pragma omp target update from(al[0:n], an[0:n], mw[0:n], zm[0:n], kc[0:n], fr[0:n], w[0:n], tf[0:5*n], gr[0:2*n], dp[0:n])
}

static void gpu_subgrid_free_planar(struct planar_cells *P) {
    const anuga_int n = P->n, nsub = P->nsub, M = P->M, npl = P->npl > 0 ? P->npl : 0, nbmax = P->nbmax;
    (void) npl; (void) M; (void) nbmax; (void) nsub;
#define PLANAR_UNMAP(t, f, len) { t *a_ = P->f; const anuga_int l_ = (len); _Pragma("omp target exit data map(delete: a_[0:l_])") }
    PLANAR_ARRAYS(PLANAR_UNMAP)
    PLANAR_SCRATCH(PLANAR_UNMAP)
#undef PLANAR_UNMAP
    {
        unsigned char *pl = P->planar, *fl = P->flat;
        anuga_int *ip = P->ipl, *bs = P->bstart, *nb = P->nbin;
        const anuga_int lb = npl * (nbmax + 1);
        #pragma omp target exit data map(delete: pl[0:n], fl[0:3*n], ip[0:n], bs[0:lb], nb[0:npl])
    }
#define PLANAR_FREE(t, f, len) free(P->f);
    PLANAR_SCRATCH(PLANAR_FREE)
#undef PLANAR_FREE
    free(P);
}

void gpu_subgrid_finalize(struct gpu_domain *GD) {
    struct gpu_subgrid *S = GD->subgrid;
    if (S == NULL) return;
    if (S->planar != NULL) { gpu_subgrid_free_planar(S->planar); S->planar = NULL; }
    anuga_int n = GD->D.number_of_elements;
    anuga_int nsub = S->nsub, m = S->m;
    double *sub_z = S->sub_z, *tz = S->tz, *tV = S->tV, *tS = S->tS, *tinvn = S->tinvn, *n_base = S->n_base;
    #pragma omp target exit data map(delete: sub_z[0:3*n*nsub], tz[0:n*m], tV[0:n*m], tS[0:n*m], tinvn[0:n*m], n_base[0:n])
    if (S->sub_invn != NULL) {
        double *si = S->sub_invn, *cn = S->cell_neff;
        #pragma omp target exit data map(delete: si[0:3*n*nsub], cn[0:n])
    }
    if (S->slot_flux != NULL) {
        double *sf = S->slot_flux, *cp = S->cell_pres, *ph = S->phi;
        #pragma omp target exit data map(delete: sf[0:9*n], cp[0:2*n], ph[0:n])
        free(S->slot_flux); free(S->cell_pres); free(S->phi);
    }
    if (S->edge_scratch != NULL) {
        double *es = S->edge_scratch, *ss = S->sub_scratch;
        #pragma omp target exit data map(delete: es[0:15*n], ss[0:18*n*nsub+48*n])
        free(es); free(ss);
    }
    if (S->uniform != NULL) {
        unsigned char *un = S->uniform;
        #pragma omp target exit data map(delete: un[0:n])
        free(un);
    }
    if (S->tlev != NULL) {
        anuga_int tL = S->tL;
        double *tlev = S->tlev, *tR = S->tR;
        #pragma omp target exit data map(delete: tlev[0:n*tL], tR[0:n*tL*3])
    }
    if (S->tfull != NULL) {
        double *tf = S->tfull;
        #pragma omp target exit data map(delete: tf[0:4*n])
        free(tf);
    }
    if (S->ponds != NULL) {
        struct subgrid_ponds *P = S->ponds;
        anuga_int npd = P->npd, nc = P->nc, ntab = P->ntab;
        anuga_int *cells = P->cells, *cstart = P->cstart, *tstart = P->tstart;
        double *tb = P->tb, *tslope = P->tslope, *tvol = P->tvol, *tat = P->tat;
        double *zs = P->zs, *Vzs = P->Vzs, *vmax = P->vmax, *shigh = P->shigh, *zlow = P->zlow, *w = P->w;
        double *V = P->V, *dV = P->dV;
        // no copy back here: Python may already have released V (sync before, with gpu_subgrid_sync_ponds)
        #pragma omp target exit data map(delete: cells[0:nc], cstart[0:nc+1], tstart[0:npd+1])
        #pragma omp target exit data map(delete: tb[0:ntab], tslope[0:ntab], tvol[0:ntab], tat[0:ntab])
        #pragma omp target exit data map(delete: zs[0:npd], Vzs[0:npd], vmax[0:npd], shigh[0:npd], zlow[0:npd], w[0:npd])
        #pragma omp target exit data map(delete: V[0:npd], dV[0:npd])
        free(P);
    }
    free(S);
    GD->subgrid = NULL;
}
