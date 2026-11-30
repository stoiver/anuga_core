"""The conveyance tensor's friction forms against closed forms (compute mode unified).

    OMP_NUM_THREADS=1 python test_tensor_full.py      # CPU build: on the host
    python test_tensor_full.py                        # GPU build: on the device

One tensor in every cell and at every level: conveyance ratio LAM_L along an
axis at ALPHA to x and LAM_T across it. Two cases, read at the centre of a
domain large enough that the walls have not been felt.

plane   Uniform depth on a plane falling along x at S0, from rest. The steady
        discharge is where friction equals the slope G = (S0, 0), K = Kc R:
            gradient   q = Kc Rxx sqrt(S0) along x          (scalar, cannot turn)
            flow       q = Kc (|R^-1 x| x.R^-1 x)^-1/2 sqrt(S0) along x
            full       q = K G / sqrt|G|                     turns towards the axis
            full_q     q = K^2 G / sqrt|K^2 G|
decay   Level water with a discharge along x: friction alone. full and full_q
        against dq/dt = -g h |K^-1 q| K^-1 q and -g h |q| K^-2 q integrated
        finely; the discharge turns towards the axis as it decays. The step is
        semi-implicit and first order, so the error must fall with the step.

On a GPU build each mode-2 domain wants its own process, so every case runs as
a child.
"""
import sys

import numpy as np

import anuga
from subgrid_tables import SubgridTables, Subgrid_storage_operator, edge_subface_beds

S, NSUB, MANNING = 4, 8, 0.05
S0, H0, ALPHA, LAM_L, LAM_T = 0.002, 0.5, np.radians(30.0), 1.0, 0.1
LEN, NX = 6000.0, 40
C, SN = np.cos(ALPHA), np.sin(ALPHA)
R = np.array([[LAM_L * C * C + LAM_T * SN * SN, (LAM_L - LAM_T) * C * SN],
              [(LAM_L - LAM_T) * C * SN, LAM_L * SN * SN + LAM_T * C * C]])


def equilateral_domain():
    """Equilateral triangles of side LEN / NX, rows along x: two cell orientations, mirror images in y. On a plane
    the first-order step still leaves the two with discharges about 4% either side of the mean (a mesh of
    right-angled triangles, with four orientations, more), so the plane case is read as the mean over the cells
    and passes at 1.5%. The decay case has no level steps and is exact but for the time stepping."""
    a = LEN / NX
    ny = int(round(LEN / (a * np.sqrt(3.0) / 2.0)))
    idx = lambda i, j: j * (NX + 1) + i
    pts = [((i + 0.5 * (j % 2)) * a, j * a * np.sqrt(3.0) / 2.0) for j in range(ny + 1) for i in range(NX + 1)]
    tri = []
    for j in range(ny):
        for i in range(NX):
            if j % 2 == 0:
                tri += [(idx(i, j), idx(i + 1, j), idx(i, j + 1)), (idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1))]
            else:
                tri += [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)), (idx(i, j), idx(i + 1, j + 1), idx(i, j + 1))]
    return anuga.Domain(np.array(pts), np.array(tri))


def run(form, case, finaltime, dtmax=0.25):
    slope = S0 if case == 'plane' else 0.0
    bed = lambda x, y: 100.0 - slope * x
    domain = equilateral_domain()
    domain.set_compute_mode('unified')
    domain.set_flow_algorithm('DE0')
    domain.set_store(False)
    domain.set_low_froude(1)
    domain.set_betas(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if case == 'decay':
        domain.set_evolve_max_timestep(dtmax)                # before the operator, which keeps it as its ceiling
    n = len(domain)
    v = domain.get_vertex_coordinates().reshape(n, 3, 2)
    b = np.array([((i + 1 / 3) / S, (j + 1 / 3) / S) for i in range(S) for j in range(S - i)]
                 + [((i + 2 / 3) / S, (j + 2 / 3) / S) for i in range(S) for j in range(S - i - 1)])
    w = np.c_[1 - b.sum(axis=1), b]
    px, py = (w @ v[:, :, 0].T).T, (w @ v[:, :, 1].T).T
    tables = SubgridTables(bed(px, py), domain.areas, nsub=np.full(px.shape, MANNING))
    ez, ein = edge_subface_beds(domain, tables, NSUB, bed, manning=lambda x, y: np.full(np.shape(x), MANNING))
    domain.set_quantity('friction', MANNING)
    domain.set_boundary({'exterior': anuga.Reflective_boundary(domain)})
    tables.tlev = np.ascontiguousarray(tables.zmin[:, None] + np.array([0.0, 50.0])[None, :])
    tables.tR = np.ascontiguousarray(np.broadcast_to(np.array([R[0, 0], R[0, 1], R[1, 1]]), (n, 2, 3)))
    op = Subgrid_storage_operator(domain, tables, cap_min_fraction=0.0, cfl=0.5, conveyance_friction=True,
                                  edge_z=ez, cap_exponent=0.0, drain_limiter=True, edge_invn=ein,
                                  tensor=True, tensor_form=form)
    level = tables.z.mean(axis=1) + H0
    op.set_initial_level(level)
    kc = tables.conveyance(level)
    xm, ym = domain.quantities['xmomentum'].centroid_values, domain.quantities['ymomentum'].centroid_values
    st, el = domain.quantities['stage'].centroid_values, domain.quantities['elevation'].centroid_values
    q0 = 0.0
    if case == 'decay':
        q0 = float(np.median(kc)) * np.sqrt(S0)
        domain.set_quantity('xmomentum', q0, location='centroids')
    cc = domain.centroid_coordinates
    mid = np.hypot(cc[:, 0] - LEN / 2, cc[:, 1] - LEN / 2) < 400.0
    steps = 0
    for t in domain.evolve(yieldstep=finaltime, finaltime=finaltime):
        steps += domain.number_of_steps
    h = np.maximum(st - el, 0.0)
    if '--debug' in sys.argv:
        up = (np.arange(n) % 2 == 0)
        for name, sel in (('up', mid & up), ('down', mid & ~up)):
            print(f"{name}: qx {xm[sel].mean():.5f} +- {xm[sel].std():.1e}  qy {ym[sel].mean():.5f} +- {ym[sel].std():.1e}  "
                  f"h {h[sel].mean():.5f} +- {h[sel].std():.1e}  kc {kc[sel].mean():.5f}", file=sys.stderr)
        for r0, r1 in ((0, 200), (200, 400), (400, 800), (800, 1600), (1600, 2400)):
            ring = (np.hypot(cc[:, 0] - LEN / 2, cc[:, 1] - LEN / 2) >= r0) & (np.hypot(cc[:, 0] - LEN / 2, cc[:, 1] - LEN / 2) < r1)
            print(f"ring {r0}-{r1}: qx {xm[ring].mean():.5f} qy {ym[ring].mean():.5f} h {h[ring].mean():.5f}", file=sys.stderr)
    return dict(qx=float(xm[mid].mean()), qy=float(ym[mid].mean()), spread=float(max(np.ptp(xm[mid]), np.ptp(ym[mid]))),
                h=float(h[mid].mean()), kc=float(kc[mid].mean()), q0=q0, steps=steps, g=float(domain.g))


def plane_exact(form, kc):
    K = kc * R
    if form == 'gradient':
        return np.array([K[0, 0] * np.sqrt(S0), 0.0])
    if form == 'flow':
        u = np.linalg.solve(R, np.array([1.0, 0.0]))
        return np.array([kc * (np.hypot(*u) * u[0]) ** -0.5 * np.sqrt(S0), 0.0])
    G = np.array([S0, 0.0])
    if form == 'full':
        return K @ G / np.sqrt(np.hypot(*G))
    w = K @ K @ G
    return w / np.sqrt(np.hypot(*w))


def decay_exact(form, kc, h, q0, T, g, nstep=20000):
    K = kc * R
    Ki = np.linalg.inv(K)

    def f(q):
        return -g * h * (np.hypot(*(Ki @ q)) * (Ki @ q) if form == 'full' else np.hypot(*q) * (Ki @ Ki @ q))

    q, dt = np.array([q0, 0.0]), T / nstep
    for _ in range(nstep):                                   # RK4
        k1 = f(q); k2 = f(q + 0.5 * dt * k1); k3 = f(q + 0.5 * dt * k2); k4 = f(q + dt * k3)
        q = q + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return q


def run_child(form, case, finaltime, dtmax=0.25):
    import pickle, subprocess
    r = subprocess.run([sys.executable, __file__, '--child', form, case, str(finaltime), str(dtmax)], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode()[-3000:])
    return pickle.loads(r.stdout[r.stdout.index(b'PICKLE') + 6:])


def main():
    fails = 0
    print(f"tensor: {LAM_L:g} along an axis at {np.degrees(ALPHA):.0f} deg to x, {LAM_T:g} across it; n {MANNING}, depth {H0} m")
    print(f"plane falling along x at {S0}: steady discharge at the centre, m2/s (angle from x)")
    for form in ('gradient', 'flow', 'full', 'full_q'):
        r = run_child(form, 'plane', 400.0)
        ex = plane_exact(form, r['kc'])
        err = np.hypot(r['qx'] - ex[0], r['qy'] - ex[1]) / np.hypot(*ex)
        ok = err < 0.015
        fails += not ok
        print(f"   {form:8s} model ({r['qx']:.4f}, {r['qy']:.4f}) {np.degrees(np.arctan2(r['qy'], r['qx'])):5.1f} deg | "
              f"exact ({ex[0]:.4f}, {ex[1]:.4f}) {np.degrees(np.arctan2(ex[1], ex[0])):5.1f} deg | error {100 * err:.2f}% "
              f"| {r['steps']} steps {'' if ok else 'FAILED'}")
    T = 60.0
    print(f"level water, discharge along x decaying for {T:g} s: at the centre, m2/s (angle from x)")
    for form in ('full', 'full_q'):
        errs = []
        for dtmax in (0.125, 0.03125):
            r = run_child(form, 'decay', T, dtmax)
            ex = decay_exact(form, r['kc'], r['h'], r['q0'], T, r['g'])
            errs.append(np.hypot(r['qx'] - ex[0], r['qy'] - ex[1]) / np.hypot(*ex))
        # semi-implicit, first order in the step: a quarter of the step, a quarter of the error
        ok = errs[1] < 0.01 and 3.0 < errs[0] / errs[1] < 5.0
        fails += not ok
        print(f"   {form:8s} from {r['q0']:.4f} | model ({r['qx']:.4f}, {r['qy']:.4f}) {np.degrees(np.arctan2(r['qy'], r['qx'])):5.1f} deg | "
              f"exact ({ex[0]:.4f}, {ex[1]:.4f}) {np.degrees(np.arctan2(ex[1], ex[0])):5.1f} deg | error {100 * errs[1]:.2f}% "
              f"at steps of 1/32 s, {100 * errs[0]:.2f}% at 1/8 s {'' if ok else 'FAILED'}")
    print('FAILED' if fails else 'passed')
    return 1 if fails else 0


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--child':
        import pickle
        res = run(sys.argv[2], sys.argv[3], float(sys.argv[4]), *(float(a) for a in sys.argv[5:6] if not a.startswith('--')))
        sys.stdout.flush()
        sys.stdout.buffer.write(b'PICKLE' + pickle.dumps(res))
        sys.exit(0)
    sys.exit(main())
