"""b5_cost_score.py REF RUN... (2026-12-15): accuracy against cost on the Branch 5 bench (launch_b5cost.sh).

One line a run and flow: the largest |run - REF| of the level across the valley from the thalweg out to 20 m (the
b5_compare.py offsets 0-20), the volume in the reach over REF's, the wet share at 30-40 m (REF's alongside), outflow over
inflow; then the run's cells, steps, cell-steps and CPU wall time. The reference itself is good to about 1 cm against the
exact uniform-flow level, so differences under that are ties."""
import sys
import numpy as np
from b5_compare import load, OFF

ref = load(sys.argv[1])
near = [o for o in OFF if o <= 20]
far = [o for o in OFF if o >= 30]
print(f"reference {sys.argv[1]}: {ref['cells']:,} cells, {ref['steps']:,} steps, {ref['wall']:.0f} s")
print(f"{'run':24s} {'Q':>4s} | {'max|err| 0-20 m':>15s} {'vol':>5s} {'wet 30-40':>9s} {'ref':>5s} {'out/in':>6s} | "
      f"{'cells':>6s} {'steps':>7s} {'Mcell-steps':>11s} {'wall s':>7s}")
for nm in sys.argv[2:]:
    try:
        r = load(nm)
    except FileNotFoundError:
        print(f"{nm:24s} missing")
        continue
    for i, q in enumerate(r["q"]):
        # offsets where the reference is wet; a run dry there scores inf
        err = max(abs(r["lev"][o][i] - ref["lev"][o][i]) if np.isfinite(r["lev"][o][i]) else np.inf
                  for o in near if np.isfinite(ref["lev"][o][i]))
        wet = np.mean([r["wet"][o][i] for o in far])
        wref = np.mean([ref["wet"][o][i] for o in far])
        cost = f"{r['cells']:6d} {r['steps']:7d} {r['cells'] * r['steps'] / 1e6:11.2f} {r['wall']:7.0f}" if i == len(r["q"]) - 1 else ""
        print(f"{nm:24s} {q:4g} | {err:15.3f} {r['vol'][i] / ref['vol'][i]:5.2f} {wet:9.2f} {wref:5.2f} {r['steady'][i]:6.3f} | {cost}")
