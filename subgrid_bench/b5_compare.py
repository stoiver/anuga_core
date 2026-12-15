"""b5_compare.py REF RUN... (2026-12-15): the Towradgi Branch 5 compound creek on the steep-valley bench (launch_b5.sh).

Per step (end of each hold): the level across the valley, averaged along the reach y 100-500 m and over both sides at each
offset from the thalweg, less the thalweg bed (series.npz xsec_level: cell level plus the stream fall where the solver reads it,
as the Towradgi readings), against the fine reference REF and the exact uniform-flow level; the wet share at each offset;
the volume in the reach against REF's."""
import json
import sys
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent / "results_steep"
OFF = (0, 4, 8, 10, 15, 20, 30, 40)


def load(nm):
    s = np.load(D / nm / "series.npz"); j = json.load(open(D / nm / "summary.json"))
    x = s["xsec_x"]
    def at(arr, o):
        k = [int(np.argmin(np.abs(x - o))), int(np.argmin(np.abs(x + o)))]
        return np.nanmean(arr[:, k], axis=1)
    return dict(lev={o: at(s["xsec_level"], o) for o in OFF}, wet={o: at(s["xsec_wet"], o) for o in OFF}, vol=np.array(j["volume_reach"]),
                hn=np.array(j["normal_depth"]), q=j["q"], cells=j["mesh"]["cells"], steps=j["steps"], wall=j["wall_s"], steady=j["steady"])


if __name__ == "__main__":
    ref = load(sys.argv[1])
    print(f"reference {sys.argv[1]}: {ref['cells']:,} cells, {ref['steps']:,} steps, {ref['wall']:.0f} s; outflow/inflow {np.round(ref['steady'], 3)}")
    print("level less the thalweg bed (m), mean over the reach and both sides; '-' = dry there")
    print(f"{'':28s} step  Q  | " + " ".join(f"{o:>6d}" for o in OFF) + " | exact level")
    for i, q in enumerate(ref["q"]):
        print(f"{'reference':28s} {i + 1:3d} {q:4g} | " + " ".join(f"{ref['lev'][o][i]:6.3f}" if np.isfinite(ref['lev'][o][i]) else "     -" for o in OFF) + f" | {ref['hn'][i]:.3f}")
    print("\nrun minus reference (m) at each offset; wet share in [] where under 0.9; volume in the reach / reference")
    for nm in sys.argv[2:]:
        r = load(nm)
        for i, q in enumerate(r["q"]):
            cells = []
            for o in OFF:
                d = r["lev"][o][i] - ref["lev"][o][i]
                w = r["wet"][o][i]
                cells.append((f"{d:+6.3f}" if np.isfinite(d) else "     -") + (f"[{w:.1f}]" if w < 0.9 else ""))
            print(f"{nm:28s} {i + 1:3d} {q:4g} | " + " ".join(f"{c:>6s}" for c in cells) + f" | vol {r['vol'][i] / ref['vol'][i]:.2f}  ({r['cells']} cells, out/in {r['steady'][i]:.3f})")
