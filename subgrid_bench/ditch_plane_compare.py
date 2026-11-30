"""Table of the ditch test (ditch_plane.py): the share of the outflow that arrives down the eastern channel at each
rain rate, beside Table 3 of Viero & Valipour (2017).

    python ditch_plane_compare.py [--out results_ditch]

A figure marked * was not steady when its time ran out. While the ditches hold the runoff the exact share is 97.5%.
"""
import argparse
import json
from pathlib import Path

from ditch_plane import PAPER, RAINS

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "results_ditch")
    args = ap.parse_args()
    runs = sorted((r for r in (json.load(open(p)) for p in args.out.glob("*/summary.json")) if "stages" in r),
                  key=lambda r: (not r["name"].startswith("ref"), not r["name"].startswith("flat"), r["name"]))
    head = "".join(f"{r:>9g}" for r in RAINS)
    print(f"{'east share (%) at rain, mm/h':30s}{head} | {'cells':>8s} {'hours to steady':>20s} {'ground depth mm':>20s} {'wall s':>7s}")
    for k, v in PAPER.items():
        print(f"{k:30s}" + "".join(f"{x:9.1f}" for x in v) + " |")
    for r in runs:
        st = {s["rain_mm_h"]: s for s in r["stages"]}
        share = "".join((f"{100*st[x]['east_share']:8.1f}" + (" " if st[x]["steady"] else "*")) if x in st else f"{'':9s}" for x in RAINS)
        hrs = "/".join(f"{st[x]['hours']:.1f}" for x in RAINS if x in st)
        dep = "/".join(f"{st[x]['ground_depth_mm']:.0f}" for x in RAINS if x in st)
        print(f"{r['name']:30s}{share} | {r['ncell']:8,d} {hrs:>20s} {dep:>20s} {r['wall_s']:7.0f}")


if __name__ == "__main__":
    main()
