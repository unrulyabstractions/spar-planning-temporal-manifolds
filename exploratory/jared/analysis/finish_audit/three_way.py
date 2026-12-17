"""Three measurements of the public_health bank's readouts: evalsn (H100 NVL, before the unit fix), evals2 rerun
(A100, after the fix; text/own/moveto recomputed, the other arms copied from evalsn) and the bridge run (A100, its
own environment and centroids). Per arm and horizon unit, how far apart are each two runs?

Usage: python three_way.py H100_RUN A100_RERUN BRIDGE_RUN
"""
import json
import sys

import numpy as np


def load(run, exp):
    out = {}
    for line in open(f"{run}/readout.jsonl"):
        r = json.loads(line)
        if r["exp"] == exp or (r["exp"] == "0" and r["arm"] == "unsteered"):
            out[(r["arm"], round(r["x"], 4))] = np.array(r["y"], float)
    return out


h100, a100, bridge = sys.argv[1:4]
runs = {"H100": load(h100, "m1"), "A100rerun": load(a100, "m1"), "A100bridge": load(bridge, "pk")}
items = [json.loads(line) for line in open(f"{a100}/items.jsonl")]
is_year = np.array([i["unit"] in ("year", "years") for i in items])
for arm in ("unsteered", "replace", "text", "own", "moveto"):
    print(f"== {arm}")
    for a, b in (("H100", "A100rerun"), ("H100", "A100bridge"), ("A100rerun", "A100bridge")):
        keys = sorted(k for k in runs[a] if k[0] == arm and k in runs[b])
        if not keys:
            continue
        d = np.stack([runs[a][k] - runs[b][k] for k in keys])
        ya = np.stack([runs[a][k] for k in keys]); yb = np.stack([runs[b][k] for k in keys])
        for label, mask in (("year prompts", is_year), ("other units", ~is_year)):
            dd = np.abs(d[:, mask])
            flips = np.mean(np.sign(ya[:, mask]) != np.sign(yb[:, mask]))
            print(f"  {a:10s} vs {b:10s} {label:12s}: median |d| {np.median(dd):.3f}, 99% {np.quantile(dd, .99):.2f}, "
                  f"max {dd.max():.2f}, sign differs {flips:.2%}, identical {np.mean(dd == 0):.1%}")
