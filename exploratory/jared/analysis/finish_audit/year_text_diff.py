"""Where do two runs' text-arm readouts disagree on prompts whose horizon is written in years?

Usage: python year_text_diff.py RUN_A RUN_B [ARM]
"""
import json
import sys
from collections import Counter

import numpy as np

run_a, run_b = sys.argv[1], sys.argv[2]
arm = sys.argv[3] if len(sys.argv) > 3 else "text"


def arm_rows(run):
    out = {}
    for line in open(f"{run}/readout.jsonl"):
        r = json.loads(line)
        if r["arm"] == arm:
            out[r["x"]] = np.array(r["y"], dtype=float)
    return out


items = [json.loads(line) for line in open(f"{run_b}/items.jsonl")]
a, b = arm_rows(run_a), arm_rows(run_b)
year = np.array([i["unit"] in ("year", "years") for i in items])
rows = []
for x in sorted(a):
    d = a[x] - b[x]
    for p in np.where(year & (np.abs(d) > 1.0))[0]:
        rows.append((x, items[p]["uid"], items[p]["horizon"], items[p]["n_input_tokens"], a[x][p], b[x][p]))
print(f"{arm}: year-prompt readouts with |d| > 1 logit: {len(rows)} of {year.sum() * len(a)}")
print("by prompt:", Counter(r[1] for r in rows).most_common(12))
print("by target:", sorted(Counter(r[0] for r in rows).items()))
all_d = np.concatenate([np.abs(a[x] - b[x])[year] for x in a])
print("year-prompt |d| quantiles 50/90/99/max:", np.round(np.quantile(all_d, [0.5, 0.9, 0.99, 1.0]), 3))
print("share exactly 0:", np.mean(all_d == 0).round(3))
for r in sorted(rows, key=lambda r: -abs(r[4] - r[5]))[:12]:
    print(f"  x={r[0]:+.1f} {r[1]:28s} {r[2]:10s} ntok={r[3]} A={r[4]:+.2f} B={r[5]:+.2f}")
