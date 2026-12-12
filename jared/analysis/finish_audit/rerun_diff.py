"""Compare readouts of two runs of the same eval-type bank, arm by arm and target by target.

Usage: python rerun_diff.py RUN_A RUN_B
Prints, per arm shared by both runs, the largest |y_A - y_B|, the share of (prompt, target) readouts whose sign
differs, and where the large differences sit (by horizon unit, by prompt, by target).
"""
import json
import sys
from collections import defaultdict

import numpy as np


def load(run):
    rows = {}
    for line in open(f"{run}/readout.jsonl"):
        r = json.loads(line)
        rows[(r["exp"], r["arm"], r["layer"], r["x"], r["where"])] = np.array(r["y"], dtype=float)
    items = [json.loads(line) for line in open(f"{run}/items.jsonl")]
    return rows, items


run_a, run_b = sys.argv[1], sys.argv[2]
rows_a, items_a = load(run_a)
rows_b, items_b = load(run_b)
assert [i["uid"] for i in items_a] == [i["uid"] for i in items_b], "prompt order differs"
units = np.array([i["unit"] for i in items_a])
uids = [i["uid"] for i in items_a]

by_arm = defaultdict(list)
for key in sorted(set(rows_a) & set(rows_b), key=str):
    by_arm[key[1]].append(key)

print(f"{'arm':28s} {'rows':>5s} {'max|d|':>7s} {'mean|d|':>8s} {'sign flips':>10s}  max|d| by unit")
big = []
for arm, keys in sorted(by_arm.items()):
    d = np.stack([rows_a[k] - rows_b[k] for k in keys])  # (targets, prompts)
    ya = np.stack([rows_a[k] for k in keys])
    yb = np.stack([rows_b[k] for k in keys])
    flips = np.mean(np.sign(ya) != np.sign(yb))
    per_unit = {u: np.abs(d[:, units == u]).max() for u in sorted(set(units))}
    print(f"{arm:28s} {len(keys):5d} {np.abs(d).max():7.2f} {np.abs(d).mean():8.3f} {flips:10.2%}  "
          + " ".join(f"{u}={v:.2f}" for u, v in per_unit.items()))
    for t, k in enumerate(keys):
        for p in np.where(np.abs(d[t]) > 2.0)[0]:
            big.append((arm, k[3], uids[p], units[p], ya[t, p], yb[t, p]))

print(f"\n(prompt, target) readouts with |d| > 2 logits: {len(big)}")
from collections import Counter
print("by arm:", Counter(b[0] for b in big).most_common())
print("by unit:", Counter(b[3] for b in big).most_common())
print("by prompt (top 15):", Counter(b[2] for b in big).most_common(15))
print("by target x (top 10):", Counter(b[1] for b in big).most_common(10))
for b in sorted(big, key=lambda b: -abs(b[4] - b[5]))[:15]:
    print("  ", b[0], b[1], b[2], b[3], f"A={b[4]:+.2f} B={b[5]:+.2f}")
