"""Public health: the text rewrite's follow rate on pairs whose target should turn the choice to far, split by the
far delay and by the unit of the prompt's own horizon (unit-fixed rerun, high-return prompts, counted pairs).

Usage: python ph_towards_far.py RUN
"""
import sys
from collections import defaultdict

import numpy as np

import sys as _sys
from pathlib import Path as _Path

# report_card.py is main_experiment's scorer, used unchanged
_sys.path.insert(0, str(_Path(__file__).resolve().parents[4] / "experiments" / "main_experiment"))
from report_card import Run, Scorer

run = Run(sys.argv[1], "m1", 20, subset="all")
sc = Scorer(run, B=200, seed=0, margin=0.2)
ts = run.targets("text")
eff = sc.eff(ts)
counted = sc.counted(ts, None, run.Y("text", ts))
towards_far = counted & (eff > 0) & (run.l <= 0)[None, :]
for arm in ("text", "replace", "none"):
    y = run.Y(arm, ts)
    groups = defaultdict(lambda: [0, 0])
    for t_i, p in zip(*np.where(towards_far)):
        q = run.items[p]
        key = (round(q["d_far"], 3), q["unit"].rstrip("s"))
        groups[key][0] += int(y[t_i, p] > 0)
        groups[key][1] += 1
    print(f"{arm}: far chosen / towards-far pairs, by (far delay in years, own-horizon unit)")
    print("   ", ", ".join(f"{k}: {h}/{n}" for k, (h, n) in sorted(groups.items())))
