"""Curve vs line by distance from the decision boundary, on the main run and the unit-fixed eval-type banks.

Bands of |target - log10(far delay)| as in the explainer and jared/analysis/curve_vs_line.py: 0.2-0.4, 0.4-0.6,
0.6-0.9, 0.9-1.3, >= 1.3 decades. Exploratory (post hoc on every bank).

Usage: python bands_transfer.py RUN:EXP:LAYER [...]
"""
import sys

import numpy as np

import sys as _sys
from pathlib import Path as _Path

# report_card.py is main_experiment's scorer, used unchanged
_sys.path.insert(0, str(_Path(__file__).resolve().parents[3] / "main_experiment"))
from report_card import Run, Scorer, Stat

BANDS = [(0.2, 0.4), (0.4, 0.6), (0.6, 0.9), (0.9, 1.3), (1.3, 3.0)]
for spec in sys.argv[1:]:
    d, exp, layer = spec.split(":")
    run = Run(d, exp, int(layer), subset="all")
    sc = Scorer(run, B=2000, seed=0, margin=0.2)
    ts = sorted(set(run.targets("replace")) & set(run.targets("fitline")) & set(run.targets("text")))
    E = np.abs(sc.eff(ts))
    print(f"=== {d.rstrip('/').split('/')[-1]} ({len(ts)} targets)")
    print("  " + " | ".join(f"{lo}-{hi}" for lo, hi in BANDS))
    rows = {}
    for arm in ("text", "replace", "fitline", "none"):
        rows[arm] = [sc.follows(arm, ts, extra=(E >= lo - 1e-9) & (E < hi - 1e-9)) for lo, hi in BANDS]
        print(f"  {arm:8s}", " | ".join(Stat.of(v).pct() for v in rows[arm]))
    print("  rep-fit ", " | ".join(Stat.of(a - b).pts() for a, b in zip(rows["replace"], rows["fitline"])))
    n = [int(sc.counted(ts, None, run.Y("replace", ts))[(E >= lo - 1e-9) & (E < hi - 1e-9)].sum()) for lo, hi in BANDS]
    print("  n       ", n)
